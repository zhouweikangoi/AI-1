#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多标签胸片分类训练（两条路线一开关切换）

用法：
    python code/train.py --data-root data/mock --epochs 3 --no-pretrained
    python code/train.py --data-root data/mock --epochs 3            # ImageNet 预训练
    python code/train.py --data-root data/train --model resnet50 --img-size 384

合规：--no-pretrained 为从零训练（任何读法下合规的保底路线）；
--pretrained 是否合规待官方书面答复，答复前不用于最终提交。

实验纪律（沿 04-走进照片复用分析.md）：每档只动一个变量，输出目录按
tag 区分，meta.json 记录全部超参——台账（06-实验台账.md）与之一一对应。
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import (NUM_CLASSES, ORIENTATIONS, VIEW_POSITIONS,
                   aux_index, aux_num_classes, build_loaders)

# AMP 精度开关（2026-10-31）：默认保持历史行为 fp16，不改变任何已有实验；
# 加 bf16 选项是因为 GroupNorm 在 fp16 下方差容易失精度 —— BiT 系（全 GN）
# 的原生训练用 bf16/fp32，用 fp16 可能压住排序能力。由 --amp-dtype 设置。
AMP_DTYPE = torch.float16
from metrics import aggregate_study, macro_auc, macro_f1
from model import HEADS, add_view_cond, build_model, gray_target, replace_head


class StudyBatchSampler:
    """按 Study 组 batch：同一 Study 的所有图必须落在同一个 batch 里。

    为什么要这个（2026-10-29 的假设）：
        官方标签是 **Study 级**的（已验证：同一 Study 内所有图的 Predict_class
        100% 一致，train 18513 个 Study 无一例外）。但图级训练把这份标签
        复制到该 Study 的每一张图上 —— 侧位片上根本看不到的病变也被标成阳性。
        对多图 Study（train 占 40%）这是系统性的标签噪声。
        本采样器让「一个 Study = 一个训练样本」，与官方评分单位对齐。
    """

    def __init__(self, rows, batch_studies):
        groups = {}
        for i, (_, sid, _) in enumerate(rows):
            groups.setdefault(sid, []).append(i)
        self.sids = list(groups)
        self.groups = groups
        self.bs = batch_studies

    def __iter__(self):
        order = np.random.permutation(len(self.sids))
        for i in range(0, len(order), self.bs):
            batch = []
            for j in order[i:i + self.bs]:
                batch.extend(self.groups[self.sids[j]])
            yield batch

    def __len__(self):
        return (len(self.sids) + self.bs - 1) // self.bs


def study_mil_loss(logits, y, sids, pos_weight=None):
    """Study 级多标签损失：sigmoid → 同 Study 概率取 mean → BCE。

    聚合方式与 code/metrics.aggregate_study 完全一致（概率算术平均），
    所以训练目标就是评分目标本身，不是它的近似。
    用 index_add 而不是 Python 循环，避免每个 step 十几次小 kernel。
    """
    uniq = {s: i for i, s in enumerate(dict.fromkeys(sids))}
    grp = torch.tensor([uniq[s] for s in sids], device=logits.device)
    n_study = len(uniq)
    # 必须在 fp32 里做：autocast 下 fp16 的 clamp(1e-6) 会下溢成 0 → log(0)=-inf
    prob = torch.sigmoid(logits.float())
    psum = torch.zeros(n_study, logits.shape[1], device=logits.device,
                       dtype=prob.dtype).index_add_(0, grp, prob)
    cnt = torch.zeros(n_study, 1, device=logits.device,
                      dtype=prob.dtype).index_add_(
        0, grp, torch.ones(len(sids), 1, device=logits.device, dtype=prob.dtype))
    p_study = (psum / cnt).clamp(1e-6, 1 - 1e-6)
    ysum = torch.zeros_like(psum).index_add_(0, grp, y)
    y_study = ysum / cnt          # 同 Study 标签相同，取 mean 等于取原值
    # F.binary_cross_entropy 没有 pos_weight 参数（只有 with_logits 版有），手写。
    # 语义与 BCEWithLogitsLoss 一致：仅正样本项乘 pos_weight，最后对所有元素取 mean
    pw = (pos_weight.view(1, -1).to(p_study.dtype)
          if pos_weight is not None else 1.0)
    elem = -(pw * y_study * p_study.log()
             + (1 - y_study) * (1 - p_study).log())
    return elem.mean()


def pairwise_auc_loss(logits, target):
    """逐类别成对排序损失（RankNet 形式）。

    直接优化"正样本打分应高于负样本"这一 AUC 本质，而不是像 BCE 那样
    对每个元素独立算似然。只在同时含正负样本的类别上统计。
    """
    loss_list = []
    for c in range(logits.shape[1]):
        t = target[:, c]
        pos = logits[t > 0.5, c]
        neg = logits[t <= 0.5, c]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        # fp32：fp16 下 softplus(-d) 在 d 稍大时直接下溢，梯度会变 0
        d = pos.float().unsqueeze(1) - neg.float().unsqueeze(0)
        loss_list.append(nn.functional.softplus(-d).mean())
    if not loss_list:
        return logits.sum() * 0.0
    return torch.stack(loss_list).mean()


class FocalLoss(nn.Module):
    """Focal：按 (1-p_t)^γ 压低"已判对"样本的权重，把梯度集中到难样本。

    针对本赛题 9 类阳性率普遍 5~20% 的不平衡，且噪声标签下
    "易样本"里混着错标样本，压低它们通常有益。
    """

    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma = gamma
        self.pw = pos_weight

    def forward(self, logits, target):
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, target, pos_weight=self.pw, reduction="none")
        p = torch.sigmoid(logits)
        pt = target * p + (1 - target) * (1 - p)
        return ((1 - pt).pow(self.gamma) * bce).mean()


class AucMarginLoss(nn.Module):
    """BCE + λ·成对排序损失。保留 BCE 的稳定收敛，同时注入 AUC 排序信号。"""

    def __init__(self, base, lam=1.0):
        super().__init__()
        self.base = base
        self.lam = lam

    def forward(self, logits, target):
        return self.base(logits, target) + self.lam * pairwise_auc_loss(
            logits, target)


def build_criterion(kind, pw_t, focal_gamma=2.0, auc_lambda=1.0):
    """按 --loss 构造训练目标。bce 是历史默认值（全部旧实验都用它）。"""
    if kind == "bce":
        return nn.BCEWithLogitsLoss(pos_weight=pw_t)
    if kind == "focal":
        return FocalLoss(gamma=focal_gamma, pos_weight=pw_t)
    if kind == "auc":
        return AucMarginLoss(nn.BCEWithLogitsLoss(pos_weight=pw_t),
                             lam=auc_lambda)
    raise ValueError(f"未知损失 {kind}")



class EMA:
    """参数指数滑动平均。噪声标签场景下比"选某一轮的权重"稳，通常 +0.3~1 个点。

    v7 的曲线显示 ep7 之后 loss 继续降而 AUC 掉（过拟合），说明"最后一轮"并不
    可信；EMA 相当于把最后若干轮的权重做一次加权平均，落在更宽的最优点上。
    """

    def __init__(self, model, decay=0.999):
        sd = model.state_dict()
        self.decay = decay
        self.shadow = {k: v.detach().clone().float()
                       for k, v in sd.items() if v.dtype.is_floating_point}
        self.exact = {k: v.detach().clone()
                      for k, v in sd.items() if not v.dtype.is_floating_point}
        self.backup = None

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)

    def state_dict(self):
        return {**self.shadow, **self.exact}

    def apply_to(self, model):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.state_dict())

    def restore(self, model):
        if self.backup is not None:
            model.load_state_dict(self.backup)
            self.backup = None


def seed_all(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------- SAM / ASAM
# 两段式最坏邻域更新（Foret et al. 2021 / Kwon et al. 2021 ASAM）：
#   ① 在 w 处算梯度 g，把权重推到 w + ε，ε = ρ·g/‖g‖（ASAM 用 ρ·|w|·g/‖|w|·g‖）
#   ② 在 w + ε 处再算一次梯度，把权重退回 w，用 ② 的梯度做 optimizer step
# 关键：推理时权重是普通权重，不额外存"最坏权重"，评测口径完全不变。
# 与 GradScaler 的冲突：一个 optimizer 在一个 step 内只能 unscale_ 一次，
# 而 SAM 需要两次反传。所以 SAM 分支手动做 loss scaling，完全不碰 scaler 状态机。
def sam_eps(model_params, rho: float, adaptive: bool = False, eps: float = 1e-12):
    """返回扰动向量列表（与 model_params 等长，跳过无梯度参数）。"""
    ps = [p for p in model_params if p.grad is not None]
    if not ps or rho <= 0:
        return ps, []
    if adaptive:
        e = [p.grad.detach() * p.detach().abs() for p in ps]
        nrm = torch.norm(torch.stack([x.norm(2) for x in e]), 2)
        return ps, [rho * x / (nrm + eps) for x in e]
    nrm = torch.norm(torch.stack([p.grad.detach().norm(2) for p in ps]), 2)
    return ps, [rho * p.grad.detach() / (nrm + eps) for p in ps]


@torch.no_grad()
def sam_shift(ps, e_w, sign: float = 1.0):
    """sign=+1 推到最坏点，-1 退回原点。"""
    for p, e in zip(ps, e_w):
        p.add_(e, alpha=sign)


@torch.inference_mode()
def evaluate(model, loader, device, with_view: bool = False):
    model.eval()
    ys, ps, sids, vps = [], [], [], []
    for batch in loader:
        x, y, sid = batch[0], batch[1], batch[2]
        x = x.to(device, non_blocking=True)
        vp = batch[3].to(device, non_blocking=True) if with_view else None
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            p = model(x, vp) if with_view else model(x)
        ps.append(torch.sigmoid(p.float()).cpu())
        ys.append(y)
        sids += list(sid)
        if with_view:
            vps += vp.cpu().tolist()
    if with_view:
        return torch.cat(ys).numpy(), torch.cat(ps).numpy(), sids, vps
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), sids


def parse_view_weight(s):
    """'AP=1.5,LL=1.2' → {'AP': 1.5, 'LL': 1.2}"""
    if not s:
        return None
    out = {}
    for kv in s.split(","):
        k, _, v = kv.partition("=")
        if k.strip():
            out[k.strip().upper()] = float(v)
    return out or None


def load_view_of_study(data_root, split):
    """Study_id → 主导体位（统一用 data.dominant_view：众数，并列按前位优先）

    ⚠️ 2026-10-29 修正：原实现是 `x.iloc[0]`（首图体位）。首图体位把一个
    PA+LATERAL 的 Study 整体算成 PA，valid 上 Study 级体位因此与真实构成有偏差，
    进而让"按 test 体位分布加权"的选优口径失真（详见 14-数据审计与体位漂移诊断.md）。
    现在与 eval_pool.py / tools/eval_viewcond.py 共用同一口径。
    """
    from data import dominant_view

    df = pd.read_csv(f"{data_root}/{split}.csv", encoding="utf-8-sig", dtype=str)
    return {sid: dominant_view(list(g.fillna("NA")))
            for sid, g in df.groupby("Study_id", sort=False).ViewPosition}


def view_dist(data_root, split="test"):
    """test 集的体位构成（按 Study 主导体位统计，作为分层加权的目标分布）"""
    vp = load_view_of_study(data_root, split)
    v = pd.Series(list(vp.values())).value_counts(normalize=True)
    return v.to_dict()


def stratified_macro_auc(y, p, sids, vp, target_dist, min_n=20):
    """按体位分层算 macro-AUC，再按目标分布加权。

    为什么要这个选优口径（2026-10-28 实测）：
        valid 的体位构成与 test 不同 —— AP 55.3% vs 63.8%，PA 19.4% vs 12.9%。
        而模型在 AP 上明显更差（融合模型 AP 0.7411、PA 0.8653、LATERAL 0.8906）。
        用 valid 原始 AUC 选 best，等于把 PA/LATERAL 的表现也算进去，选出的是
        "在测试集里占比下降的体位"上更好的 epoch。改成本口径后，选出的 best
        在 AP 上更优，与线上构成一致。
    """
    vp_arr = np.array([vp.get(s, "NA") for s in sids])
    num = den = 0.0
    for v, w in target_dist.items():
        k = vp_arr == v
        if k.sum() < min_n:
            continue
        a, _ = macro_auc(y[k], p[k])
        if np.isnan(a):
            continue
        num += a * w
        den += w
    return num / den if den > 0 else float("nan")


def study_view_of(sid_img, vp_img):
    """图级体位 → Study 级主导体位（统一口径，见 data.dominant_view）"""
    from data import study_views
    return study_views(sid_img, vp_img)


def per_view_auc(y_stu, p_stu, sid_stu, vp_study, min_n=20, names=None):
    """Study 级 Macro-AUC 按体位拆解 —— AP 组是当前唯一真短板，必须每轮可见

    names: 分组显示名。默认体位 5 类；开朝向辅助头（T3）时传 ORIENTATIONS（3 类）。
           数据集侧把辅助标签存成索引、再经 study_views 映射回 VIEW_POSITIONS 名，
           所以朝向头的分组键会是 "AP"/"PA"（实为 Recumbent/Erect）——按位重命名即可。
    """
    grp = names or VIEW_POSITIONS
    out = {}
    for i, v in enumerate(VIEW_POSITIONS[1:len(grp)]):
        k = np.array([vp_study.get(s, "NA") == v for s in sid_stu])
        if k.sum() < min_n:
            continue
        a, _ = macro_auc(y_stu[k], p_stu[k])
        if not np.isnan(a):
            out[grp[i + 1]] = round(float(a), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/mock")
    ap.add_argument("--model", default="efficientnet_b0",
                    choices=list(HEADS))
    ap.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True,
                    help="--no-pretrained = 从零训练（合规保底路线）")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--pos-weight", choices=["auto", "none"], default="auto",
                    help="加权BCE：按类别频率倒数，截断到[1,cap]——过强会伤AUC")
    ap.add_argument("--pos-weight-cap", type=float, default=10.0,
                    help="pos_weight 上限。v0 用 10 时类别 1/2（阳性率 2.8%%/4.3%%）"
                         "被压得过重，AUC 未获益；建议 3~5")

    ap.add_argument("--pos-weight-values", default="",
                    help="逐类 pos_weight，逗号分隔 10 个值，直接覆盖 auto+cap 的结果。"
                         "用于逐类控制（例：idx3 放开到 12.2 而 idx0 仍压 5.0）。"
                         "留空=原行为（auto + cap），不影响任何历史实验。")
    ap.add_argument("--dropout", type=float, default=0.2,
                    help="分类头 dropout。v1 在 320px/15 轮时第 5 轮就见顶、之后"
                         "loss 降而 AUC 掉（过拟合），v2 调到 0.35")
    ap.add_argument("--strong-aug", action="store_true",
                    help="强增强：裁 75~100%%、旋转 ±8°、随机擦除 15%%、"
                         "对比度/亮度 ±20%%（v1 过拟合后启用）")
    ap.add_argument("--pad-aug", action="store_true",
                    help="pad 增强（2026-11-01）：**不裁**，整图缩到 88~100%% 后随机贴到 "
                         "s×s 画布。用途是修「训练裁 85~100%%（等于放大 0~8%%）、推理不裁」"
                         "这个一致性缺陷——实测 v7 在 crop_85 下掉 0.0086，说明它学到的是"
                         "局部放大先验而非裁剪不变性（47 号 §3）。与 --strong-aug 互斥。")
    ap.add_argument("--crop-lo", type=float, default=None, metavar="F",
                    help="训练随机裁剪的面积下限（0~1），默认 0.85（--strong-aug 时 0.75）。"
                         "对应放大倍数 1/sqrt(F)：0.85→1.00~1.085、0.75→1.00~1.155、"
                         "0.70→1.00~1.195。2026-11-02 新增：pad(=不放大) 320 −0.0114 / "
                         "384 −0.0048，而 crop 0.85 更好 → 上限随放大上升，故把放大强度"
                         "做成可调单因子（台账 §59）。与 --pad-aug 互斥。")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--view-weight", default=None,
                    help="按体位过采样，如 \"AP=1.5\"（可逗号多组）。实测 valid 上 "
                         "AP 体位 AUC 0.7411 vs PA 0.8653。⚠️ 2026-10-31 口径订正："
                         "test 主导体位里 AP 占 63.8%% 是 **Study 级**，同口径下 "
                         "train 是 54.4%%（不是 40%%，40%% 是图级）")
    ap.add_argument("--view-match", default=None, metavar="SPLIT",
                    help="按 SPLIT 的 Study 级主导体位构成重采样，如 --view-match valid。"
                         "⛔ SPLIT=test 会被拒绝（规则第 5 条：不得用测试集统计量拟合参数）。"
                         "与 --view-weight 互斥")
    ap.add_argument("--select-by", choices=["auc"], default="auc",
                    help="选 best.pt 的标准：auc=valid 原始 Study-AUC（唯一允许值）。"
                         "原 view 选项已于 2026-10-31 移除：它按 test.csv 的 Study 级体位"
                         "构成加权选 ckpt，违反规则第 5 条「测试集不得用于 checkpoint 选择"
                         "或任何参数拟合」。需要看体位加权指标请离线跑 tools/view_shift.py，"
                         "且该指标只可用于事后解释 gap，不得作为选优/调参依据")
    ap.add_argument("--cache", default=None,
                    help="预缩放缓存根（tools/make_cache.py 生成）")
    ap.add_argument("--pack", default=None,
                    help="打包目录（tools/pack_npy.py 生成）——比 --cache 快一个数量级，优先用")
    ap.add_argument("--tag", default=None, help="输出目录名；缺省按配置自动生成")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--seed", type=int, default=42,
                    help="随机种子（权重初始化之后的增强/打乱/shuffle）。"
                         "同配置不同种子的模型误差独立，是比'换配置'更可靠的集成来源")
    ap.add_argument("--fold", default=None,
                    help="交叉验证折文件（.npz，含 train_rows/valid_rows 两个行索引数组）。"
                         "给出后训练/验证都从 train.npy 取子集，官方 valid 集不参与。"
                         "由 tools/make_folds.py 生成；两台机器必须用同一份折文件")
    ap.add_argument("--study-mil", action="store_true",
                    help="Study 级训练：同 Study 所有图同 batch，sigmoid 后按 Study 平均再算 BCE。"
                         "对齐官方评分单位，避免把 Study 标签复制到每张图上造成的标签噪声")
    ap.add_argument("--study-batch", type=int, default=16,
                    help="--study-mil 时每 batch 的 Study 数（图数 ≈ 该值 × 1.64）")
    ap.add_argument("--ema", action="store_true",
                    help="启用参数指数滑动平均（每轮额外评估一次 EMA 权重，两者取优）")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--save-last", type=int, default=0,
                    help="保留最近 K 轮权重为 epNN.pt，供预测级集成（0=不保留）")
    ap.add_argument("--label-smoothing", type=float, default=0.0, metavar="E",
                    help="二值标签平滑：y' = y*(1-E) + 0.5*E。2026-11-06 新增，"
                         "针对赛方 Predict_class 里噪声标签（CheXpert 系 '0 混未提及'）。"
                         "0=关闭。BCE/Study-MIL 都支持连续目标。")
    ap.add_argument("--loss", choices=["bce", "focal", "auc"], default="bce",
                    help="训练目标：bce（历史默认）/ focal（压低易样本）/ "
                         "auc（BCE + 成对排序，直接优化 AUC）")
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--auc-lambda", type=float, default=1.0)
    ap.add_argument("--init", default=None,
                    help="额外初始化权重（torchvision 架构的 state_dict）。用于加载 "
                         "ImageNet-12k/22k 预训练——torchvision 只发布 1k 版本，"
                         "timm 的更强权重可由 tools/convert_timm_init.py 转换得到。"
                         "分类头形状不符会被跳过，其余逐项载入")
    ap.add_argument("--view-cond", action="store_true",
                    help="体位条件化：把 ViewPosition 编码成 embedding 做 FiLM 调制 "
                         "（h*(1+γ)+β，γ/β 零初始化 → 起点与不加体位逐位相同）。"
                         "动机：AP 组 Study-AUC 0.745 vs PA 0.873，而 test 里 AP 占 62.6%%，"
                         "12 个模型在 AP 组全撞 0.719–0.745 的窄带")
    ap.add_argument("--view-emb", type=int, default=64, help="体位 embedding 维度")
    ap.add_argument("--drop-path", type=float, default=None, metavar="P",
                    help="随机深度最大 stage 概率。默认 None = 框架默认（torchvision "
                         "ConvNeXt 自带 0.1，逐 stage 0.006→0.1）。已核对：该参数不改变 "
                         "state_dict 的 key 与形状，strict=True 可交叉加载、eval 输出逐位"
                         "相同 → 推理端零改动。68 个历史 run 全部用的默认 0.1")
    ap.add_argument("--rel-layer", action="store_true",
                    help="类别关系层：logits' = logits + sigmoid(logits)@W.T，W 是 "
                         "10x10 且零初始化（起点 ≡ 不加）。动机：c8 是唯一"
                         "「既真弱又测得准」的类，其信息半个挂在 c4 上（条件共现 0.499）")
    ap.add_argument("--rel-init", type=float, default=0.0,
                    help="rel_w 的随机初始化尺度（默认 0=零初始化，恒等起点）")
    ap.add_argument("--rel-lr", type=float, default=None,
                    help="rel_w 单独学习率；缺省 = 主 lr 的 10 倍（W 量级 0.1~1，"
                         "2e-4 太慢）")
    ap.add_argument("--rec-weight", type=float, default=0.0,
                    help="重建辅助解码器的 MSE 损失权重（0=关闭）。自监督：只用官方 "
                         "train 的图本身，把最后一层特征重建回 1/4 分辨率灰度图。"
                         "动机见 model.RecNet；文献 DEEPNOID 报 AP +0.0179")
    ap.add_argument("--rec-channels", type=int, default=128,
                    help="重建解码器最宽通道数（默认 128，约 195k 参数）")
    ap.add_argument("--aux-view", type=float, default=0.0,
                    help="体位辅助分类损失权重（0=关闭）。用主特征额外预测体位，"
                         "逼迫骨干编码投照几何信息；该头推理时丢弃，不需要外部体位输入")
    ap.add_argument("--adv-view", type=float, default=0.0,
                    help="★ 体位对抗去偏置的权重（0=关闭）。>0 时建体位辅助头，但梯度经"
                         "梯度反转层反号回传 → 特征被推向「看得出病、看不出体位」。"
                         "与 --aux-view 方向相反（正面监督 vs 对抗），两者互斥。"
                         "参考 Pereira et al., MIDL 2023：基线未训练也能把投影分到 "
                         "AUC 99.28，加 label-conditional 梯度反转后降到 61.18。"
                         "⚠️ 与 --aux-view/--aux-orient/--view-cond 均互斥（无法归因）")
    ap.add_argument("--adv-ramp-epochs", type=float, default=0.0,
                    help="★ 对抗 λ 预热轮数。0=关闭（恒定 adv-view，v122 就是这样崩的："
                         "常数 0.2 从第一步反传，模型选择「直接毁掉特征」而非「只去掉体位信息」）。"
                         ">0 时前 N 轮把 λ 从 0 线性推到 1，λ 同时缩放反转系数与 CE 权重。"
                         "建议 2~4（12 轮配方的 1/6~1/3）")
    ap.add_argument("--aux-orient", type=float, default=0.0,
                    help="T3 朝向辅助头（Recumbent/Erect）的 CE 权重，0=关闭。"
                         "与 --aux-view 互斥。PatientOrientation 与 ViewPosition 是两个不同"
                         "信号（立/卧 vs 前后位/侧位），train 分布 Erect 23651 / Recumbent 3386 / "
                         "空 3307；该头推理时丢弃，部署不需要外部输入")
    ap.add_argument("--mixup", type=float, default=0.0,
                    help="Mixup 的 Beta(α,α) 参数，0=关闭。《补充说明》第4条明确允许 "
                         "Mixup/CutMix。多标签必须用 max 合并标签——线性插值会造出"
                         "\"半个病\"这种不存在的标签，等价于给所有类注入虚假负例")
    ap.add_argument("--sam-rho", type=float, default=0.0,
                    help="SAM/ASAM 的扰动半径 ρ，0=关闭。>0 时每步做两段式：先按当前梯度"
                         "把权重推到最坏邻域 w+ε，再在 w+ε 处算梯度并回退到 w 更新。"
                         "代价是前向/反向各 2 倍（墙钟约 1.9x）。"
                         "推理完全不受影响（权重仍是普通权重），零合规风险")
    ap.add_argument("--sam-adaptive", action="store_true",
                    help="ASAM：扰动按 |w| 逐参数缩放后再全局归一，对尺度差异大的层更稳。"
                         "需配合 --sam-rho>0")
    ap.add_argument("--amp-dtype", choices=["fp16", "bf16"], default="fp16",
                    help="混合精度 dtype。默认 fp16 = 历史全部实验的行为；"
                         "bf16 用于 GroupNorm 骨干（BiT 全 GN）—— GN 的方差在 fp16 "
                         "下易失精度，bf16 与 fp32 同动态范围，不需要 loss scaling")
    ap.add_argument("--norm", choices=["imagenet", "bit", "clip"], default="imagenet",
                    help="输入归一化方案。imagenet=全项目历史默认；bit=mean/std 全 0.5 "
                         "（等价把像素映射到 [-1,1]），BiT-M 权重的原生预处理。"
                         "换预训练来源时这里必须一起换，否则第一层响应失真。"
                         "该值会写进 meta.json，推理侧自动恢复")
    ap.add_argument("--soft-label", default=None,
                    help="教师软标签 .npz（tools/gen_soft_labels.py 产物）。给了就做知识蒸馏："
                         "loss = α·原损失(硬标签) + (1-α)·BCE(软标签)。"
                         "软标签按 train.csv 有效行号索引，要求 --pack 的索引与之同序。"
                         "合规：教师只是训练期的监督信号来源，不进推理、不占 500MB，"
                         "且教师本身也是赛方训练集上训出来的，无外部信息")
    ap.add_argument("--kd-alpha", type=float, default=0.5,
                    help="蒸馏时硬标签损失权重 α（软标签权重 = 1-α）。"
                         "0.5 是常见起点；α=1 等于关掉蒸馏")
    args = ap.parse_args()
    # 重建辅助解码器权重：**必须在下面所有 args 校验之前取出**，
    # 否则校验块里引用会 UnboundLocalError（2026-11-08 踩过一次，v119/v120 立刻崩）
    REC_W = float(getattr(args, "rec_weight", 0) or 0)
    if args.aux_orient > 0 and args.aux_view > 0:
        raise SystemExit("--aux-orient 与 --aux-view 互斥：一个辅助头只能有一种标签。"
                         "要同时测两种信号请分两次跑（否则无法归因）")
    if args.adv_view > 0 and (args.aux_view > 0 or args.aux_orient > 0):
        raise SystemExit("--adv-view 与 --aux-view/--aux-orient 互斥：同一个辅助头不能"
                         "同时正向监督又对抗反转（方向相反，混起来无法归因）")
    if args.adv_view > 0 and args.view_cond:
        raise SystemExit("--adv-view 与 --view-cond 互斥：FiLM 让模型**用上**体位，"
                         "对抗让模型**丢掉**体位，两者直接对冲")
    if args.aux_orient > 0 and args.view_cond:
        raise SystemExit("--aux-orient 与 --view-cond 互斥：FiLM 的条件输入是体位，"
                         "辅助头标签是朝向，混在一起无法归因")
    if args.mixup > 0 and args.study_mil:
        raise SystemExit("--mixup 与 --study-mil 互斥：混合后 batch 内的 Study 归属已不存在")
    if args.mixup > 0 and args.view_cond:
        raise SystemExit("--mixup 与 --view-cond 互斥：混合图的体位无定义")
    if (args.view_match or "").lower() == "test":
        raise SystemExit(
            "⛔ --view-match test 被拒绝：按测试集体位构成重采样 = 把测试集统计量\n"
            "   拟合进训练参数，违反规则第 5 条，严重档为「取消本届成绩并公示」。\n"
            "   本地合规的替代：--view-match valid（或 train），或 tools/view_shift.py 做事后诊断。")

    # 重建辅助解码器：与所有体位相关通路互斥，保证单变量归因
    if REC_W > 0:
        for _k, _v in (("--view-cond", args.view_cond), ("--aux-view", args.aux_view > 0),
                       ("--aux-orient", args.aux_orient > 0), ("--adv-view", args.adv_view > 0),
                       ("--rel-layer", args.rel_layer)):
            if _v:
                raise SystemExit(f"--rec-weight 与 {_k} 互斥：重建辅助任务要单独归因，"
                                 f"混开无法判断增益来自哪条通路")
        if args.model not in ("convnext_tiny", "convnext_small", "convnext_base"):
            raise SystemExit(f"--rec-weight 需要 convnext 家族（收到 {args.model}）："
                             f"解码器要接 features 的输出特征图")
        if REC_W < 0:
            raise SystemExit("--rec-weight 必须 ≥ 0")

    if args.soft_label:
        if not args.pack:
            raise SystemExit("--soft-label 需要 --pack（软标签按打包数组的行下标索引）")
        if args.study_mil:
            raise SystemExit("--soft-label 与 --study-mil 互斥（软标签是图级，MIL 是 Study 级损失）")
        if args.mixup > 0:
            raise SystemExit("--soft-label 与 --mixup 互斥：混合后软标签也该按同样 lam 混合，"
                             "当前实现没有做，静默不混合会学到错配的监督信号")
        if not (0.0 < args.kd_alpha <= 1.0):
            raise SystemExit("--kd-alpha 必须在 (0, 1] 之间")

    seed_all(args.seed)
    from data import set_norm
    _nm, _ns = set_norm(args.norm)
    print(f"[归一化] {args.norm} | mean={_nm} std={_ns}")
    global AMP_DTYPE
    AMP_DTYPE = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    print(f"[精度] {args.amp_dtype}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # MIL 下每个 batch 的图片数不同（16 个 Study 可能 16 张也可能 40 张），
    # benchmark=True 会为每个新 shape 重新搜 kernel —— 实测把一轮从 220s 拖到 745s。
    # 固定 batch_size 时 benchmark 才有收益。
    torch.backends.cudnn.benchmark = not args.study_mil
    if args.study_mil:
        print("[cudnn] 关闭 benchmark（MIL 的 batch 图片数可变，开启会反复重新选 kernel）")

    tag = args.tag or (f"{args.model}_{args.img_size}"
                       f"{'_pre' if args.pretrained else '_scratch'}")
    out_dir = Path(args.out_root) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # 交叉验证：给了 --fold 就改用 train.npy 的行子集，valid 不再是官方 valid 集。
    # 动机（2026-10-29）：valid 只有 434 个有效观测（患者内 ICC=0.154 折算），
    # 配对分辨力 0.0052；train 有 15351 个，5-fold OOF 能把分辨力压到 ~0.001。
    row_subsets, splits = None, ("train", "valid")
    if args.pad_aug:
        # pad 增强只在 pack 路径实现（XrayDataset 走 PIL 管线，未接 pad）。
        # 静默失效是"静默 bug"类坑，宁可硬报错。
        if not args.pack:
            raise SystemExit("--pad-aug 需要 --pack（XrayDataset 分支未实现 pad 增强）")
        if args.strong_aug:
            raise SystemExit("--pad-aug 与 --strong-aug 互斥（前者取代裁剪，不是叠加）")
        if args.crop_lo is not None:
            raise SystemExit("--crop-lo 与 --pad-aug 互斥（pad 不裁剪，裁剪下限无意义）")
    # ⚠️ 这一段必须在 if args.pad_aug 之外 —— 否则不用 pad 时校验永不触发
    if args.crop_lo is not None:
        if not (0.30 <= args.crop_lo <= 1.0):
            raise SystemExit("--crop-lo 必须在 0.30~1.0 之间（实测合理区间）")
        if args.strong_aug:
            raise SystemExit("--crop-lo 与 --strong-aug 互斥（后者已固定 0.75，会覆盖本参数）")
    if args.fold:
        _z = np.load(args.fold)
        row_subsets = (_z["train_rows"], _z["valid_rows"])
        splits = ("train", "train")
        print(f"[CV] fold={Path(args.fold).stem}  "
              f"训练 {len(row_subsets[0])} 图 / 验证 {len(row_subsets[1])} 图")
        if not args.pack:
            raise SystemExit("--fold 必须配合 --pack（子集索引基于打包数组）")

    # 辅助头：标签可以是体位（T2）或朝向（T3），二选一；adv_view>0 时复用体位头做对抗
    AUX_FIELD = "orient" if args.aux_orient > 0 else "view"
    AUX_NAMES = ORIENTATIONS if AUX_FIELD == "orient" else VIEW_POSITIONS
    AUX_W = (args.aux_orient if args.aux_orient > 0
             else (args.adv_view if args.adv_view > 0 else args.aux_view))

    # 对抗 λ 预热：基线 adv_view 是「终值」，训练中按 Ganin 调度从 0 推到它。
    # 为什么必须预热（v122 教训）：常数系数从第一个 step 就反传时，BCE 还没建立
    # 病理特征，「把特征整体破坏」比「只抹掉体位信息」更容易降 loss —— 模型一步
    # 就选了这个退化解（loss 3.8、AUC 0.49、best 停在 ep1）。
    ADV_BASE = float(args.adv_view)
    ADV_RAMP = float(getattr(args, "adv_ramp_epochs", 0) or 0.0)
    if ADV_RAMP > 0 and ADV_BASE <= 0:
        raise SystemExit("--adv-ramp-epochs 只在 --adv-view > 0 时有意义（当前 adv-view=0）")
    if ADV_RAMP > args.epochs:
        raise SystemExit(f"--adv-ramp-epochs({ADV_RAMP}) 不能超过 --epochs({args.epochs})，"
                         "否则 λ 永远到不了 1")

    # 蒸馏：软标签按**原始数组下标**（= train.csv 有效行号）取，与 fold 子集天然兼容。
    soft_arr = None
    if args.soft_label:
        _sz = np.load(args.soft_label)
        soft_arr = _sz["probs"].astype(np.float32)
        print(f"[蒸馏] 软标签 {args.soft_label}  shape={soft_arr.shape}  "
              f"α(硬)={args.kd_alpha}  软权重={1-args.kd_alpha:.2f}")
        if soft_arr.shape[1] != 10:
            raise SystemExit(f"软标签类别数 {soft_arr.shape[1]} ≠ 10")

    tr_ds, va_ds, tr_loader, va_loader = build_loaders(
        args.data_root, size=args.img_size, batch_size=args.batch_size,
        workers=args.workers, cache=args.cache, pack=args.pack,
        strong=args.strong_aug, pad=args.pad_aug, crop_lo=args.crop_lo,
        view_weight=parse_view_weight(args.view_weight),
        view_match=args.view_match,
        # 只要模型要用体位（条件化）或要预测体位/朝向（辅助损失），管线就得带上这一列
        with_view=bool(args.view_cond or args.aux_view > 0 or args.aux_orient > 0
                       or args.adv_view > 0),
        row_subsets=row_subsets, splits=splits, aux_field=AUX_FIELD,
        soft=soft_arr)
    print(f"[数据] 训练 {len(tr_ds)} 图 / {tr_ds.n_study} Study ｜ "
          f"验证 {len(va_ds)} 图 / {va_ds.n_study} Study")

    if args.study_mil:
        from data import PrefetchLoader
        sampler = StudyBatchSampler(tr_ds.rows, args.study_batch)
        tr_loader = DataLoader(tr_ds, batch_sampler=sampler, num_workers=0,
                               pin_memory=True)
        if args.workers == 0:
            tr_loader = PrefetchLoader(tr_loader, depth=4)
        n_img = sum(len(v) for v in sampler.groups.values())
        print(f"[MIL] Study 级训练：{len(sampler)} batch/轮，"
              f"每 batch {args.study_batch} 个 Study（约 {n_img/len(sampler):.1f} 张图）；"
              f"多图 Study {sum(1 for v in sampler.groups.values() if len(v)>1)} 个"
              f"（占 {sum(1 for v in sampler.groups.values() if len(v)>1)/len(sampler.groups)*100:.1f}%）")

    # valid 体位（合规）：用于每轮打印 AP/PA 分组 AUC —— 诊断不违规；
    # test 体位构成（tgt_view）**永不加载**，见 --select-by 的说明。
    vp_valid, tgt_view = load_view_of_study(args.data_root, "valid"), None

    use_tv_pretrained = args.pretrained and not args.init
    model = replace_head(build_model(args.model, use_tv_pretrained, args.drop_path),
                         args.model, dropout=args.dropout)
    WITH_VIEW = bool(args.view_cond or AUX_W > 0)
    # 是否需要模型走 return_aux 三元出口（体位辅助头 / 重建辅助解码器都要）
    WITH_AUX = bool(WITH_VIEW or REC_W > 0)
    if REC_W > 0:
        from model import add_rec_decoder
        model = add_rec_decoder(model, channels=args.rec_channels)
        _n = sum(p.numel() for p in model.decoder.parameters())
        print(f"[重建辅助] 解码器 {_n/1e3:.0f}k 参数，目标 = 1/4 分辨率灰度图"
              f"（{args.img_size//4}×{args.img_size//4}），MSE 权重 {REC_W}"
              f" → 自监督约束解剖结构，推理时该分支不计算")
    if args.rel_layer:
        if WITH_VIEW:
            raise SystemExit("--rel-layer 与体位条件化不能同时开（见 model.RelNet 说明）")
        from model import add_rel_layer
        model = add_rel_layer(model, init_scale=args.rel_init)
        print(f"[关系层] logits' = logits + σ(logits)@W.T，W 10x10 零初始化"
              f"（init_scale={args.rel_init}）→ 起点逐位等于无关系层")
    if WITH_VIEW:
        model = add_view_cond(model, n_view=len(VIEW_POSITIONS),
                              emb=args.view_emb, aux_view=AUX_W > 0,
                              n_aux=aux_num_classes(AUX_FIELD),
                              adv=args.adv_view)
        if args.view_cond:
            print(f"[体位条件化] FiLM：view_emb {args.view_emb}d → γ/β 各 "
                  f"{model.classifier[0].normalized_shape[0]}d，零初始化（起点 ≡ 无条件）")
        if AUX_W > 0 and args.adv_view > 0:
            _n = aux_num_classes(AUX_FIELD)
            print(f"[体位对抗] 标签={AUX_FIELD}（{_n} 类），梯度反转系数 {args.adv_view}"
                  f"、CE 权重 {args.adv_view} → 特征被推向「看不出体位」")
            if ADV_RAMP > 0:
                print(f"[体位对抗] λ 预热：前 {ADV_RAMP:g} 轮 λ 线性 0 → 1，"
                      f"终值系数 {ADV_BASE:g}"
                      f"（ep1 平均 λ≈{ADV_BASE*min(1.0,0.5/ADV_RAMP):.3f}）")
            else:
                print("[体位对抗] ⚠️ 无预热（--adv-ramp-epochs 0）：v122 在同样设置下崩塌"
                      "（loss 3.8 / AUC 0.49 / best 停在 ep1），常数系数从第一步就反传")
            print("[体位对抗] ⚠️ 若 auc_AP 不涨而 auc_study 掉，说明体位携带真实诊断信息，"
                  "方向应停；两种结局都要记档")
        elif AUX_W > 0:
            _n = aux_num_classes(AUX_FIELD)
            print(f"[辅助头] 标签={AUX_FIELD}（{_n} 类：{ORIENTATIONS if AUX_FIELD=='orient' else VIEW_POSITIONS}）"
                  f"，CE 权重 {AUX_W}（该头推理时丢弃 → 部署不需要外部输入）")
        if not args.view_cond:
            print("[体位条件化] 关闭 FiLM，只训练辅助体位头（部署安全的变体）")
    model = model.to(device)

    if args.init:
        # 只载入形状完全匹配的项：分类头是 1000 类 vs 我们的 10 类，必然被跳过。
        # 用 strict=False + 手工过滤，避免形状不符直接抛异常。
        init_sd = torch.load(args.init, map_location="cpu", weights_only=True)
        msd = model.state_dict()
        keep = {k: v for k, v in init_sd.items()
                if k in msd and msd[k].shape == v.shape}
        skipped = [k for k in msd if k not in keep]
        model.load_state_dict(keep, strict=False)
        print(f"[初始化] {args.init}：载入 {len(keep)} 项，"
              f"跳过 {len(skipped)} 项（分类头/形状不符）")
    n_params = sum(p.numel() for p in model.parameters())
    size_mb = n_params * 4 / 1e6
    print(f"[模型] {args.model} {'预训练' if args.pretrained else '从零'} | "
          f"{n_params/1e6:.1f}M 参数 | fp32 约 {size_mb:.0f} MB"
          f"{' ⚠️超500MB红线' if size_mb > 500 else '（500MB红线内）'}")

    if args.pos_weight == "auto":
        if args.study_mil:
            # MIL 下必须按 Study 统计阳性率：图级统计会让多图 Study 被重复计数
            seen, yy = set(), []
            for _, sid, yv in tr_ds.rows:
                if sid not in seen:
                    seen.add(sid)
                    yy.append(yv)
            arr = np.array(yy)
            pos = arr.sum(0)
            neg = len(arr) - pos
        else:
            pos = np.array([r[2] for r in tr_ds.rows]).sum(0)
            neg = len(tr_ds.rows) - pos
        pw = np.clip(neg / np.maximum(pos, 1), 1.0, args.pos_weight_cap)
        print(f"[损失] pos_weight: {np.round(pw, 1).tolist()}")
        # 逐类覆盖（2026-10-31）：标量 cap 只能整体缩放，无法做到"idx0 压回 5、idx3 放到 12"。
        # 两台机器的 cap 实验合起来看，增益集中在 idx3、损失集中在 idx0，必须逐类给。
        if args.pos_weight_values:
            vals = [float(x) for x in args.pos_weight_values.split(",") if x.strip()]
            if len(vals) != NUM_CLASSES:
                raise ValueError(f"--pos-weight-values 需要 {NUM_CLASSES} 个值，收到 {len(vals)} 个")
            pw = np.array(vals, dtype=np.float64)
            print(f"[损失] 逐类覆盖 pos_weight: {np.round(pw, 1).tolist()}（cap={args.pos_weight_cap} 已失效）")
        pw_t = torch.tensor(pw, dtype=torch.float32, device=device)
    else:
        pw_t = None
    crit = build_criterion(args.loss, pw_t, args.focal_gamma, args.auc_lambda)
    print(f"[损失] 目标 = {args.loss}" +
          (f" γ={args.focal_gamma}" if args.loss == "focal" else "") +
          (f" λ={args.auc_lambda}" if args.loss == "auc" else ""))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    if args.rel_layer and hasattr(model, "rel_w"):
        # rel_w 单独一组：量级 ~0.1，主 lr 2e-4 下 12 轮爬不出去。
        # 其余参数保持原配方不动 —— 这样与 v72 的差异只有关系层本身。
        rel_lr = args.rel_lr if args.rel_lr is not None else args.lr * 10
        opt = torch.optim.AdamW([
            {"params": [p for n, p in model.named_parameters()
                        if n != "rel_w"], "lr": args.lr,
             "weight_decay": args.weight_decay},
            {"params": [model.rel_w], "lr": rel_lr, "weight_decay": 0.0},
        ], lr=args.lr, weight_decay=args.weight_decay)
        print(f"[关系层] 独立参数组：lr={rel_lr:g}（主 lr {args.lr:g} 的 "
              f"{rel_lr/args.lr:.0f}x）、wd=0")
    steps_per_epoch = max(len(tr_loader), 1)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup_steps, 1.0)
        if s < warmup_steps else
        0.5 * (1 + np.cos(np.pi * (s - warmup_steps) / max(total_steps - warmup_steps, 1))))
    # bf16 的动态范围与 fp32 相同，不需要 loss scaling（scaler 反而会干扰）
    # SAM 分支手动做 scaling（见内循环），此时必须关掉 scaler
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(args.amp_dtype == "fp16" and args.sam_rho <= 0))
    if args.sam_rho > 0:
        print(f"[SAM] ρ={args.sam_rho} adaptive={args.sam_adaptive} "
              f"→ 每步两次前向/反向（墙钟约 1.9x）；推理权重不变")
    if args.sam_rho > 0 and args.sam_rho > 0.5:
        print(f"[SAM] ⚠️ ρ={args.sam_rho} 偏大，常用 0.01~0.1（Adam 家族），"
              f"0.5 以上多用于 SGD")
    ema = EMA(model, args.ema_decay) if args.ema else None

    meta = {"args": vars(args), "n_params": n_params, "size_mb_fp32": size_mb,
            "best_auc": 0.0, "history": []}
    best = 0.0
    def score_now():
        """跑一遍 valid，返回与选优/台账相关的全套指标。"""
        if WITH_VIEW:
            y_img, p_img, sid_img, vp_img = evaluate(model, va_loader, device,
                                                     with_view=True)
            vp_stu = study_view_of(sid_img, vp_img)
        else:
            y_img, p_img, sid_img = evaluate(model, va_loader, device)
            vp_stu = vp_valid or {}
        y_stu, p_stu = aggregate_study(y_img, p_img, sid_img)
        sid_stu = list(dict.fromkeys(sid_img))
        auc_img, _ = macro_auc(y_img, p_img)
        auc_stu, aucs_stu = macro_auc(y_stu, p_stu)
        f1_stu = macro_f1(y_stu, p_stu)
        auc_view = (stratified_macro_auc(y_stu, p_stu, sid_stu, vp_stu, tgt_view)
                    if tgt_view else float("nan"))
        sc = auc_view if (args.select_by == "view" and tgt_view) else auc_stu
        return dict(img=auc_img, study=auc_stu, view=auc_view, f1=f1_stu,
                    score=sc, per=aucs_stu,
                    per_view=per_view_auc(y_stu, p_stu, sid_stu, vp_stu,
                                          names=AUX_NAMES))

    _n_batch = max(1, len(tr_loader))
    for ep in range(args.epochs):
        model.train()
        t0, loss_sum = time.time(), 0.0
        for it, batch in enumerate(tr_loader):
            # λ 预热：按「已走过的轮数比例」推进 p（epoch 内线性细分，避免整轮跳变）
            # 用线性 λ=p 而非 Ganin 原式 2/(1+e^(-10p))-1：原式在 p 上极陡
            # （p=0.1 就到 0.462、p=0.5 到 0.987），对「前 N 轮」这种小窗口等于没预热。
            # 线性版本的语义更明确：第 N 轮结束时 λ 恰好到达终值。
            aux_w_now = AUX_W
            if ADV_RAMP > 0:
                _p = min(1.0, (ep + it / _n_batch) / ADV_RAMP)
                aux_w_now = ADV_BASE * _p
                if hasattr(model, "adv"):
                    model.adv = aux_w_now
            x = batch[0].to(device, non_blocking=True)
            y = batch[1].to(device, non_blocking=True)
            sids = batch[2]
            vp = batch[3].to(device, non_blocking=True) if WITH_VIEW else None
            # 软标签永远是元组末位（PackDataset 保证），避免与 vp 抢位置
            soft = (batch[-1].to(device, non_blocking=True)
                    if soft_arr is not None else None)
            if args.mixup > 0:
                # 多标签 Mixup：标签用**并集(max)**，不用线性插值。
                # 若用 lam*y1+(1-lam)*y2，一个只有气胸的图和一张正常的图混合后，
                # 气胸标签会变成 0.6 —— 相当于告诉模型"这个图只有 0.6 个气胸"，
                # 而 BCE 会把它当 0.4 的负例压，等于给所有类注入虚假负例。
                # 用 max 则语义是"图里出现了任一来源的征象"，与"报告中正面提及"一致。
                lam = float(np.random.beta(args.mixup, args.mixup))
                lam = max(lam, 1.0 - lam)          # 始终以原样本为主，避免过度破坏解剖
                perm = torch.randperm(x.size(0), device=x.device)
                x = lam * x + (1.0 - lam) * x[perm]
                y = torch.maximum(y, y[perm])
            def _fwd_loss():
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    if WITH_AUX:
                        # 条件化时传真实体位；只开辅助头/重建时传 None
                        lg, ax = model(x, vp if args.view_cond else None,
                                       return_aux=True)
                    else:
                        lg, ax = model(x), None
                    yy = y
                    if args.label_smoothing > 0:
                        yy = y * (1.0 - args.label_smoothing) \
                            + 0.5 * args.label_smoothing
                    ls = (study_mil_loss(lg, yy, sids, pw_t) if args.study_mil
                          else crit(lg, yy))
                    if soft is not None:
                        # 知识蒸馏：硬标签项保留（防止学生被教师的系统性偏差带偏），
                        # 软标签项用同一 logits 做 BCE —— 教师输出已是 sigmoid 概率，
                        # 直接当 [0,1] 软目标即可，不需要温度。
                        ls = (args.kd_alpha * ls
                              + (1.0 - args.kd_alpha)
                              * F.binary_cross_entropy_with_logits(lg.float(), soft))
                    if ax is not None and aux_w_now > 0:
                        ls = ls + aux_w_now * F.cross_entropy(ax, vp)
                    if ax is not None and REC_W > 0:
                        # 重建辅助：fp32 算 MSE（fp16 下 80×80 的均方容易下溢）
                        _t = gray_target(x).float()
                        ls = ls + REC_W * F.mse_loss(ax.float(), _t)
                return ls

            opt.zero_grad(set_to_none=True)
            loss = _fwd_loss()
            if args.sam_rho > 0:
                # 手动 loss scaling：GradScaler 在一个 step 内只允许 unscale_ 一次，
                # 而 SAM 必须两次反传，所以这里整段绕开 scaler 状态机。
                _s = 1024.0 if args.amp_dtype == "fp16" else 1.0
                (_s * loss).backward()
                ps, e_w = sam_eps(list(model.parameters()), args.sam_rho,
                                  args.sam_adaptive)
                for p in ps:
                    p.grad.mul_(1.0 / _s)
                sam_shift(ps, e_w, +1.0)          # 推到最坏邻域 w + ε
                opt.zero_grad(set_to_none=True)
                loss2 = _fwd_loss()               # 在 w + ε 处重算
                (_s * loss2).backward()
                sam_shift(ps, e_w, -1.0)          # 退回 w
                for p in ps:
                    if p.grad is not None:
                        p.grad.mul_(1.0 / _s)
                opt.step()
                loss = loss2
            else:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()
            if ema is not None:
                ema.update(model)
            loss_sum += loss.item()
            if args.study_mil and (it + 1) % 300 == 0:
                el = time.time() - t0
                print(f"  [ep{ep+1}] {it+1}/{steps_per_epoch} "
                      f"{el/(it+1)*1000:.0f}ms/step 预计 {(el/(it+1))*steps_per_epoch:.0f}s",
                      flush=True)
        m = score_now()
        src = "raw"
        if ema is not None:
            ema.apply_to(model)
            m_ema = score_now()
            ema.restore(model)
            if m_ema["score"] > m["score"]:
                m, src = m_ema, "ema"
        auc_img, auc_stu = m["img"], m["study"]
        auc_view, f1_stu, score, aucs_stu = m["view"], m["f1"], m["score"], m["per"]
        pv = m.get("per_view") or {}
        row = {"epoch": ep + 1, "loss": round(loss_sum / steps_per_epoch, 4),
               "lr": sched.get_last_lr()[0], "auc_image": round(auc_img, 4),
               "auc_study": round(auc_stu, 4),
               "auc_view": round(auc_view, 4) if tgt_view else None,
               "auc_AP": pv.get("AP"), "auc_PA": pv.get("PA"),
               "auc_LAT": pv.get("LATERAL"), "auc_LL": pv.get("LL"),
               "select_score": round(score, 4), "weights": src,
               "f1_study@0.5": round(f1_stu, 4),
               "sec": round(time.time() - t0, 1)}
        meta["history"].append(row)
        pv_txt = ("  ｜" + " ".join(f"{k}={v:.4f}" for k, v in pv.items())
                  if pv else "")
        print(f"[ep{ep+1}/{args.epochs}] loss={row['loss']} "
              f"AUC图={auc_img:.4f} AUCStudy={auc_stu:.4f}"
              + (f" AUCview加权={auc_view:.4f}" if tgt_view else "")
              + f" F1={f1_stu:.4f}"
              + pv_txt
              + (f" [{src}]" if ema is not None else "")
              + f" ({row['sec']}s)")
        if score >= best:  # >=：至少落一个 last 可用的权重
            best = score
            meta["best_auc"] = auc_stu
            meta["best_score"] = best
            meta["select_by"] = args.select_by
            meta["best_epoch"] = ep + 1
            meta["best_weights"] = src
            meta["per_class_auc_study"] = aucs_stu
            torch.save(ema.state_dict() if src == "ema" else model.state_dict(),
                       out_dir / "best.pt")
        # 每轮都落 last.pt：长训练（如 320px×15 轮约 1 小时）中途崩溃不至于全丢
        torch.save(model.state_dict(), out_dir / "last.pt")
        # 快照：保留最近 K 轮权重，供「预测级集成」用（比权重平均安全，见台账 Model Soup 否证）
        if args.save_last:
            torch.save(ema.state_dict() if (ema is not None and src == "ema")
                       else model.state_dict(), out_dir / f"ep{ep+1:02d}.pt")
            stale = sorted(out_dir.glob("ep*.pt"))[:-args.save_last]
            for f in stale:
                f.unlink(missing_ok=True)
        (out_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), out_dir / "last.pt")
    # 顶层 norm 字段此前写死 imagenet 数值（11-06 加 --norm clip 后就成了错的）。
    # 推理端 predict.load_model / bn_adapt 读的都是 meta["args"]["norm"]，本字段
    # 没有代码消费者，但人按字段检索会被误导 —— 记录实际方案与实际数值。
    # 停用「按字段名检索、不看变量」的第 4 类同类错误（44.7 纪律）。
    meta["norm"] = {"kind": args.norm, "mean": list(_nm), "std": list(_ns)}
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] best Study-AUC={best:.4f} → {out_dir/'best.pt'} "
          f"+ meta.json（台账用）")


if __name__ == "__main__":
    main()
