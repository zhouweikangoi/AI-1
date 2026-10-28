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
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import NUM_CLASSES, build_loaders
from metrics import aggregate_study, macro_auc, macro_f1
from model import HEADS, build_model, replace_head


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


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    ys, ps, sids = [], [], []
    for x, y, sid in loader:
        with torch.amp.autocast("cuda"):
            p = model(x.to(device, non_blocking=True))
        ps.append(torch.sigmoid(p.float()).cpu())
        ys.append(y)
        sids += list(sid)
    return (torch.cat(ys).numpy(), torch.cat(ps).numpy(), sids)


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
    """Study_id → 主导体位（一个 Study 多图时取首张图的值，与 diag_view 一致）"""
    df = pd.read_csv(f"{data_root}/{split}.csv", encoding="utf-8-sig", dtype=str)
    return df.groupby("Study_id").ViewPosition.agg(
        lambda x: x.fillna("NA").iloc[0]).to_dict()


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
    ap.add_argument("--dropout", type=float, default=0.2,
                    help="分类头 dropout。v1 在 320px/15 轮时第 5 轮就见顶、之后"
                         "loss 降而 AUC 掉（过拟合），v2 调到 0.35")
    ap.add_argument("--strong-aug", action="store_true",
                    help="强增强：裁 75~100%%、旋转 ±8°、随机擦除 15%%、"
                         "对比度/亮度 ±20%%（v1 过拟合后启用）")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--view-weight", default=None,
                    help="按体位过采样，如 \"AP=1.5\"（可逗号多组）。实测 valid 上 "
                         "AP 体位 AUC 0.7411 vs PA 0.8653，而 test 主导体位里 AP 占 "
                         "63.8%%（train 仅 40%%）—— 短板正落在被放大的一侧")
    ap.add_argument("--select-by", choices=["auc", "view"], default="auc",                    help="选 best.pt 的标准：auc=valid 原始 Study-AUC（默认）；"
                         "view=按 test 体位分布分层的加权 AUC（更贴近线上构成）")
    ap.add_argument("--cache", default=None,
                    help="预缩放缓存根（tools/make_cache.py 生成）")
    ap.add_argument("--pack", default=None,
                    help="打包目录（tools/pack_npy.py 生成）——比 --cache 快一个数量级，优先用")
    ap.add_argument("--tag", default=None, help="输出目录名；缺省按配置自动生成")
    ap.add_argument("--out-root", default="runs")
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
    args = ap.parse_args()

    seed_all()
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

    tr_ds, va_ds, tr_loader, va_loader = build_loaders(
        args.data_root, size=args.img_size, batch_size=args.batch_size,
        workers=args.workers, cache=args.cache, pack=args.pack,
        strong=args.strong_aug,
        view_weight=parse_view_weight(args.view_weight))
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

    vp_valid, tgt_view = None, None
    if args.select_by == "view":
        vp_valid = load_view_of_study(args.data_root, "valid")
        tgt_view = view_dist(args.data_root, "test")
        print("[选优] 按 test 体位构成加权："
              + "  ".join(f"{k}:{v*100:.1f}%" for k, v in tgt_view.items()))

    use_tv_pretrained = args.pretrained and not args.init
    model = replace_head(build_model(args.model, use_tv_pretrained), args.model,
                         dropout=args.dropout).to(device)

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
        pw_t = torch.tensor(pw, dtype=torch.float32, device=device)
    else:
        pw_t = None
    crit = build_criterion(args.loss, pw_t, args.focal_gamma, args.auc_lambda)
    print(f"[损失] 目标 = {args.loss}" +
          (f" γ={args.focal_gamma}" if args.loss == "focal" else "") +
          (f" λ={args.auc_lambda}" if args.loss == "auc" else ""))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    steps_per_epoch = max(len(tr_loader), 1)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup_steps, 1.0)
        if s < warmup_steps else
        0.5 * (1 + np.cos(np.pi * (s - warmup_steps) / max(total_steps - warmup_steps, 1))))
    scaler = torch.amp.GradScaler("cuda")
    ema = EMA(model, args.ema_decay) if args.ema else None

    meta = {"args": vars(args), "n_params": n_params, "size_mb_fp32": size_mb,
            "best_auc": 0.0, "history": []}
    best = 0.0
    def score_now():
        """跑一遍 valid，返回与选优/台账相关的全套指标。"""
        y_img, p_img, sid_img = evaluate(model, va_loader, device)
        y_stu, p_stu = aggregate_study(y_img, p_img, sid_img)
        sid_stu = list(dict.fromkeys(sid_img))
        auc_img, _ = macro_auc(y_img, p_img)
        auc_stu, aucs_stu = macro_auc(y_stu, p_stu)
        f1_stu = macro_f1(y_stu, p_stu)
        auc_view = (stratified_macro_auc(y_stu, p_stu, sid_stu, vp_valid, tgt_view)
                    if vp_valid else float("nan"))
        sc = auc_view if (args.select_by == "view" and vp_valid) else auc_stu
        return dict(img=auc_img, study=auc_stu, view=auc_view, f1=f1_stu,
                    score=sc, per=aucs_stu)

    for ep in range(args.epochs):
        model.train()
        t0, loss_sum = time.time(), 0.0
        for it, (x, y, sids) in enumerate(tr_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(x)
                loss = (study_mil_loss(logits, y, sids, pw_t) if args.study_mil
                        else crit(logits, y))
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
        row = {"epoch": ep + 1, "loss": round(loss_sum / steps_per_epoch, 4),
               "lr": sched.get_last_lr()[0], "auc_image": round(auc_img, 4),
               "auc_study": round(auc_stu, 4),
               "auc_view": round(auc_view, 4) if vp_valid else None,
               "select_score": round(score, 4), "weights": src,
               "f1_study@0.5": round(f1_stu, 4),
               "sec": round(time.time() - t0, 1)}
        meta["history"].append(row)
        print(f"[ep{ep+1}/{args.epochs}] loss={row['loss']} "
              f"AUC图={auc_img:.4f} AUCStudy={auc_stu:.4f}"
              + (f" AUCview加权={auc_view:.4f}" if vp_valid else "")
              + f" F1={f1_stu:.4f}"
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
    meta["norm"] = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] best Study-AUC={best:.4f} → {out_dir/'best.pt'} "
          f"+ meta.json（台账用）")


if __name__ == "__main__":
    main()
