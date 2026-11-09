#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""唯一推理实现 —— predict.py 与 cost.py 共用（官方规则第7条/附录A硬性要求）

规则原文："cost.py 必须导入并调用与 predict.py 相同的推理函数/模型加载逻辑，
预测结果需与最终提交的 submission.csv 结果一致。"

因此本文件是推理的唯一实现：
    load_model()        模型加载（读 ckpt 旁的 meta.json 重建结构）
    predict_file()      单张图端到端：读文件→预处理→前向→概率[10]
    run_inference()     目录级推理 + Study 聚合 → submission.csv（predict 入口）
cost.py 只 import 这三个函数，不复制任何逻辑。

用法（predict 入口）：
    python code/predict.py --ckpt runs/v0_b0_224_pre/best.pt \
        --data-root data/raw/test --out submission.csv
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from data import (CLASS_IDS, NUM_CLASSES, VAL_TF, VIEW_POSITIONS, ValFast,
                  XrayDataset, view_index)
from metrics import aggregate_study, macro_auc
from model import build_model, replace_head

_TF_CACHE = {}


def get_val_tf(size: int):
    """缓存 VAL 变换（cost.py 的计时循环里反复用，避免每次重建 Compose）"""
    if size not in _TF_CACHE:
        _TF_CACHE[size] = VAL_TF(size)
    return _TF_CACHE[size]


def load_model(ckpt: Path, device=None, amp: bool = True):
    """从 ckpt + 同目录 meta.json 重建模型。训练/推理结构一致性由 model.py 保证"""
    ckpt = Path(ckpt)
    meta = json.loads(ckpt.with_name("meta.json").read_text("utf-8"))
    ma = meta["args"]
    # 归一化必须与训练时逐位一致（mean/std 决定第一层输入分布）。
    # 旧 ckpt 的 meta 里没有 norm 字段 → 取默认 imagenet，与历史产物完全等价。
    from data import set_norm
    _nm, _ns = set_norm(ma.get("norm", "imagenet"))
    # 两个 transform 缓存都是按 size 做 key 的，不清会把上一套归一化的
    # Compose 复用过来 —— 融合多个 ckpt 时如果方案不同（imagenet + bit 混搭），
    # 这会让后加载的模型吃到错误预处理，而且不报错。
    _VF_CACHE.clear()
    _TF_CACHE.clear()
    print(f"[归一化] {ma.get('norm', 'imagenet')} | mean={_nm} std={_ns}")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = replace_head(build_model(ma["model"], False), ma["model"])
    if ma.get("view_cond") or ma.get("aux_view") or ma.get("adv_view"):
        # 体位条件化 / 体位辅助头 / 体位对抗：三者共用 ViewCondNet 结构
        #（view_emb / view_film / aux_head），参数名不变，ckpt 可逐位直接 load。
        # 注意：aux_view 或 adv_view 单独开启时也必须走这里，否则 state_dict
        # 会多出 aux_head.* 而 strict 加载失败——这是 2026-11-08 修的一个旧洞。
        from model import add_view_cond
        model = add_view_cond(model, n_view=len(VIEW_POSITIONS),
                              emb=int(ma.get("view_emb", 64)),
                              aux_view=bool(ma.get("aux_view", False)
                                            or float(ma.get("adv_view", 0) or 0) > 0),
                              adv=float(ma.get("adv_view", 0) or 0))
    elif ma.get("rel_layer"):
        # 类别关系层：结构与训练侧同源（model.add_rel_layer），只多一个 rel_w。
        # init_scale 对推理无意义（W 由 ckpt 覆盖），传 0 以免消耗随机数。
        from model import add_rel_layer
        model = add_rel_layer(model, init_scale=0.0)
    elif float(ma.get("rec_weight", 0) or 0) > 0:
        # 重建辅助解码器：结构与训练侧同源（model.add_rec_decoder），多出 decoder.*。
        # 推理时 forward 不传 return_aux，解码器不参与计算，但参数必须在，
        # 否则 strict 加载失败。
        from model import add_rec_decoder
        model = add_rec_decoder(model, channels=int(ma.get("rec_channels", 128)))
    model = model.to(device)
    model.load_state_dict(
        torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()  # 规则第6条：含 BN 模型必须 eval 模式、用训练集统计量
    return model, device, ma, meta


_VF_CACHE = {}


def get_val_fast(size: int):
    """缓存 ValFast 实例（cost.py 的计时循环里每张调一次）"""
    if size not in _VF_CACHE:
        _VF_CACHE[size] = ValFast(size)
    return _VF_CACHE[size]


def load_models(spec, device=None, amp: bool = True):
    """加载**一组**模型用于融合推理（单模型时行为与 load_model 等价）。

    spec 支持三种写法，便于 cost.py 在官方不带自定义参数的情况下也能自洽：
      - 单个 ckpt 路径        "runs/best/b0/best.pt"
      - 逗号分隔              "a/best.pt,b/best.pt"
      - 目录（推荐打包用）     "runs/best"  → 取 runs/best/*/best.pt

    为什么需要融合：规则第 6 条明确允许 TTA / 多模型融合。实测 valid 上
    B0(0.7921) 与 ConvNeXt-Tiny(0.7940) 五五平均 → 0.8014（+0.0074），
    且因为共用一次解码，端到端只从 37ms 涨到约 43ms。

    返回 (models, sizes, metas, device)。sizes 是每个模型各自的输入边长；
    全同时行为与单模型一致，不同时按最大尺寸解码一次再逐模型缩放。
    """
    p = Path(spec)
    if "," in str(spec):
        # 逗号分隔必须**先**拆分：整串做 exists() 必然为 False，
        # 否则会落进下面的目录回退，静默换成 runs/best 里的模型（2026-10-28 踩过）
        ckpts = [Path(x.strip()) for x in str(spec).split(",") if x.strip()]
        missing = [str(c) for c in ckpts if not c.is_file()]
        if missing:
            raise FileNotFoundError(f"这些权重不存在：{missing}")
    else:
        ckpts = None
    if ckpts is None and not p.exists():
        # 具体到某个 .pt 文件时**必须硬失败**，不许回退：
        # 回退会静默换成 runs/best 里的模型，本地缓存就此被污染。
        # 2026-11-01 踩过：v31_384ema_s22/best.pt 因训练被中断而缺失，
        # 缓存里被塞进 runs/best 的 b0+cnx 融合，还被算成"s22 单模 0.8082"混进融合排名。
        if str(spec).endswith(".pt"):
            raise FileNotFoundError(
                f"权重文件不存在：{spec}（拒绝回退到 model/ 或 runs/best —— 那会产生错误缓存）")
        # 官方复测时可能按打包结构运行（cost.py 与 model/ 同级），
        # 也可能是开发结构（runs/best/）。给一个明确的候选链，避免"文件找不到"
        # 导致复测直接失败；命中哪个都会打印出来，不会静默。
        for alt in ("model", "runs/best", "submission_pkg/model"):
            if Path(alt).is_dir() and list(Path(alt).glob("*/best.pt")):
                print(f"[融合] 指定路径 {spec} 不存在，改用 {alt}")
                p = Path(alt)
                break
        else:
            raise FileNotFoundError(
                f"找不到权重路径 {spec}，也没有 model/ 或 runs/best/ 可用")
    if ckpts is None:
        if p.is_dir():
            ckpts = sorted(p.glob("*/best.pt"))
            if not ckpts:
                raise FileNotFoundError(f"{p} 下没有 */best.pt（融合包需按模型分子目录）")
        else:
            ckpts = [p]

    models, sizes, metas = [], [], []
    for c in ckpts:
        m, device, ma, meta = load_model(c, device, amp=amp)
        models.append(m)
        sizes.append(ma["img_size"])
        metas.append(meta)
    # 归一化是模块级全局（见 data.set_norm），融合时被最后一个 ckpt 覆盖，
    # 而 predict_file 对所有模型共用同一套 transform。若成员方案不同，
    # 前面的模型会静默吃到错误预处理 —— 分数掉但不报错。这里直接拒绝。
    # 注意 metas 存的是完整 meta（含 history/args），不是 args —— 要再取一层。
    norms = {me["args"].get("norm", "imagenet") for me in metas}
    if len(norms) != 1:
        raise SystemExit(
            f"融合成员的归一化方案不一致 {sorted(norms)} —— 同一份推理通路无法同时"
            f"满足，请拆成两次推理再合并，或统一成同一方案重训")
    if len(set(sizes)) != 1:
        print(f"[融合] 警告：模型输入尺寸不一致 {sizes} —— 按最大尺寸解码一次，"
              f"其余模型在图内缩放到各自尺寸（不会重复解码）")
    print(f"[融合] 加载 {len(models)} 个模型，输入 {sizes}px："
          f"{[c.parent.name for c in ckpts]}")
    return models, sizes, metas, device


@torch.inference_mode()
def predict_file(model, device, path, size: int, amp: bool = True):
    """端到端单图：读文件 → 预处理 → 前向 → sigmoid 概率[10]。
    计时口径（规则第7条）覆盖从"读取图片文件"到"得到预测结果"全程。

    ⚠️ 这里是 100ms 红线的关键路径（实测优化，见 11-数据管线性能诊断.md）：
      旧实现：cv2 全解码 32ms + BGR→RGB 整图拷贝 + PIL Resize(3000→224) + ToTensor
              → 端到端 198ms，直接超时
      新实现：JPEG 降采样解码（DCT 域出 1/4 尺寸）+ cv2.resize 到 224 + tensor 归一化
              → 端到端约 20ms
    """
    from xray_io import read_image_sized

    if getattr(model, "view_film", None) is not None:
        raise ValueError("体位条件化模型必须用 predict_file_ens(..., vps=[idx]) 推理；"
                         "这里没有体位入口，静默按无条件前向会得到与训练不一致的结果")

    # target 传最终输入边长（不是 2 倍）：read_image_sized 内部按 1/8 → 1/4 →
    # 全解码逐级回退，传 2 倍会触发大范围重复解码（320 时实测 99.7% 的图解两遍）
    img = read_image_sized(Path(path), target=size)
    if img is None:
        raise RuntimeError(f"读不到 {path}（中文路径必须走 xray_io）")
    x = get_val_fast(size)(img).unsqueeze(0).to(device, non_blocking=True)
    use_amp = amp and device.type == "cuda"
    with torch.amp.autocast("cuda", enabled=use_amp):
        p = model(x)
    return torch.sigmoid(p.float())[0].cpu().numpy()


@torch.inference_mode()
def predict_file_ens(models, device, path, size: int, amp: bool = True, vps=None):
    """融合版单图推理：**解码一次**，多个模型各前向一次，概率取平均。

    这是 predict.py 与 cost.py 共用的唯一推理函数（规则第 7 条）。
    单模型时与 predict_file 逐位等价（sigmoid/1），因此不改变既有结论，
    只是把"一个模型"泛化成"一组模型"。

    vps : 与 models 等长的体位索引序列（int），或 None。
          体位条件化模型必须有值；普通模型忽略它。混搭时逐个判断，
          不会因为融合里有一个条件化模型就把全部模型都强加体位参数。

    复杂度：解码只做一次是关键。若每个模型各自调 predict_file，解码会重复 N 次，
    B0+ConvNeXt 双模型会从 43ms 涨到 80ms 以上，直接顶到 100ms 红线。
    """
    from xray_io import read_image_sized
    import cv2

    # size 可以是 int（全部同尺寸）或与 models 等长的序列（混合分辨率融合）。
    # 混合时只解码一次（按最大尺寸），小尺寸模型从同一数组 INTER_AREA 缩下去，
    # 避免解码两次——解码才是 100ms 红线里的主要成本（约 25ms/次）。
    sizes = list(size) if isinstance(size, (list, tuple)) else [size] * len(models)
    if len(sizes) != len(models):
        raise ValueError(f"size 个数 {len(sizes)} 与模型数 {len(models)} 不匹配")
    if vps is None:
        vps = [None] * len(models)
    elif len(vps) != len(models):
        raise ValueError(f"vps 个数 {len(vps)} 与模型数 {len(models)} 不匹配")
    smax = max(sizes)
    img = read_image_sized(Path(path), target=smax)
    if img is None:
        raise RuntimeError(f"读不到 {path}（中文路径必须走 xray_io）")
    use_amp = amp and device.type == "cuda"
    acc = None
    with torch.amp.autocast("cuda", enabled=use_amp):
        for m, s, v in zip(models, sizes, vps):
            im2 = img if s == smax else cv2.resize(
                img, (s, s), interpolation=cv2.INTER_AREA)
            x = get_val_fast(s)(im2).unsqueeze(0).to(device, non_blocking=True)
            if getattr(m, "view_film", None) is not None:
                if v is None:
                    raise ValueError(
                        f"{type(m).__name__} 需要体位，但调用方没给 vp——"
                        "条件化模型的提交通路与 cost.py 复测通路必须用同一个 vp 来源，"
                        "否则按补充说明第九条会被判为结果不一致")
                p = torch.sigmoid(m(x, torch.tensor([int(v)], device=device)).float())
            else:
                p = torch.sigmoid(m(x).float())
            acc = p if acc is None else acc + p
    return (acc / len(models))[0].cpu().numpy()


@torch.inference_mode()
def run_inference(ckpt, data_root, out="submission.csv", split="test",
                  amp=True, limit=None, sizes_override=None):
    """目录级推理 → submission.csv（**唯一通路版**）

    为什么不再走 DataLoader / PackDataset / 预缩放缓存
    ---------------------------------------------------
    《参赛规则补充说明》(2026-10-27) 第九条（三）硬性要求：

        「需对 100 张样本逐张比对 cost.py 输出与最终提交的 submission.csv：
          样本级结果（Pred_Label/Gate 二值判定及概率排序）必须完全一致，
          不一致张数须为 0，出现 1 张及以上不一致即判定为结果不一致，
          相关成绩不予认定。」

    能保证这件事的只有一种写法：submission 与 cost.py 调用**同一个函数**、
    读**同一批原始 jpg**、用**同一种精度**、**batch=1** 前向。

    反例（我们踩过）：PackDataset 用 320×320 预缩放缓存 + FastAug，
    cost.py 用 read_image_sized 在 DCT 域降采样到 448 再 resize——两条通路
    的像素本来就不同，实测同权重 Study-AUC 差 0.008（0.7948 vs 0.7871），
    排序必然变化 → 按新规直接判"不一致"，成绩不予认定。

    代价：test 2218 张 × 约 20ms ≈ 45 秒。用 45 秒消除"成绩作废"风险，值得。
    训练期选 best 仍可用 PackDataset（那只是选优，不进提交，不受此约束）。

    参数
    ----
    limit : 只跑前 N 张（冒烟测试用），None = 全量
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, sizes, metas, device = load_models(ckpt, device, amp=amp)
    if sizes_override:
        # 只改**推理**尺寸，不改权重（FixRes 式外推）。2026-11-02 实测：
        # v31（训练 384）在 320/384/448/512 上的 valid macro 是
        # 0.7990 / 0.8043 / **0.8050** / 0.7999 —— 448 是峰不是趋势。
        # 默认 None 时行为与改动前逐位一致（这条不能破）。
        want = [int(x) for x in str(sizes_override).replace(",", " ").split()]
        if len(want) == 1:
            want = want * len(models)
        if len(want) != len(models):
            raise SystemExit(f"--sizes 给了 {len(want)} 个，但模型有 {len(models)} 个")
        print(f"[覆盖] 推理尺寸 {sizes} → {want}（权重不变，属 FixRes 外推）")
        sizes = want
    size = max(sizes)
    use_amp = amp and device.type == "cuda"

    # 只借用 dataset 的索引能力（路径 / study_id / 标签），**像素一律读原图**，
    # 因此这里不传 cache，也不接受 pack。
    ds = XrayDataset(data_root, split=split, size=size, train=False)
    items = [(ds.img_root / rel, sid, y) for rel, sid, y in ds.rows]
    if limit:
        items = items[:limit]
    n = len(items)
    # 体位条件化模型需要逐图体位（来自 {split}.csv，图级而非 Study 级——
    # 同一 Study 里 PA+LATERAL 很常见，用 Study 首图体位会错配三分之一）
    need_vp = any(getattr(m, "view_film", None) is not None for m in models)
    if need_vp:
        cnt = {VIEW_POSITIONS[k]: int(np.sum(np.array(ds.vps[:n]) == k))
               for k in range(len(VIEW_POSITIONS))}
        print(f"[推理] 体位条件化生效，本批体位分布：{cnt}")
    print(f"[推理] {split}: {n} 张图 / {len({s for _, s, _ in items})} 个 Study "
          f"｜ 唯一通路（predict_file，batch=1，原图） ｜ precision="
          f"{'fp16' if use_amp else 'fp32'}")

    probs = np.zeros((n, NUM_CLASSES), np.float32)
    ys = np.zeros((n, NUM_CLASSES), np.float32)
    sids = []
    t0 = time.perf_counter()
    for i, (path, sid, y) in enumerate(items):
        vps = [ds.vps[i]] * len(models) if need_vp else None
        probs[i] = predict_file_ens(models, device, path, sizes, amp=use_amp, vps=vps)
        ys[i] = y
        sids.append(sid)
        if (i + 1) % 200 == 0 or i + 1 == n:
            el = time.perf_counter() - t0
            print(f"  {i+1}/{n}  {el:.1f}s  ({(i+1)/el:.0f} 张/s)")

    y_stu, p_stu = aggregate_study(ys, probs, sids)
    study_ids = list(dict.fromkeys(sids))

    if ys.max() > 0:                          # 带标注的 split 顺带报一次 AUC
        auc_stu, _ = macro_auc(y_stu, p_stu)
        print(f"[sanity] 该 split 带标注，Study 级 Macro-AUC = {auc_stu:.4f}")

    out = Path(out)
    # 官方赛项页「提交文件格式」示例表头：Subject_id | Study_id | Predict_class | Probability | Gate
    # Gate 列**永远留空**：主指标 Macro-AUC 是纯排序指标，阈值不参与打分；
    # 填了自定义 Gate 只会让一致性核验多一个"二值判定"失配维度。
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Subject_id", "Study_id", "Predict_class", "Probability", "Gate"])
        for sid, prob in zip(study_ids, p_stu):
            subj = ds.subj_of.get(sid, "")
            for k, cid in enumerate(CLASS_IDS):   # 官方类别 id 是 1..10，不是 0..9
                w.writerow([subj, sid, cid, f"{prob[k]:.6f}", ""])
    _validate(out, study_ids)
    return out


def _validate(path: Path, study_ids):
    """提交前自检（03-提交清单 的机器版）：表头、行数、类别id、概率区间、Study 全覆盖"""
    with path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    body = rows[1:]
    assert rows[0] == ["Subject_id", "Study_id", "Predict_class", "Probability", "Gate"], rows[0]
    assert len(body) == len(study_ids) * NUM_CLASSES, \
        f"行数 {len(body)} != Study数{len(study_ids)}×10"
    ids_per_study = {}
    for r in body:
        assert r[0], "Subject_id 出现空值"
        ids_per_study.setdefault(r[1], set()).add(int(r[2]))
    bad = [k for k, ids in ids_per_study.items() if ids != set(CLASS_IDS)]
    assert not bad, f"{len(bad)} 个 Study 类别 id 不是 {CLASS_IDS}，例：{bad[:3]}"
    probs = [float(r[3]) for r in body]
    assert all(0.0 <= p <= 1.0 for p in probs), "Probability 越界"
    got = {r[1] for r in body}
    assert got == set(study_ids), "Study_id 不一致"
    print(f"[格式自检] 通过：{len(got)} 个 Study × 10 行，类别 id={CLASS_IDS[0]}..{CLASS_IDS[-1]}，"
          f"概率全部在 [0,1] → {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True,
                    help="数据集根（含 test.csv 与 test/ 目录）")
    ap.add_argument("--split", default="test", help="train/valid/test")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--limit", type=int, default=None,
                    help="只跑前 N 张（冒烟测试），默认全量")
    ap.add_argument("--sizes", default=None,
                    help="覆盖推理尺寸，如 '320,448'（按模型顺序）。只改输入尺寸不改权重。"
                         "⚠️ 必须与 cost.py 的 --sizes 完全一致，否则一致性核验会失败")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                    help="fp16 推理（A6 申报精度；--no-amp 用 fp32）。"
                         "⚠️ 必须与 cost.py 的 --precision 一致，否则概率漂移会"
                         "触发一致性核验失败")
    args = ap.parse_args()
    run_inference(args.ckpt, args.data_root, args.out, split=args.split,
                  amp=args.amp, limit=args.limit, sizes_override=args.sizes)


if __name__ == "__main__":
    main()
