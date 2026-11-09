#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多裁剪 / 多尺度 / 光度 TTA 离线评测（规则第 6 条明确允许）。

为什么不改 predict.py
----------------------
材料包已冻结且跨机逐位复现过。先用**离线实验**回答「TTA 值不值」，
只有结论为正才去改唯一通路 + 申报表 + 重跑逐位重建。本脚本不产生提交文件。

历史边界（务必别再记错）
------------------------
`06` §45.2 只测过 **hflip**（单模 +0.0004，融合后 0.8014→0.8014 零收益）。
`119` 已订正「TTA 一次都没做过」这个说法。但 **multi-crop / 多尺度 / 光度 TTA
确实从未测过**，这是本次要补的空白。

设计
----
同一批图、同一组 #17 三成员权重、只解码一次，生成 K 个视角；
每个视角对每个成员前向一次，得到「视角级三成员融合概率」。
之后离线暴力组合（单视角 / base+单视角 / 全视角平均），用官方 valid
唯一口径（Study mean 聚合 + macro_auc）打分，与基线 0.813429 对比。

⚠️ 延迟：K 个视角 = K 倍前向次数。三成员基线 60.6ms 里解码约 20ms、
前向约 40ms，故 K=2 预计 ~80ms（<100ms），K>=3 大概率超线。
组合评估时同时打印前向次数，作为可行性硬约束。

用法
----
    python tools/tta_multicrop.py --limit 200      # 快速筛
    python tools/tta_multicrop.py                  # 全量 1422 图
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from data import XrayDataset                       # noqa: E402
from metrics import aggregate_study, macro_auc    # noqa: E402
from predict import get_val_fast, load_models     # noqa: E402
from xray_io import read_image_sized              # noqa: E402

CACHE = ROOT / "runs" / ".cache_tta_multicrop"
MEMBERS = [
    "runs/v7_cnxT_320_light/best.pt",
    "runs/v72_cnxT_320_ema_auc_s33/best.pt",
    "runs/v31_384ema_auc/best.pt",
]
SIZES = [320, 320, 512]


def make_views(img):
    """从同一张解码图生成若干确定性视角。全部为单图操作，符合第 6 条。"""
    h, w = img.shape[:2]
    out = {"base": img}

    # 中心裁剪后仍由 ValFast 缩到模型输入边长 → 等价于「放大 r 倍看细节」
    for r in (0.95, 0.90, 0.85):
        ch, cw = int(h * r), int(w * r)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        out[f"crop{int(r*100)}"] = img[y0:y0 + ch, x0:x0 + cw].copy()

    # 轻度平移裁剪（胸片上下/左右信息不对称，比 hflip 更可能有新信息）
    ch, cw = int(h * 0.90), int(w * 0.90)
    out["shift_up"] = img[0:ch, (w - cw) // 2:(w - cw) // 2 + cw].copy()
    out["shift_dn"] = img[h - ch:h, (w - cw) // 2:(w - cw) // 2 + cw].copy()

    # 光度：CLAHE（16-bit DICOM 转 8-bit JPEG 后对比度被压，属预处理轴）
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    L2 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(L)
    out["clahe"] = cv2.cvtColor(cv2.merge([L2, a, b]), cv2.COLOR_LAB2BGR)

    # hflip 作为已知无效的阴性对照，验证本脚本口径与 §45.2 一致
    out["hflip"] = img[:, ::-1].copy()
    return out


@torch.inference_mode()
def collect(models, sizes, device, amp, limit):
    ds = XrayDataset(str(ROOT / "data/raw/cxr_first"), split="valid",
                     size=max(sizes), train=False)
    items = [(ds.img_root / rel, sid, lab) for rel, sid, lab in ds.rows]
    if limit:
        items = items[:limit]
    n = len(items)
    smax = max(sizes)
    print(f"[valid] {n} 张图 / {len({s for _, s, _ in items})} Study | 解码尺寸 {smax}")

    names = None
    acc = None
    y_list, sid_list = [], []
    t0 = time.time()
    use_amp = amp and device.type == "cuda"
    for i, (path, sid, lab) in enumerate(items):
        img = read_image_sized(Path(path), target=smax)
        if img is None:
            raise RuntimeError(f"读不到 {path}")
        vs = make_views(img)
        if names is None:
            names = list(vs)
            acc = {k: np.zeros((n, 10), np.float32) for k in names}
        sid_list.append(str(sid))
        y_list.append(np.asarray(lab, np.float32))
        for vn, vim in vs.items():
            p_sum = None
            with torch.amp.autocast("cuda", enabled=use_amp):
                for m, s in zip(models, sizes):
                    im2 = vim if s == smax else cv2.resize(
                        vim, (s, s), interpolation=cv2.INTER_AREA)
                    x = get_val_fast(s)(im2).unsqueeze(0).to(device, non_blocking=True)
                    p = torch.sigmoid(m(x).float())
                    p_sum = p if p_sum is None else p_sum + p
            acc[vn][i] = (p_sum / len(models))[0].cpu().numpy()
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{n}  {time.time()-t0:.0f}s", flush=True)
    Y = np.stack(y_list)
    SID = np.asarray(sid_list)
    return names, acc, Y, SID


def score(P, Y, SID):
    ys, ps = aggregate_study(Y, P, list(SID))
    return float(macro_auc(ys, ps)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    ap.add_argument("--out", default="tta_multicrop_valid")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{a.out}.npz"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, meta_sizes, metas, device = load_models(",".join(MEMBERS), device, amp=a.amp)
    print(f"[成员] meta 尺寸 {meta_sizes} → 指定 {SIZES}（#17 配置）")

    names, acc, Y, SID = collect(models, SIZES, device, a.amp, a.limit)
    np.savez_compressed(out, **{k: v for k, v in acc.items()}, y=Y, sid=SID)
    print(f"[缓存] {out}")

    base = score(acc["base"], Y, SID)
    print()
    print(f"基线 base（#17 口径复现）= {base:.6f}")
    print()
    print(f"{'视角':<14} {'单独':>10} {'base+视角/2':>14} {'Δ':>10}")
    print("-" * 54)
    rows = []
    for k in names:
        if k == "base":
            continue
        s_solo = score(acc[k], Y, SID)
        s_mix = score((acc["base"] + acc[k]) / 2.0, Y, SID)
        rows.append((k, s_solo, s_mix))
        print(f"{k:<14} {s_solo:10.6f} {s_mix:14.6f} {s_mix-base:+10.6f}")

    print()
    print("=== 多视角平均（按前向次数 K 标注可行性）===")
    combos = {
        "K=2 base+crop90": ["base", "crop90"],
        "K=2 base+clahe": ["base", "clahe"],
        "K=2 base+shift_dn": ["base", "shift_dn"],
        "K=3 base+crop90+shift_dn": ["base", "crop90", "shift_dn"],
        "K=3 base+crop90+clahe": ["base", "crop90", "clahe"],
        "K=4 四裁剪": ["base", "crop95", "crop90", "crop85"],
        "K=5 全裁剪+clahe": ["base", "crop95", "crop90", "crop85", "clahe"],
        "K=2 base+hflip（阴性对照）": ["base", "hflip"],
    }
    for lab, ks in combos.items():
        P = np.mean([acc[k] for k in ks], axis=0)
        s = score(P, Y, SID)
        print(f"  {lab:<30} {s:.6f}  ({s-base:+.6f})")

    print()
    print(f"全视角等权（K={len(names)}）= {score(np.mean([acc[k] for k in names],0), Y, SID):.6f}")
    print("⚠️ 前向次数 = K × 3 成员；K>=3 大概率超 100ms 红线，需 cost.py 实测")


if __name__ == "__main__":
    main()
