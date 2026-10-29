#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""黑边占比与曝光统计（按体位分层）

为什么查：当前预处理只有"解码 → 直接 resize 到 320"，不裁黑边、不做分位数
拉伸。而胸片四周普遍有大片纯黑背景，床旁 AP 片视野更大、黑边更多。若 AP 的
黑边显著多于 PA，则"直接 resize"会按比例压缩肺野，使 AP 的有效像素密度更低
——这正是 AP 组 AUC（0.73~0.75）远低于 PA（0.87）的物理成因之一，且是此前
所有实验（骨干/分辨率/损失/融合/条件化）都没触碰过的维度。

指标
----
border   黑边占比 = 1 - 非黑区域 bbox 面积 / 全图面积（>0.02 才算有黑边）
lung_px  裁边并 resize 到 S 之后，bbox 内内容实际占 S² 的比例（越高越好）
contrast 非黑区域的 p99-p1 分位差（穿透/曝光是否足够）

用法
----
    python tools/audit_blackborder.py                # valid
    python tools/audit_blackborder.py --split test
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from data import dominant_view  # noqa: E402

cv2.setNumThreads(0)
RAW = ROOT / "data" / "raw" / "cxr_first"
RED4 = cv2.IMREAD_REDUCED_COLOR_4
DARK = 8            # 灰度 <= DARK 视为背景（JPEG 压缩黑边一般 < 6）


def load_fast(p):
    try:
        data = np.fromfile(str(p), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, RED4)
        if img is None:
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def measure(path, out_size=320):
    img = load_fast(path)
    if img is None:
        return None
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = g.shape
    mask = g > DARK
    if not mask.any():
        return dict(border=1.0, lung_px=0.0, contrast=0.0,
                    aspect=w / h, w=w, h=h)
    ys = np.where(mask.any(1))[0]
    xs = np.where(mask.any(0))[0]
    y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
    bbox = (y1 - y0) * (x1 - x0)
    border = 1.0 - bbox / float(h * w)
    # 裁边后 resize 到 out_size：bbox 内每像素承担的输出像素数
    lung_px = max((y1 - y0), (x1 - x0)) ** 2 / float(out_size ** 2)
    vals = g[mask]
    contrast = float(np.percentile(vals, 99) - np.percentile(vals, 1))
    return dict(border=border, lung_px=lung_px, contrast=contrast,
                aspect=w / h, w=w, h=h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(RAW / f"{args.split}.csv", encoding="utf-8-sig", dtype=str)
    df["ViewPosition"] = df.ViewPosition.fillna("NA")
    if args.limit:
        df = df.head(args.limit)

    rows = []
    for i, r in enumerate(df.itertuples(), 1):
        p = RAW / args.split / r.Subject_id / r.Study_id / f"{r.Dicom_id}.jpg"
        m = measure(p)
        if m is None:
            continue
        vp = str(r.ViewPosition).strip().upper()
        m["vp"] = vp if vp in ("AP", "PA", "LATERAL", "LL") else "NA"
        m["Study_id"] = r.Study_id
        rows.append(m)
        if i % 300 == 0:
            print(f"  {i}/{len(df)}", flush=True)

    T = pd.DataFrame(rows)
    out = ROOT / "runs" / "audit" / f"border_{args.split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    T.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n[写出] {out}  （{len(T)} 张）")

    print(f"\n=== {args.split} 图级 · 按体位 ===")
    g = T.groupby("vp").agg(
        n=("border", "size"),
        border_mean=("border", "mean"),
        border_med=("border", "median"),
        border_p90=("border", lambda x: np.percentile(x, 90)),
        lung_px_mean=("lung_px", "mean"),
        contrast_mean=("contrast", "mean"),
        aspect_med=("aspect", "median"),
    )
    print(g.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\n=== 黑边占比分布（图级）===")
    for q in (0.5, 0.9, 0.99):
        print(f"  p{q*100:.0f} = {np.percentile(T.border, q*100):.3f}")
    print(f"  有黑边(>2%)的图: {(T.border > 0.02).mean():.1%}"
          f" ｜ 黑边>10%: {(T.border > 0.10).mean():.1%}"
          f" ｜ 黑边>20%: {(T.border > 0.20).mean():.1%}")

    print("\n=== 裁边后有效像素密度提升 ===")
    for vp, sub in T.groupby("vp"):
        # 直接 resize 时 bbox 内容占 320² 的 (1-border)；裁边后占满
        gain = 1.0 / max(1e-6, 1.0 - sub.border.mean())
        print(f"  {vp:<8} 平均提升 {gain:.2f}x  （黑边 {sub.border.mean():.1%}）")


if __name__ == "__main__":
    main()
