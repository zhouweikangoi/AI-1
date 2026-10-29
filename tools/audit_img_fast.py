#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""快速图像质量扫描 —— 用 1/4 降采样解码（IMREAD_REDUCED_GRAYSCALE_4），
比全尺寸 imdecode 快 5-8 倍，足够判定全黑/过曝/极低对比度/极端长宽比。

用法：python tools/audit_img_fast.py train [valid]
输出：runs/audit/quality_fast_<split>.csv
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(0)
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "cxr_first"
OUT = ROOT / "runs" / "audit"
OUT.mkdir(parents=True, exist_ok=True)


def decode_small(path):
    """1/4 降采样灰度；np.fromfile 绕开中文路径，imdecode 带 REDUCED 标志"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None, None
        full = cv2.imdecode(data, cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if full is None:
            return None, None
        # 真实尺寸从头部再读一次（REDUCED 已缩小，用 IMREAD_UNCHANGED 太慢）
        return full, (full.shape[0] * 4, full.shape[1] * 4)
    except Exception:
        return None, None


def run(split):
    df = pd.read_csv(RAW / f"{split}.csv", encoding="utf-8-sig", dtype=str)
    df["ViewPosition"] = df.ViewPosition.fillna("NA")
    recs = []
    for i, r in enumerate(df.itertuples()):
        p = RAW / split / r.Subject_id / r.Study_id / f"{r.Dicom_id}.jpg"
        img, wh = decode_small(p)
        if img is None:
            recs.append({"Dicom_id": r.Dicom_id, "ViewPosition": r.ViewPosition,
                         "err": "decode_fail"})
            continue
        h, w = img.shape
        recs.append({
            "Dicom_id": r.Dicom_id, "ViewPosition": r.ViewPosition,
            "h": h * 4, "w": w * 4, "ar": round((w * 4) / (h * 4), 3),
            "mean": float(img.mean()), "std": float(img.std()),
            "p1": float(np.percentile(img, 1)), "p99": float(np.percentile(img, 99)),
            "dark": float((img < 10).mean()), "sat": float((img > 245).mean()),
            "err": "",
        })
        if (i + 1) % 5000 == 0:
            print(f"  {i+1}/{len(df)}", flush=True)

    q = pd.DataFrame(recs)
    q.to_csv(OUT / f"quality_fast_{split}.csv", index=False)

    n = len(q)
    print(f"\n{'='*72}\n[图像质量] {split}  共 {n} 张\n{'='*72}")
    print(f"解码失败: {int((q.err!='').sum())}")
    ok = q[q.err == ""]
    if len(ok) == 0:
        return

    def flag(mask, label):
        c = int(mask.sum())
        print(f"  {label:<30}{c:>7}  ({c/len(ok)*100:5.2f}%)")
        # 按体位看是否集中
        if c > 20 and c / len(ok) < 0.5:
            vc = ok[mask].ViewPosition.value_counts(normalize=True).head(3)
            base = ok.ViewPosition.value_counts(normalize=True)
            d = {k: f"{v*100:.0f}%(基线{base.get(k,0)*100:.0f}%)" for k, v in vc.items()}
            print(f"      体位分布: {d}")

    flag(ok["std"] < 3, "极低对比度 std<3")
    flag(ok["std"] < 8, "低对比度 std<8")
    flag(ok["dark"] > 0.95, ">95% 像素近全黑")
    flag(ok["dark"] > 0.70, ">70% 像素近全黑")
    flag(ok["sat"] > 0.30, ">30% 像素过曝")
    flag(ok["mean"] < 20, "整体过暗 mean<20")
    flag(ok["mean"] > 235, "整体过亮 mean>235")
    flag((ok["ar"] > 2.0) | (ok["ar"] < 0.5), "极端长宽比 >2 或 <0.5")
    flag(ok["h"] < 800, "短边 <800px")

    print(f"\n尺寸: h {ok.h.min()}–{ok.h.max()} 中位 {ok.h.median():.0f} ｜ "
          f"w {ok.w.min()}–{ok.w.max()} 中位 {ok.w.median():.0f}")
    print(f"长宽比 {ok.ar.min():.2f}–{ok.ar.max():.2f} 中位 {ok.ar.median():.2f}")
    print(f"亮度 mean {ok['mean'].min():.1f}–{ok['mean'].max():.1f} 中位 {ok['mean'].median():.1f}")
    print(f"对比度 std {ok['std'].min():.1f}–{ok['std'].max():.1f} 中位 {ok['std'].median():.1f}")

    # 各体位亮度/对比度
    print("\n按体位:")
    for vp, g in ok.groupby("ViewPosition"):
        if len(g) < 30:
            continue
        print(f"  {vp:<10} n={len(g):>6}  mean {g['mean'].mean():.1f}  "
              f"std {g['std'].mean():.1f}  暗部占比 {g.dark.mean():.3f}")


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["train"]):
        run(s)
