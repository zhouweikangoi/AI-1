#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""增强到底能不能有效？—— 先测模型对哪类扰动最脆弱

逻辑：
  增强的有效性 = 「模型对训练时见过的扰动的稳健性」能否补上「模型对没见过
  的扰动（= test 的跨批次差异）的脆弱性」。
  所以第一步不是加增强，而是**测量脆弱性的形状**：
  哪种扰动会让 macro-AUC 掉多少、掉在哪些类上。

假设待检验：
  H1 几何裁剪伤害「尺寸比例类」（Cardiomegaly / EnlargedCM），
     因为我们的 RandomResizedCrop 会裁掉胸廓边界、破坏心影/胸廓比
  H2 强度扰动（gamma / CLAHE / 对比度）伤害更均匀 —— 那才是 gap 的来源
  H3 若某类在裁剪下崩、在强度扰动下稳，则「去掉裁剪 + 加强度增强」是净收益方向

做法：v7 权重固定，只改输入预处理，在官方 valid 上重算逐类 Study-AUC。
零训练，GPU 推理约 2 分钟（会与正在跑的 v33 共享显存，batch 调小）。

用法：
    python tools/aug_probe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from model import build_model, replace_head          # noqa: E402
from xray_io import read_image                        # noqa: E402

CKPT = ROOT / "runs" / "v7_cnxT_320_light" / "best.pt"
SIZE = 320
MID = 640          # 原图先压到这里，再从它派变体（对 320 输入有 2× 余量）
BATCH = 24
OUT = ROOT / "runs" / "aug_probe.json"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ⚠️ 2026-11-02 修正：原来手写的这套只有 5/10 个位置对（idx 0/5/6/7/8 全错）。
# 后果：`47` §1/§3 里 "Emphysema −0.043 / 最坏 −0.081" 那两列实际是 idx5 = **Cardiomegaly**，
# 而当年被当作"Cardiomegaly 最稳"的那一列是 idx7 = LungOpacity —— 结论正好反了。
# 修法：类名只有一个来源。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "code"))
from data import CLASS_NAMES  # noqa: E402


# ---------- 变体 ----------
def _clahe(im):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _gamma(im, g):
    lut = np.clip((np.arange(256) / 255.0) ** g * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(im, lut)


def _center_crop(im, ratio, where="center"):
    h, w = im.shape[:2]
    s = int(round(min(h, w) * ratio))
    if where == "center":
        y0, x0 = (h - s) // 2, (w - s) // 2
    else:                                    # 左上（最坏位置）
        y0, x0 = 0, 0
    return im[y0:y0 + s, x0:x0 + s]


VARIANTS = {
    # 名称: (函数, 说明)
    "base":        (lambda im: im,                                     "直接 resize（valid 口径）"),
    "crop_85":     (lambda im: _center_crop(im, 0.85),                 "中心裁 85%（常规增强）"),
    "crop_75":     (lambda im: _center_crop(im, 0.75),                 "中心裁 75%（强增强）"),
    "crop_75_TL":  (lambda im: _center_crop(im, 0.75, "tl"),           "左上裁 75%（最坏位置）"),
    "clahe":       (_clahe,                                            "CLAHE c=2.0"),
    "gamma_0.75":  (lambda im: _gamma(im, 0.75),                       "gamma 0.75（提亮）"),
    "gamma_1.35":  (lambda im: _gamma(im, 1.35),                       "gamma 1.35（压暗）"),
    "bright_-25":  (lambda im: np.clip(im.astype(np.int16) - 25, 0, 255).astype(np.uint8),
                                                              "整体 -25（欠曝）"),
    "blur":        (lambda im: cv2.GaussianBlur(im, (5, 5), 0),        "高斯模糊 σ≈1.1"),
    "noise":       (None,                                              "高斯噪声 σ=6"),
}


# ---------- 指标 ----------
def _auc(y, p):
    pos = y > 0.5
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ranks = np.empty(len(p))
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and ps[j + 1] == ps[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def macro(y, p):
    v = [_auc(y[:, c], p[:, c]) for c in range(y.shape[1])]
    return float(np.nanmean(v))


def study_level(p, sid):
    uniq, inv = np.unique(sid, return_inverse=True)
    sp = np.zeros((len(uniq), p.shape[1]))
    np.add.at(sp, inv, p)
    sp /= np.bincount(inv)[:, None]
    return sp, uniq


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True

    m = build_model("convnext_tiny", pretrained=False)
    replace_head(m, "convnext_tiny", dropout=0.15)
    m.load_state_dict(torch.load(CKPT, map_location="cpu"))
    m.eval().to(dev)
    print(f"[模型] v7_cnxT_320_light 载入完成（{sum(p.numel() for p in m.parameters())/1e6:.1f}M）")

    # 数据
    v = pd.read_csv(ROOT / "data" / "raw" / "cxr_first" / "valid.csv")
    root = ROOT / "data" / "raw" / "cxr_first" / "valid"
    ids, paths, sids, views, ys = [], [], [], [], []
    for r in v.itertuples(index=False):
        p = root / r.Subject_id / r.Study_id / r.Dicom_id
        if not p.suffix:
            p = p.with_suffix(".jpg")
        if not p.exists():
            p = root / r.Subject_id / r.Study_id / f"{r.Dicom_id}.jpg"
        if not p.exists():
            continue
        y = np.zeros(10, dtype=np.float32)
        s = str(r.Predict_class) if pd.notna(r.Predict_class) else ""
        for t in s.split(";"):
            t = t.strip()
            if t:
                y[int(t) - 1] = 1.0
        ids.append(r.Dicom_id)
        paths.append(p)
        sids.append(r.Study_id)
        views.append(r.ViewPosition)
        ys.append(y)
    y = np.stack(ys)
    sids = np.array(sids)
    views = np.array([str(x).upper() for x in views])
    print(f"[数据] {len(paths)} 图 / {len(np.unique(sids))} Study；"
          f"AP {np.mean(views!='PA')*100:.1f}%")

    # 读一次原图，压到 MID
    print("[读图] ...", flush=True)
    mids = []
    for p in paths:
        im = read_image(p)
        if im is None:
            im = np.zeros((MID, MID, 3), np.uint8)
        mids.append(cv2.resize(im, (MID, MID), interpolation=cv2.INTER_AREA))
    mids = np.stack(mids)
    print(f"[读图] 完成 {mids.nbytes/1e6:.0f} MB")

    def to_tensor(im):
        x = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        x = x.astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))

    results = {}
    rng = np.random.default_rng(0)
    for name, (fn, desc) in VARIANTS.items():
        ims = []
        for im in mids:
            if name == "noise":
                n = rng.normal(0, 6.0, im.shape).astype(np.float32)
                ims.append(np.clip(im.astype(np.float32) + n, 0, 255).astype(np.uint8))
            else:
                ims.append(fn(im))
        probs = np.zeros((len(ims), 10), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(ims), BATCH):
                batch = torch.stack([to_tensor(x) for x in ims[i:i + BATCH]]).to(dev)
                probs[i:i + BATCH] = torch.sigmoid(m(batch)).float().cpu().numpy()
        sp, uniq = study_level(probs, sids)
        sy = np.stack([y[sids == s][0] for s in uniq])
        per = [_auc(sy[:, c], sp[:, c]) for c in range(10)]
        results[name] = {"desc": desc, "macro": macro(sy, sp), "per_class": per}
        print(f"{name:12s} macro={results[name]['macro']:.4f}  ({desc})", flush=True)

    # 表格
    base = results["base"]
    print("\n" + "=" * 96)
    print("逐类 Study-AUC（v7 权重固定，只改输入预处理）")
    print("=" * 96)
    hdr = f"{'变体':12s}" + "".join(f"{n[:6]:>7s}" for n in CLASS_NAMES) + f"{'macro':>8s}"
    print(hdr)
    for name, r in results.items():
        row = f"{name:12s}" + "".join(
            f"{v:7.3f}" if not np.isnan(v) else "    ---" for v in r["per_class"])
        print(row + f"{r['macro']:8.4f}")
    print("-" * 96)
    print(f"{'Δ vs base':12s}" + "".join(f"{n[:6]:>7s}" for n in CLASS_NAMES) + f"{'Δmacro':>8s}")
    for name, r in results.items():
        if name == "base":
            continue
        d = np.array(r["per_class"]) - np.array(base["per_class"])
        row = f"{name:12s}" + "".join(
            f"{v:+7.3f}" if not np.isnan(v) else "    ---" for v in d)
        print(row + f"{r['macro']-base['macro']:+8.4f}")

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT}")

    # 结论提示
    print("\n" + "=" * 96)
    print("读数提示")
    print("=" * 96)
    worst = min((k for k in results if k != "base"),
                key=lambda k: results[k]["macro"])
    print(f"最伤 macro 的扰动：{worst} "
          f"({results[worst]['macro']-base['macro']:+.4f})")
    for c, nm in enumerate(CLASS_NAMES):
        d = {k: results[k]["per_class"][c] - base["per_class"][c]
             for k in results if k != "base"}
        d = {k: v for k, v in d.items() if not np.isnan(v)}
        wk = min(d, key=d.get)
        print(f"  {nm:14s} 最脆于 {wk:12s} ({d[wk]:+.3f})   "
              f"裁剪-75 {d.get('crop_75', float('nan')):+.3f}   "
              f"强度(gamma/blur)均值 "
              f"{np.mean([d[k] for k in ('gamma_0.75','gamma_1.35','bright_-25','blur') if k in d]):+.3f}")


if __name__ == "__main__":
    main()
