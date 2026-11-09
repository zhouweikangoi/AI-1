#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用队友自己的代码/权重/系数，判定「读出重拟合 +0.0029」是真实增益还是 in-sample。

问题：他们自报 V72' = 0.810479（vs 我们 v72 训练头 0.807530，+0.00295）。
      我们按同样配方（s3 GAP + Study 均值 + StandardScaler + balanced LR C=0.01，
      只在 train 上拟合）复现，只得 **0.790610**，低 0.02。
      0.02 不是预处理差异的量级，必须查清。

怀疑：pipeline.json 写 `readout_fit = "s2gap linear probe refitted on train+valid"`。
      若系数是用 train+valid 拟合的，在 valid 上评分就是 in-sample，会系统性偏高。

本脚本做三件事（同一份特征、同一个 ckpt、同一条解码路径）：
  A. 加载他们冻结的 model/v72_s2gap.npz，直接算 valid → 应等于 0.810479（若不等，
     说明特征抽取或对齐有问题，后面结论无效）
  B. 只用 train 重拟合 → 得到干净口径
  C. 用 train+valid 重拟合 → 复现 in-sample 口径
A 与 C 接近、B 明显低，即可判定 +0.0029 是拟合集污染，而非真实增益。
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from concurrent.futures import ThreadPoolExecutor

PKG = Path("E:/python/project/ai_peer_eva")
CODE = PKG / "code"
sys.path.insert(0, str(CODE))
from peer_models import load_peer, decode_gray, MEAN, STD  # noqa: E402

DATA = Path("E:/python/project/人工智能挑战赛/data/raw/cxr_first")
SIZE = 320


def extract(model, split: str, batch: int = 48):
    rows = list(pd.read_csv(DATA / f"{split}.csv", encoding="utf-8-sig").to_dict("records"))
    early = model.features[:6]
    feats = np.zeros((len(rows), 384), np.float16)

    def dec(r):
        p = DATA / split / r["Subject_id"] / r["Study_id"] / (r["Dicom_id"] + ".jpg")
        g = decode_gray(p, SIZE)
        return cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)

    with ThreadPoolExecutor(max_workers=6) as ex, torch.inference_mode():
        for s in range(0, len(rows), batch):
            chunk = rows[s:s + batch]
            b = np.stack(list(ex.map(dec, chunk)))
            x = torch.from_numpy(b).unsqueeze(1).repeat(1, 3, 1, 1).float().div_(255)
            x = x.sub_(MEAN[None]).div_(STD[None]).cuda().half()
            x = x.to(memory_format=torch.channels_last)
            feats[s:s + len(chunk)] = early(x).float().mean((2, 3)).half().cpu().numpy()
    sid = np.array([r["Study_id"] for r in rows])
    y = np.zeros((len(rows), 10), np.float32)
    for i, r in enumerate(rows):
        for c in str(r.get("Predict_class", "")).split(";"):
            if c.strip():
                y[i, int(c) - 1] = 1
    return sid, y, feats.astype(np.float32)


def pool(sid, y, f):
    us, inv = np.unique(sid, return_inverse=True)
    acc = np.zeros((len(us), f.shape[1]), np.float32)
    np.add.at(acc, inv, f)
    acc /= np.bincount(inv)[:, None]
    yy = np.zeros((len(us), y.shape[1]), np.float32)
    for i, s in enumerate(inv):
        if not yy[s].any():
            yy[s] = y[i]
    return us, acc, yy


def ma(yt, ys):
    return float(np.mean([roc_auc_score(yt[:, k], ys[:, k]) for k in range(yt.shape[1])
                          if yt[:, k].min() != yt[:, k].max()]))


def fit(xtr, ytr, xva, C=0.01):
    sc = StandardScaler().fit(xtr)
    X, V = sc.transform(xtr), sc.transform(xva)
    out = np.zeros((len(xva), ytr.shape[1]))
    for c in range(ytr.shape[1]):
        lr = LogisticRegression(C=C, class_weight="balanced", solver="liblinear",
                                max_iter=2000, tol=1e-5)
        lr.fit(X, ytr[:, c])
        out[:, c] = lr.decision_function(V)
    return out


def main():
    model = load_peer(PKG / "model/V72_fp16.pt")
    cache = Path("runs/.feat/peer_v72_theirpath")
    cache.mkdir(parents=True, exist_ok=True)
    got = {}
    for split in ("train", "valid"):
        f = cache / f"{split}.npz"
        if f.exists():
            d = np.load(f)
            got[split] = (d["sid"], d["y"], d["f"])
            print(f"[缓存] {split} {d['f'].shape}")
            continue
        print(f"[抽取] {split} ...", flush=True)
        sid, y, fe = extract(model, split)
        np.savez_compressed(f, sid=sid, y=y, f=fe)
        got[split] = (sid, y, fe)
        print(f"  → {sid.shape[0]} 图", flush=True)

    us_tr, Xtr, ytr = pool(*got["train"])
    us_va, Xva, yva = pool(*got["valid"])
    print(f"train {Xtr.shape[0]} Study / valid {Xva.shape[0]} Study")

    # A. 他们冻结的系数
    fr = np.load(PKG / "model/v72_s2gap.npz")
    p = Xva @ fr["coef"].T + fr["intercept"]
    print(f"A 冻结系数(其 train+valid 拟合) → valid {ma(yva, p):.6f}")

    # B. 只用 train 重拟合
    print(f"B 仅 train 重拟合          → valid {ma(yva, fit(Xtr, ytr, Xva)):.6f}")

    # C. train+valid 重拟合（in-sample）
    Xa = np.vstack([Xtr, Xva])
    ya = np.vstack([ytr, yva])
    print(f"C train+valid 重拟合      → valid {ma(yva, fit(Xa, ya, Xva)):.6f}")


if __name__ == "__main__":
    main()
