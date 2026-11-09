#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单成员读出升级：训练头 + 10% 的 s3 探针（固定配方，不再调参）。

配方来源与依据（2026-11-10 实证）：
    队友 best-auc 分支的 V72 实际是 `p = 0.9·训练头 + 0.1·s2gap探针`。
    我们用「他们的权重 + 他们的解码路径 + 仅 train 拟合的探针」完整复现：
        探针单独 0.793607  <  训练头 0.807528  <  0.9/0.1 混合 0.810485
    对方实测 0.810479，差 6e-6 → 机制确认，且**不是 valid 泄漏**
    （探针只在 train 上拟合；把 valid 并进去反而得到 0.8374 的 in-sample 假高）。

为什么弱的能推高强的：
    探针吃的是 stage-3（384 维、位置更靠中间）的 GAP 特征，与训练头的 768 维
    池化特征误差结构不同。等权混合会拖累，但 10% 权重只借用它的排序信息。

纪律：
    C=0.01、balanced、mean 池化、s3、share=0.1 —— 全部照抄，**不逐成员调**。
    一调就变成在 valid 上选优，回到 §92 那个 −0.004 的坑里。

用法：
    python tools/upgrade_member.py --feat runs/.feat/v7 --cache v7_cnxT_320_light --out runs/.feat/up_v7.npz
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SHARE = 0.10
C_FIX = 0.01
TAP = "s3"


def ma(yt, ys):
    return float(np.mean([roc_auc_score(yt[:, k], ys[:, k]) for k in range(yt.shape[1])
                          if yt[:, k].min() != yt[:, k].max()]))


def pool(sid, y, f, how="mean"):
    us, inv = np.unique(sid, return_inverse=True)
    f = f.astype(np.float32)
    if how == "mean":
        acc = np.zeros((len(us), f.shape[1]), np.float32)
        np.add.at(acc, inv, f)
        acc /= np.bincount(inv)[:, None]
    else:
        acc = np.full((len(us), f.shape[1]), -np.inf, np.float32)
        np.maximum.at(acc, inv, f)
    yy = np.zeros((len(us), y.shape[1]), np.float32)
    for i, s in enumerate(inv):
        if not yy[s].any():
            yy[s] = y[i]
    return us, acc, yy


def fit_probe(Xtr, ytr, Xva):
    sc = StandardScaler().fit(Xtr)
    X, V = sc.transform(Xtr), sc.transform(Xva)
    Q = np.zeros((len(Xva), ytr.shape[1]))
    for c in range(ytr.shape[1]):
        if ytr[:, c].min() == ytr[:, c].max():
            Q[:, c] = 0.0
            continue
        lr = LogisticRegression(C=C_FIX, class_weight="balanced", solver="liblinear",
                                max_iter=2000, tol=1e-5)
        lr.fit(X, ytr[:, c])
        Q[:, c] = lr.decision_function(V)
    return 1.0 / (1.0 + np.exp(-Q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True, help="runs/.feat/<tag> 前缀")
    ap.add_argument("--cache", default="", help="训练头的 valid 缓存名（特征里无 head 时用）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tr = np.load(f"{a.feat}_train@feat.npz")
    va = np.load(f"{a.feat}_valid@feat.npz")
    utr, Xtr, ytr = pool(tr["sid"], tr["y"].astype(np.float32), tr[TAP])
    uva, Xva, yva = pool(va["sid"], va["y"].astype(np.float32), va[TAP])

    # 训练头（Study 级）：优先用同一次前向存下的 head，退回既有缓存
    if "head" in va.files:
        _, Hva, _ = pool(va["sid"], va["y"].astype(np.float32), va["head"])
        src = "同次前向"
    else:
        if not a.cache:
            raise SystemExit("特征里没有 head，且未指定 --cache")
        d = np.load(f"runs/.cache_valid_pred/{a.cache}_valid_fp16.npz", allow_pickle=True)
        us, inv = np.unique(d["sid"], return_inverse=True)
        H = np.zeros((len(us), 10))
        np.add.at(H, inv, d["p"].astype(np.float64))
        H /= np.bincount(inv)[:, None]
        idx = [list(us).index(s) for s in uva]
        Hva = H[idx]
        src = f"缓存 {a.cache}"

    q = fit_probe(Xtr, ytr, Xva)
    print(f"成员 {Path(a.feat).name} | {uva.shape[0]} Study | 头来源 {src}")
    print(f"  训练头        {ma(yva, Hva):.6f}")
    print(f"  探针(仅train) {ma(yva, q):.6f}")
    best = (0, 0)
    for s in (0.05, 0.10, 0.15, 0.20):
        v = ma(yva, (1 - s) * Hva + s * q)
        print(f"  blend {s:.2f}     {v:.6f}")
        if s == SHARE:
            best = (v, s)
    print(f"  ★ 固定 share={SHARE} → {best[0]:.6f}  "
          f"({best[0] - ma(yva, Hva):+.6f} vs 训练头)")

    np.savez_compressed(a.out, sid=uva, y=yva.astype(np.float16),
                        head=Hva.astype(np.float32), probe=q.astype(np.float32),
                        blend=((1 - SHARE) * Hva + SHARE * q).astype(np.float32),
                        auc_head=np.float32(ma(yva, Hva)),
                        auc_blend=np.float32(best[0]))
    print(f"  → {a.out}")


if __name__ == "__main__":
    main()
