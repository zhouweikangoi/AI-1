#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐类融合权重（per-class weighting）+ 5 折 CV 检验。

为什么还没测过
--------------
`54` 的 `fuse_search.py` 搜的是**全局**两/三成员权重（所有类共用一组），
`129` 的 `sweep_small_weight.py` 也是全局。**「每一类单独一组权重」这个维度
从未搜过**，而逐类 AUC 跨度极大（c1 0.7469 / c8 0.7231 / c9 0.9118），
不同的差类完全可能偏好不同的成员。

设计
----
每类独立在单纯形上搜三成员权重（步长 1/--step），用 5 折 CV 剥掉选择偏差：
4 折选 w_c，留 1 折评。与「全局等权 #17」在同一批折上对比。
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(HERE, "runs", ".cache_valid_pred")

MEMBERS = ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]


def fast_auc(y, s):
    pos = y == 1
    npos, nneg = int(pos.sum()), len(y) - int(pos.sum())
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(s, method="average")
    return (r[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def macro(Y, P):
    a = [fast_auc(Y[:, k], P[:, k]) for k in range(P.shape[1])]
    a = [v for v in a if not np.isnan(v)]
    return float(np.mean(a))


def study_level(name):
    z = np.load(os.path.join(CACHE, f"{name}_valid_fp16.npz"), allow_pickle=True)
    p, y, sid = z["p"].astype(np.float64), z["y"].astype(np.int32), z["sid"]
    cols = [f"p{k}" for k in range(10)]
    df = pd.DataFrame(p, columns=cols)
    df["sid"], df["yi"] = sid, range(len(sid))
    g = df.groupby("sid", sort=False)
    return g[cols].mean().to_numpy(), y[g["yi"].first().to_numpy()]


def simplex(step):
    n = int(round(1.0 / step))
    return [(i / n, j / n, (n - i - j) / n)
            for i in range(n + 1) for j in range(n + 1 - i)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    Ms, Y = [], None
    for n in MEMBERS:
        p, y = study_level(n)
        if Y is None:
            Y = y
        else:
            assert (y == Y).all()
        Ms.append(p)
        print(f"  {n}")
    M = np.stack(Ms)  # (3, study, class)
    W = simplex(a.step)
    print(f"\n单纯形网格 {len(W)} 组，步长 {a.step}")

    glob = M.mean(0)
    print(f"全局等权 #17 = {macro(Y, glob):.6f}")

    # 全 valid 上逐类最优（有偏）
    best_w = []
    for k in range(10):
        sc = [fast_auc(Y[:, k], sum(w[m] * M[m][:, k] for m in range(3))) for w in W]
        best_w.append(W[int(np.nanargmax(sc))])
    P_best = np.stack([sum(best_w[k][m] * M[m][:, k] for m in range(3))
                       for k in range(10)], axis=1)
    print(f"全 valid 逐类最优 = {macro(Y, P_best):.6f} "
          f"({macro(Y, P_best) - macro(Y, glob):+.6f})  ← 有偏，只看上限")
    for k in range(10):
        print(f"  c{k+1}: w={best_w[k]}")

    # 5 折 CV
    rng = np.random.default_rng(a.seed)
    folds = np.array_split(rng.permutation(len(Y)), a.folds)
    sel, base = [], []
    for f in range(a.folds):
        tr = np.concatenate([folds[j] for j in range(a.folds) if j != f])
        te = folds[f]
        P = np.empty((len(te), 10))
        for k in range(10):
            sc = [fast_auc(Y[tr, k], sum(w[m] * M[m][tr, k] for m in range(3)))
                  for w in W]
            w = W[int(np.nanargmax(sc))]
            P[:, k] = sum(w[m] * M[m][te, k] for m in range(3))
        s_te = macro(Y[te], P)
        b_te = macro(Y[te], glob[te])
        sel.append(s_te)
        base.append(b_te)
        print(f"  fold {f}: sel {s_te:.6f}  base {b_te:.6f}  Δ {s_te-b_te:+.6f}")

    d = np.array(sel) - np.array(base)
    print(f"\n5 折 CV：逐类权重 OOF {np.mean(sel):.6f} ｜ 等权 OOF {np.mean(base):.6f}")
    print(f"  Δ = {d.mean():+.6f} ｜ 折间 SD {d.std(ddof=1):.6f} ｜ 各折 {np.round(d, 6)}")
    print(f"  全 valid 最优的虚高 ≈ {macro(Y, P_best) - np.mean(sel):+.6f}")


if __name__ == "__main__":
    main()
