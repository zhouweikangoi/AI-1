#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""患者密度加权 AUC —— 把 valid 的读数校正到 test 的患者结构上

## 要解决的问题

线上 gap 稳定在 0.037（n=6：mean 0.037237 / SD 0.000612）。本项目试过很多解释
（成员强弱、分辨率、EMA、TTA），全部反向或无效。但有一个结构差异从未被算进读数：

    valid  859 Study / 227 患者 = 3.77 Study/人
    test  1414 Study / 136 患者 = 10.40 Study/人   ← 患者内密度是 valid 的 2.8 倍

而 `131` 已实测：valid 上 **患者间 AUC 0.8166 / 患者内 0.6671**（差 −0.1494）。
同一患者的多次检查长得像、标签也高度一致，所以「患者内样本对」比「患者间样本对」
容易判对。test 里这类「容易对」的 pair 占比更高 → **同一个模型在 test 上的 AUC
天然更低**。

## 这个脚本做什么

给 valid 的每个样本对 (i,j) 一个权重：同患者 w_in、跨患者 w_out，使得
「患者内 pair 权重占比」正好等于 test 的占比。然后算加权 AUC：

    AUC_k = Σ_{i∈pos, j∈neg} w_ij·(1[p_i>p_j] + 0.5·1[p_i=p_j]) / Σ w_ij

这是对「把 valid 的患者结构搬到 test」的一个**可计算**的近似，不是拟合。
权重只由数据结构决定（患者分组 + test 的患者大小分布），与标签、与模型无关，
所以不存在用 valid 标签调参的问题。

## 怎么判它有用

1. 用它算 6 个**已上线**融合配置，看是否复现线上排序与 gap 大小；
2. 若复现 → 用它重新枚举 117 个成员的三组合，argmax 可能与标准 AUC 不同；
3. 若不复现 → 这条解释作废，gap 仍是未知量。

用法：
    python tools/patient_weighted_auc.py            # 验证 6 个历史提交
    python tools/patient_weighted_auc.py --enum     # 加权口径重新枚举
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

CACHE = os.path.join(ROOT, "runs", ".cache_valid_pred")
NC = 10


# ---------------------------------------------------------------- 数据结构
def split_stats(split: str):
    """返回该 split 的 Study 列表、患者 id、以及患者内 pair 占比 f"""
    d = pd.read_csv(os.path.join(ROOT, f"data/raw/cxr_first/{split}.csv"))
    g = d.groupby("Study_id")["Subject_id"].first()
    studies = g.index.values
    subj = g.values
    n_per = pd.Series(subj).value_counts().values
    n_in = float((n_per * (n_per - 1) / 2).sum())
    n_tot = len(studies) * (len(studies) - 1) / 2
    return studies, subj, n_in / n_tot, n_in, n_tot - n_in


def pair_weights(subj_valid, f_target):
    """给 valid 的样本对算权重，使患者内 pair 权重占比 = f_target"""
    _, _, f_valid, n_in, n_out = split_stats("valid")
    # w_in·n_in : w_out·n_out = f_target : (1-f_target)，并以 Σw = n_in+n_out 归一
    n_tot = n_in + n_out
    w_in = f_target * n_tot / max(n_in, 1.0)
    w_out = (1 - f_target) * n_tot / max(n_out, 1.0)
    same = subj_valid[:, None] == subj_valid[None, :]
    W = np.where(same, w_in, w_out).astype(np.float64)
    np.fill_diagonal(W, 0.0)
    return W, w_in, w_out


# ---------------------------------------------------------------- 加权 AUC
def weighted_auc(y: np.ndarray, s: np.ndarray, W: np.ndarray) -> float:
    """带 pair 权重的 AUC（等价于把每个 pair 复制 w 次）"""
    pos = y == 1
    neg = ~pos
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    Sp = s[pos]
    Sn = s[neg]
    Wpn = W[np.ix_(pos, neg)]
    gt = (Sp[:, None] > Sn[None, :]).astype(np.float64)
    eq = (Sp[:, None] == Sn[None, :]).astype(np.float64)
    num = float((Wpn * (gt + 0.5 * eq)).sum())
    den = float(Wpn.sum())
    return num / den if den > 0 else float("nan")


def macro_weighted(y, p, W):
    a = [weighted_auc(y[:, k], p[:, k], W) for k in range(y.shape[1])]
    a = [x for x in a if not np.isnan(x)]
    return float(np.mean(a)) if a else float("nan")


def macro_plain(y, p):
    from triple_enum import macro_auc
    return macro_auc(y, p)[0]


# ---------------------------------------------------------------- 主流程
HISTORY = [
    # (#编号, 线上分, [缓存名...])  —— 顺序为 v7 / v72 / v31@512 / 可选第4成员
    ("#14", 0.7749, ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "@mergeq12"]),
    ("#15", 0.7752, ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]),
    ("#16", 0.7757, ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]),
    ("#17", 0.7763, ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]),
    ("#18", 0.7756, ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512",
                     "v2_b0_320_reg"]),
    ("#19", 0.7757, ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512",
                     "v72_cnxT_320_ema_auc_s33@448"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enum", action="store_true", help="用加权口径重新枚举三组合")
    ap.add_argument("--floor", type=float, default=0.785)
    ap.add_argument("--topk", type=int, default=10)
    a = ap.parse_args()

    studies, subj_v, f_valid, n_in, n_out = split_stats("valid")
    _, _, f_test, t_in, t_out = split_stats("test")
    print(f"valid: {len(studies)} Study / {len(set(subj_v))} 患者  患者内 pair 占比 f = {f_valid:.4f}")
    print(f"test : 1414 Study / 136 患者  患者内 pair 占比 f = {f_test:.4f}")
    print(f"        → test 的「同患者 pair」占比是 valid 的 {f_test/f_valid:.2f} 倍")
    W, w_in, w_out = pair_weights(subj_v, f_test)
    print(f"权重：同患者 w_in={w_in:.3f}  跨患者 w_out={w_out:.3f}（比值 {w_in/w_out:.1f}×）")
    print()

    import triple_enum as T
    d = T.load_all()
    Y = list(d.values())[0][1]
    assert len(Y) == len(studies), f"Study 数不匹配 {len(Y)} vs {len(studies)}"

    if not a.enum:
        print("=== 用 6 个已上线配置验证：加权 AUC 能否复现线上分 ===")
        print(f"{'提交':6s} {'线上':>8s} {'标准valid':>10s} {'gap':>9s} {'加权valid':>10s} {'加权-线上':>10s}")
        rows = []
        for tag, online, members in HISTORY:
            mem = [m for m in members if m in d]
            if len(mem) < len(members):
                print(f"{tag:6s} {'—':>8s}  成员缺失 {[m for m in members if m not in d]}")
                continue
            P = np.mean([d[m][0] for m in mem], axis=0)
            p_plain = macro_plain(Y, P)
            p_wtd = macro_weighted(Y, P, W)
            print(f"{tag:6s} {online:8.4f} {p_plain:10.6f} {p_plain-online:+9.6f} "
                  f"{p_wtd:10.6f} {p_wtd-online:+10.4f}")
            rows.append((tag, online, p_plain, p_wtd))
        if rows:
            e_plain = np.mean([r[2] - r[1] for r in rows])
            e_wtd = np.mean([r[3] - r[1] for r in rows])
            print()
            print(f"平均高估：标准口径 {e_plain:+.6f}   加权口径 {e_wtd:+.6f}   "
                  f"→ 残差缩小 {abs(e_plain)-abs(e_wtd):+.6f}")
            sp = np.corrcoef([r[2] for r in rows], [r[1] for r in rows])[0, 1]
            sw = np.corrcoef([r[3] for r in rows], [r[1] for r in rows])[0, 1]
            print(f"与线上分的相关：标准 {sp:.3f}   加权 {sw:.3f}")
        return

    # ---- 加权口径重新枚举 ----
    import itertools
    names = list(d.keys())
    sc = {n: macro_plain(Y, d[n][0]) for n in names}
    keep = [n for n in names if sc[n] >= a.floor]
    print(f"单模 ≥{a.floor} 的成员 {len(keep)} 个 → C = {len(keep)*(len(keep)-1)*(len(keep)-2)//6}")
    Mw = np.stack([d[n][0] for n in keep])
    Yb = Y
    res = []
    for tri in itertools.combinations(range(len(keep)), 3):
        P = Mw[list(tri)].mean(0)
        res.append((macro_weighted(Yb, P, W), tri))
    res.sort(reverse=True, key=lambda x: x[0])
    print()
    print("=== 加权口径 top ===")
    for rank, (v, tri) in enumerate(res[: a.topk], 1):
        mem = [keep[i] for i in tri]
        p_plain = macro_plain(Yb, Mw[list(tri)].mean(0))
        print(f"{rank:3d}. 加权 {v:.6f} | 标准 {p_plain:.6f} | {' + '.join(m[:26] for m in mem)}")
    base = ("v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512")
    if all(b in keep for b in base):
        bi = tuple(keep.index(b) for b in base)
        P = Mw[list(bi)].mean(0)
        print()
        print(f"#17 本身：加权 {macro_weighted(Yb, P, W):.6f} / 标准 {macro_plain(Yb, P):.6f}")


if __name__ == "__main__":
    main()
