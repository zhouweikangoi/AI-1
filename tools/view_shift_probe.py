#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""体位构成偏移探针 —— 用 test 的体位组成重新加权 valid 读数

## 动机（这条线此前从未被算过）

`131` 记过一句话但只当注释用掉了：
    「AP 组 Study-AUC 0.745 vs PA 0.873，而 test 里 AP 占 62.6%」

2026-11-08 实测三个 split 的 Study 级体位构成，差异很大：

    纯 AP（单图）      train 50.4%   valid 51.5%   test 59.3%
    LATERAL+PA（双图） train 24.6%   valid 22.5%   test 12.9%

test 里「只有一张前后位片」的 Study 多了 8 个点，「正位+侧位两张」少了一半。
而 AP 组既更难（0.745），又多是单图（Study 级 mean 聚合没有第二张图帮忙降噪）。
→ **同一批权重在 test 上会被更多地压到 AP 单图 Study 上，AUC 自然更低。**

这与「gap 0.037 到底是什么」直接相关，而且和患者密度、患者泄漏、设备尺寸都不同：
前三条已实测否证（0 泄漏、尺寸分布一致、患者内 pair 占比 test 反而更低）。

## 算法

给每个 Study 一个体位组 g(i)，令 w_i = share_test[g(i)] / share_valid[g(i)]，再算

    AUC_k = Σ_{i∈pos, j∈neg} w_i·w_j·(1[p_i>p_j] + 0.5·1[p_i=p_j]) / Σ w_i·w_j

重加权后各组的权重占比正好等于 test 的占比。这是「把 valid 的体位结构搬到 test」
的近似，权重只由 csv 的 ViewPosition 决定，与标签、与模型无关。

## 判据

对 6 个已上线配置：若加权后的读数残差（加权valid − 线上）明显小于标准口径的 +0.037，
则 gap 得到解释；同时看加权口径下的排序是否更接近线上排序。反之则作废。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

NC = 10


def study_groups(split: str):
    """Study → (体位组, 图数) 两个标签"""
    d = pd.read_csv(os.path.join(ROOT, f"data/raw/cxr_first/{split}.csv"))
    d["ViewPosition"] = d.ViewPosition.fillna("NaN")
    out_v, out_n = {}, {}
    for sid, blk in d.groupby("Study_id"):
        vs = set(blk.ViewPosition)
        n = len(blk)
        if vs == {"AP"}:
            g = "AP_only"
        elif "LATERAL" in vs and "PA" in vs:
            g = "LAT+PA"
        elif "LL" in vs and "PA" in vs:
            g = "LL+PA"
        elif "AP" in vs and "LATERAL" in vs:
            g = "AP+LAT"
        elif vs == {"NaN"}:
            g = "unknown"
        else:
            g = "other"
        out_v[sid] = g
        out_n[sid] = n
    return out_v, out_n


def shares(gmap, order):
    s = pd.Series(gmap)
    vc = s.value_counts(normalize=True)
    return {g: float(vc.get(g, 0.0)) for g in order}


def group_weights(gmap_valid, order, sh_test, sh_valid):
    w = {}
    for sid, g in gmap_valid.items():
        sv = sh_valid.get(g, 0.0)
        w[sid] = (sh_test.get(g, 0.0) / sv) if sv > 0 else 0.0
    # 归一化到均值 1，避免数值尺度影响
    arr = np.array(list(w.values()))
    m = arr.mean()
    if m > 0:
        w = {k: v / m for k, v in w.items()}
    return w


def weighted_auc(y, s, w):
    pos = y == 1
    neg = ~pos
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    Sp, Sn = s[pos], s[neg]
    W = w[pos][:, None] * w[neg][None, :]
    gt = (Sp[:, None] > Sn[None, :]).astype(np.float64)
    eq = (Sp[:, None] == Sn[None, :]).astype(np.float64)
    den = W.sum()
    return float((W * (gt + 0.5 * eq)).sum() / den) if den > 0 else float("nan")


def macro_w(y, p, w):
    a = [weighted_auc(y[:, k], p[:, k], w) for k in range(y.shape[1])]
    a = [x for x in a if not np.isnan(x)]
    return float(np.mean(a)) if a else float("nan")


HISTORY = [
    ("#15", 0.7752, ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]),
    ("#17", 0.7763, ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]),
    ("#18", 0.7756, ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512",
                     "v2_b0_320_reg"]),
    ("#19", 0.7757, ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512",
                     "v72_cnxT_320_ema_auc_s33@448"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-enum", action="store_true",
                    help="（默认拒绝）按 test 体位构成重排成员 —— 违反规则第 5 条，见下")
    ap.add_argument("--floor", type=float, default=0.785)
    ap.add_argument("--topk", type=int, default=10)
    a = ap.parse_args()

    if a.allow_enum:
        raise SystemExit(
            "拒绝执行：用 test 的体位构成给 valid 样本加权、再据此挑选融合成员，"
            "等于用测试集统计量拟合参数，违反规则第 5 条。\n"
            "本项目已有先例并由 train.py 强制拦截：--view-match test 会被直接拒绝、"
            "--select-by view 已整体移除。\n"
            "本脚本只允许做一件事：**事后解释 gap**（把 valid 读数校正到 test 的"
            "体位结构上，看能解释多少差异）。任何选优、调参、挑成员都必须用"
            "train/valid 的原生口径。")

    gv, nv = study_groups("valid")
    gt_split, nt = study_groups("test")
    order = ["AP_only", "LAT+PA", "LL+PA", "AP+LAT", "other", "unknown"]
    sh_v = shares(gv, order)
    sh_t = shares(gt_split, order)
    print("=== Study 级体位构成 ===")
    print(f"{'组':10s} {'valid':>8s} {'test':>8s} {'倍数':>7s}")
    for g in order:
        r = (sh_t[g] / sh_v[g]) if sh_v[g] > 0 else float('nan')
        print(f"{g:10s} {sh_v[g]*100:7.1f}% {sh_t[g]*100:7.1f}% {r:7.2f}×")
    print()
    print("=== Study 图数构成 ===")
    for nm, nmap in (("valid", nv), ("test", nt)):
        s = pd.Series(list(nmap.values()))
        print(f"  {nm}: 单图 {(s==1).mean()*100:.1f}%  双图 {(s==2).mean()*100:.1f}%  "
              f"≥3图 {(s>=3).mean()*100:.1f}%")
    print()

    import triple_enum as T
    d = T.load_all()
    Y = list(d.values())[0][1]
    studies = sorted(gv.keys())  # 只为断言数量
    assert len(Y) == len(studies), f"Study 数 {len(Y)} != {len(studies)}"

    # triple_enum.load_all 用 groupby("sid", sort=False) → Study 顺序 = sid 首次出现顺序
    import glob as _glob
    z = np.load(sorted(_glob.glob(os.path.join(ROOT, "runs/.cache_valid_pred/*_valid_fp16.npz")))[0],
                allow_pickle=True)
    order_ids = [str(x) for x in pd.unique(z["sid"])]
    print(f"Study 顺序取自缓存 sid（unique, keep-order）：{len(order_ids)} 个")
    missing = [k for k in order_ids if k not in gv]
    if missing:
        print(f"!! {len(missing)} 个 Study 在 valid.csv 里找不到（例：{missing[:3]}）")
    wmap = group_weights(gv, order, sh_t, sh_v)
    w_vec = np.array([wmap.get(k, 1.0) for k in order_ids])
    print(f"权重向量：n={len(w_vec)}  min={w_vec.min():.3f} max={w_vec.max():.3f} "
          f"mean={w_vec.mean():.3f}")

    print()
    print("=== 各体位组单独的 Study-AUC（#17 融合）===")
    mem = ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]
    P = np.mean([d[m][0] for m in mem], axis=0)
    gser = pd.Series([gv[k] for k in order_ids])
    for g in order:
        idx = np.where(gser.values == g)[0]
        if len(idx) < 20:
            continue
        from triple_enum import macro_auc
        sub = macro_auc(Y[idx], P[idx])[0]
        print(f"  {g:10s} n={len(idx):4d}  Study-AUC {sub:.4f}")

    print()
    print("=== 6 个历史配置：标准 vs 体位加权 vs 线上 ===")
    print(f"{'提交':6s} {'线上':>8s} {'标准':>9s} {'gap':>9s} {'体位加权':>9s} {'加权-线上':>10s}")
    rows = []
    for tag, online, members in HISTORY:
        mm = [m for m in members if m in d]
        if len(mm) < len(members):
            continue
        P = np.mean([d[m][0] for m in mm], axis=0)
        from triple_enum import macro_auc
        pl = macro_auc(Y, P)[0]
        pw = macro_w(Y, P, w_vec)
        print(f"{tag:6s} {online:8.4f} {pl:9.6f} {pl-online:+9.6f} {pw:9.6f} {pw-online:+10.4f}")
        rows.append((tag, online, pl, pw))
    if rows:
        ep = np.mean([r[2] - r[1] for r in rows])
        ew = np.mean([r[3] - r[1] for r in rows])
        print()
        print(f"平均残差：标准 {ep:+.6f}  体位加权 {ew:+.6f}  "
              f"→ 改善 {abs(ep)-abs(ew):+.6f}")
        print("（改善 ≈ 0 或负 → 该假设不能解释 gap，作废）")
    return

if __name__ == "__main__":
    main()
