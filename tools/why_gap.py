#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""为什么我们和榜首差 4.97 分？—— 把差距拆成「方法」和「患者抽样」

问题来源：test 只有 136 个患者 / 1414 个 Study（10.4 Study/人），
而 valid 是 228 患者 / 859 Study（3.77 Study/人）。
患者数少 → macro-AUC 的抽样噪声大 → 需要知道：
  ① 单个模型的分数噪声有多大（test 条件下）
  ② 两个「真实水平完全相同」的模型，观测分数差能有多大（配对 Δ 噪声）
  ③ 我们的 0.7722 与榜首 0.8219 的 0.0497，相当于几个 σ

方法：患者级 cluster bootstrap（有放回重采患者，整块带走其全部 Study）。
零 GPU，只用已有 valid 缓存 + valid.csv 的 Study→患者映射。

用法：
    python tools/why_gap.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs" / ".cache_valid_pred"
OUT = ROOT / "runs" / "why_gap.json"

NUM_CLASSES = 10
B = 2000
RNG = np.random.default_rng(20261101)


# ---------- 指标 ----------
def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """单类 AUC，含并列处理（rank 平均）。不足以计算 → nan"""
    pos = y > 0.5
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and ps[j + 1] == ps[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    vals = [_auc(y[:, c], p[:, c]) for c in range(NUM_CLASSES)]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def study_agg(p: np.ndarray, sid: np.ndarray):
    """图像级 → Study 级（均值），返回 (study_p, index, inverse)"""
    uniq, inv = np.unique(sid, return_inverse=True)
    sp = np.zeros((len(uniq), p.shape[1]), dtype=np.float64)
    np.add.at(sp, inv, p)
    cnt = np.bincount(inv).astype(np.float64)[:, None]
    return sp / cnt, uniq, inv


# ---------- 载入 ----------
def load_valid_map():
    v = pd.read_csv(ROOT / "data" / "raw" / "cxr_first" / "valid.csv")
    m = v.drop_duplicates("Study_id").set_index("Study_id")["Subject_id"]
    return m.to_dict()


def load_cache(name: str):
    f = CACHE / f"{name}_valid_fp16.npz"
    if not f.exists():
        return None
    d = np.load(f, allow_pickle=True)
    return d["p"].astype(np.float64), d["y"].astype(np.float64), d["sid"].astype(str)


# ---------- 主分析 ----------
def prep(name, sid2pid):
    r = load_cache(name)
    if r is None:
        return None
    p, y, sid = r
    sp, uniq, _ = study_agg(p, sid)
    sy = np.zeros_like(sp)
    first = {}
    for i, s in enumerate(sid):
        if s not in first:
            first[s] = i
    idx = np.array([first[s] for s in uniq])
    sy = y[idx]
    pid = np.array([sid2pid[s] for s in uniq])
    return sp, sy, pid


def cluster_boot(sp, sy, pid, n_pat, B=B):
    """重采 n_pat 个患者，返回每次的 macro-AUC 序列（nan 表示该次不可算）"""
    pats = np.unique(pid)
    # 每个患者的 study 下标
    groups = {q: np.where(pid == q)[0] for q in pats}
    out = np.full(B, np.nan)
    for b in range(B):
        pick = RNG.choice(pats, size=n_pat, replace=True)
        rows = np.concatenate([groups[q] for q in pick])
        a = macro_auc(sy[rows], sp[rows])
        out[b] = a
    return out


def paired_boot(spA, syA, pidA, spB, syB, pidB, n_pat, B=B):
    """同一患者重采下两个模型的 macro-AUC 与 Δ（要求两模型 Study 顺序一致）"""
    assert len(pidA) == len(pidB), "两模型 Study 数不一致"
    pats = np.unique(pidA)
    groups = {q: np.where(pidA == q)[0] for q in pats}
    a_arr = np.full(B, np.nan)
    b_arr = np.full(B, np.nan)
    for i in range(B):
        pick = RNG.choice(pats, size=n_pat, replace=True)
        rows = np.concatenate([groups[q] for q in pick])
        a_arr[i] = macro_auc(syA[rows], spA[rows])
        b_arr[i] = macro_auc(syB[rows], spB[rows])
    return a_arr, b_arr


def main():
    print("=" * 78)
    print("为什么我们和榜首差 4.97 分 —— 患者抽样噪声分解")
    print("=" * 78)

    sid2pid = load_valid_map()
    print(f"\nvalid: {len(sid2pid)} 个 Study 有患者映射")

    # test 患者结构
    t = pd.read_csv(ROOT / "data" / "raw" / "cxr_first" / "test.csv")
    g = t.groupby("Subject_id")["Study_id"].nunique()
    s = g.sort_values(ascending=False)
    print(f"test : {len(g)} 患者 / {t['Study_id'].nunique()} Study "
          f"({t['Study_id'].nunique()/len(g):.2f}/人)")
    print(f"       top1 患者占 {100*s.iloc[0]/s.sum():.1f}% / "
          f"top5 {100*s.head(5).sum()/s.sum():.1f}% / "
          f"top20 {100*s.head(20).sum()/s.sum():.1f}%")

    # 三个相关度递减的模型对
    pairs = [
        ("v31_384ema_auc", "v31_384ema_s21", "同配方不同种子（最高相关）"),
        ("v31_384ema_auc", "v7_cnxT_320_light", "同骨干不同配方/分辨率"),
        ("v31_384ema_auc", "v1_b0_320_pre", "不同骨干（B0 vs ConvNeXt）"),
    ]

    models = sorted({m for pr in pairs for m in pr[:2]})
    cache = {}
    for m in models:
        r = prep(m, sid2pid)
        if r is None:
            print(f"  [跳过] {m} 无缓存")
            continue
        cache[m] = r
        sp, sy, pid = r
        print(f"  {m:26s} valid macro-AUC = {macro_auc(sy, sp):.4f}  "
              f"({len(sp)} Study / {len(np.unique(pid))} 患者)")

    res = {"test_structure": {"patients": int(len(g)),
                              "studies": int(t["Study_id"].nunique()),
                              "top1_share": float(s.iloc[0] / s.sum()),
                              "top20_share": float(s.head(20).sum() / s.sum())},
           "pairs": []}

    # ① 单模型：valid 规模(228) vs test 规模(136)
    print("\n" + "-" * 78)
    print("① 单模型分数噪声（患者级 cluster bootstrap）")
    print("-" * 78)
    print(f"{'模型':28s} {'n_pat':>6s} {'mean':>8s} {'sd':>8s} {'95%CI半宽':>10s}")
    single = {}
    for name, (sp, sy, pid) in cache.items():
        for n_pat in (228, 136):
            a = cluster_boot(sp, sy, pid, n_pat)
            a = a[~np.isnan(a)]
            single[(name, n_pat)] = (a.mean(), a.std(ddof=1))
            print(f"{name[:28]:28s} {n_pat:6d} {a.mean():8.4f} "
                  f"{a.std(ddof=1):8.4f} {1.96*a.std(ddof=1):10.4f}")
    res["single"] = {f"{k[0]}|{k[1]}": {"mean": v[0], "sd": v[1]}
                     for k, v in single.items()}

    # ② 配对 Δ 噪声
    print("\n" + "-" * 78)
    print("② 两模型分数差 Δ 的噪声（同一患者重采，配对）")
    print("-" * 78)
    print(f"{'模型对':38s} {'n_pat':>6s} {'Δ均值':>9s} {'Δsd':>8s} {'2sd门槛':>9s}")
    for a_name, b_name, label in pairs:
        if a_name not in cache or b_name not in cache:
            continue
        spA, syA, pidA = cache[a_name]
        spB, syB, pidB = cache[b_name]
        if len(pidA) != len(pidB):
            continue
        for n_pat in (228, 136):
            a_arr, b_arr = paired_boot(spA, syA, pidA, spB, syB, pidB, n_pat,
                                       B=600)
            ok = ~(np.isnan(a_arr) | np.isnan(b_arr))
            d = (a_arr - b_arr)[ok]
            print(f"{label[:38]:38s} {n_pat:6d} {d.mean():+9.4f} "
                  f"{d.std(ddof=1):8.4f} {2*d.std(ddof=1):9.4f}")
            res["pairs"].append({"label": label, "a": a_name, "b": b_name,
                                 "n_pat": n_pat, "delta_mean": float(d.mean()),
                                 "delta_sd": float(d.std(ddof=1))})

    # ③ 0.0497 相当于几个 σ
    print("\n" + "-" * 78)
    print("③ 我们 0.7722 与榜首 0.8219 的 0.0497 相当于几个 σ")
    print("-" * 78)
    GAP = 0.8219 - 0.7722
    sd_136 = np.mean([v[1] for k, v in single.items() if k[1] == 136])
    sd_228 = np.mean([v[1] for k, v in single.items() if k[1] == 228])
    print(f"差距 = {GAP:.4f}")
    print(f"单模型 test 规模 sd = {sd_136:.4f} → {GAP/sd_136:.2f} σ")
    print(f"单模型 valid 规模 sd = {sd_228:.4f} → {GAP/sd_228:.2f} σ")
    print(f"若两支队伍模型完全独立，差异 sd = √2 × {sd_136:.4f} = "
          f"{np.sqrt(2)*sd_136:.4f} → {GAP/(np.sqrt(2)*sd_136):.2f} σ")
    res["gap"] = {"value": GAP, "sd_test": float(sd_136),
                  "sd_valid": float(sd_228),
                  "sigma_indep": float(GAP / (np.sqrt(2) * sd_136))}

    # ④ 500 支队伍、真实水平相同 → 榜首期望位置
    print("\n" + "-" * 78)
    print("④ 若 N 支队伍真实水平完全相同，榜首的期望分数（纯抽样效应）")
    print("-" * 78)
    from math import sqrt
    # E[max of n standard normals] 近似 = sqrt(2 ln n) - (ln ln n + ln 4π)/(2 sqrt(2 ln n))
    def emax(n):
        import math
        a = math.sqrt(2 * math.log(n))
        return a - (math.log(math.log(n)) + math.log(4 * math.pi)) / (2 * a)
    print(f"{'N':>6s} {'E[max z]':>9s} {'加在 0.7722 上':>16s}")
    for n in (50, 100, 300, 500, 1000):
        z = emax(n)
        print(f"{n:6d} {z:9.2f} {0.7722 + sd_136*z:16.4f}")
    res["emax"] = {str(n): float(0.7722 + sd_136 * emax(n))
                   for n in (50, 100, 300, 500, 1000)}

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
