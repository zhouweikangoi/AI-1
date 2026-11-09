#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""三成员推理尺寸网格枚举（只读缓存，不训练）。

背景
----
#15 → #16 曾经证明「**换**推理尺寸」能赚（v31@384 → v31@512，单模更低但融合 +0.0005）。
但 #18/#19 只测过「**加**成员」，从没系统枚举过「三人池内逐个换尺寸」。
`73` 的 448 家族枚举是另一批成员，不含 v72。

本脚本把三个成员各自的可用尺寸全部拉平，枚举 3×2×3 = 18 种组合，
在官方 valid 的 859 Study 上算 macro-AUC，输出相对基线 #17 的 Δ。

可用尺寸（缓存实存）
    v7   320 / 384 / 448
    v72  320 / 448
    v31  384 / 448 / 512
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "code"))
CACHE = os.path.join(HERE, "runs", ".cache_valid_pred")

GRID = {
    "v7": {320: "v7_cnxT_320_light", 384: "fixres_v7_384", 448: "fixres_v7_448"},
    "v72": {320: "v72_cnxT_320_ema_auc_s33", 448: "v72_cnxT_320_ema_auc_s33@448"},
    "v31": {384: "v31_384ema_auc", 448: "v31_384ema_auc@448", 512: "fixres_v31_512"},
}
BASE = {"v7": 320, "v72": 320, "v31": 512}


def study_level(name):
    z = np.load(os.path.join(CACHE, f"{name}_valid_fp16.npz"), allow_pickle=True)
    p, y, sid = z["p"].astype(np.float64), z["y"].astype(np.int32), z["sid"]
    cols = [f"p{k}" for k in range(p.shape[1])]
    df = pd.DataFrame(p, columns=cols)
    df["sid"] = sid
    df["yi"] = range(len(sid))
    g = df.groupby("sid", sort=False)
    return g[cols].mean().to_numpy(), y[g["yi"].first().to_numpy()]


def main():
    from metrics import macro_auc

    cache, Y = {}, None
    for m, sizes in GRID.items():
        for s, n in sizes.items():
            p, y = study_level(n)
            if Y is None:
                Y = y
            else:
                assert (y == Y).all(), f"label mismatch {n}"
            cache[(m, s)] = p
            print(f"  {m}@{s}: {n}")

    rows = []
    for combo in itertools.product(*[sorted(GRID[m]) for m in GRID]):
        cfg = dict(zip(GRID, combo))
        P = np.mean([cache[(m, s)] for m, s in cfg.items()], axis=0)
        macro, per = macro_auc(Y, P)
        rows.append(dict(v7=cfg["v7"], v72=cfg["v72"], v31=cfg["v31"],
                         macro=macro, **{f"c{k+1}": v for k, v in enumerate(per)}))

    df = pd.DataFrame(rows).sort_values("macro", ascending=False).reset_index(drop=True)
    base = df[(df.v7 == BASE["v7"]) & (df.v72 == BASE["v72"]) & (df.v31 == BASE["v31"])]
    assert len(base) == 1, "baseline not in grid"
    b = float(base.macro.iloc[0])
    df["delta"] = df.macro - b
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:.6f}")
    print(f"\n基线 #17 (v7@320 + v72@320 + v31@512) = {b:.6f}")
    print("\n=== 18 组合（按 macro 降序） ===")
    print(df[["v7", "v72", "v31", "macro", "delta"]].to_string(index=False))

    print("\n=== 逐尺寸边际（固定其他两个为基线） ===")
    for m in GRID:
        for s in sorted(GRID[m]):
            cfg = dict(BASE)
            cfg[m] = s
            r = df[(df.v7 == cfg["v7"]) & (df.v72 == cfg["v72"]) & (df.v31 == cfg["v31"])]
            print(f"  {m:4s}@{s:<4d} -> {float(r.macro.iloc[0]):.6f} "
                  f"({float(r.macro.iloc[0]) - b:+.6f})")


if __name__ == "__main__":
    main()
