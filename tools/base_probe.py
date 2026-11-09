#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""convnext_base 探针：单模真实水平 + 与现有成员的互补性 + 融合上限。

为什么现在做（2026-11-09 凌晨，chain54 出结果）
------------------------------------------------
v140/v141 训练内 best Study-AUC 分别是 0.8069 / 0.8060，都低于 v124(tiny) 的 0.8098。
但训练内口径是「320 推理」，而 #17/#22 用的是 512 推理缓存。要下判决必须同口径：
所以先用 `cache_valid_pred.py --sizes 512` 生成 `v140_cnxB_320@512` /
`v141_cnxB_320@512` 两个缓存，这里统一算 macro。

三个问题，一个脚本回答：
  1. base 在 512 推理下能不能赢 tiny（同口径 macro）？
  2. base 与 v7/v72/v124 的相关性有多高？低于 0.85 才有真正的融合价值
     （历史上 v31s22@512 对 v7 是 0.8536，就是靠这条进了 #22）。
  3. 把 base 当第 3 成员塞进 #17/#22 结构，valid 上能到多少？能不能越过 0.817237？
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "code"))
CACHE = os.path.join(HERE, "runs", ".cache_valid_pred")

TARGETS = ["v140_cnxB_320@512", "v141_cnxB_320@512"]
MINORS = ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "v124_cnxT_320_lr1e4_ep6",
          "v31_384ema_s22@512", "fixres_v31_512"]


def fast_auc(y, s):
    from scipy.stats import rankdata
    n = len(y)
    pos = y == 1
    npos = int(pos.sum())
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(s, method="average")
    return (r[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def macro(y, p):
    a = [fast_auc(y[:, k], p[:, k]) for k in range(y.shape[1])]
    return float(np.mean([v for v in a if not np.isnan(v)]))


def load(name):
    p = os.path.join(CACHE, f"{name}_valid_fp16.npz")
    z = np.load(p, allow_pickle=True)
    return z["p"].astype(np.float64), z["y"].astype(np.int32), z["sid"].astype(str)


def to_study(p, y, sid):
    """图级 → Study 级（mean），返回 (p_s, y_s, 顺序不变的 sid 唯一列表)。"""
    order = []
    idx = {}
    for i, s in enumerate(sid):
        if s not in idx:
            idx[s] = len(order)
            order.append(s)
    acc = np.zeros((len(order), p.shape[1]))
    cnt = np.zeros(len(order))
    ys = np.zeros((len(order), y.shape[1]))
    for i, s in enumerate(sid):
        j = idx[s]
        acc[j] += p[i]
        cnt[j] += 1
        ys[j] = y[i]
    return acc / cnt[:, None], ys, order


def main():
    y = None
    cache = {}
    for n in TARGETS + MINORS:
        try:
            p, y_, sid = load(n)
        except FileNotFoundError:
            print(f"[缺] {n}")
            continue
        if y is None:
            y = y_
        assert (y_ == y).all()
        ps, ys, order = to_study(p, y_, sid)
        cache[n] = (ps, ys, order)
        print(f"[载入] {n:<28} 图级 macro={macro(y, p):.6f}  Study 级={macro(ys, ps):.6f}")

    print("\n=== 1. 同口径（512 推理）Study 级 macro 排序 ===")
    rank = sorted(cache.items(), key=lambda kv: -macro(kv[1][1], kv[1][0]))
    for n, (ps, ys, _) in rank:
        print(f"  {macro(ys, ps):.6f}  {n}")

    print("\n=== 2. base 与现有成员的 Study 级相关性（按类平均 Pearson）===")
    print(f"  {'member':<28} {'vs v140':>9} {'vs v141':>9}")
    for n in MINORS:
        if n not in cache:
            continue
        row = []
        for t in TARGETS:
            if t not in cache:
                row.append("   --  ")
                continue
            cs = []
            for k in range(10):
                a, b = cache[t][0][:, k], cache[n][0][:, k]
                if a.std() > 1e-9 and b.std() > 1e-9:
                    cs.append(np.corrcoef(a, b)[0, 1])
            row.append(f"{np.mean(cs):9.4f}")
        print(f"  {n:<28} {row[0]:>9} {row[1]:>9}")

    print("\n=== 3. 融合测试（Study 级等权平均）===")
    structs = {
        "#17  v7+v72+fixres_v31_512": ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33",
                                       "fixres_v31_512"],
        "#22  v7+v124+v31s22@512": ["v7_cnxT_320_light", "v124_cnxT_320_lr1e4_ep6",
                                    "v31_384ema_s22@512"],
        "v7+v72+v31s22@512": ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33",
                              "v31_384ema_s22@512"],
    }
    # 3a. 现有结构基线
    base_vals = {}
    for nm, mem in structs.items():
        if not all(m in cache for m in mem):
            continue
        ps = np.mean([cache[m][0] for m in mem], axis=0)
        ys = cache[mem[0]][1]
        base_vals[nm] = macro(ys, ps)
        print(f"  {nm:<34} {base_vals[nm]:.6f}")

    # 3b. 把 base 换进第 3 位
    print("\n  -- 替换第 3 成员为 base --")
    worst = {}
    for t in TARGETS:
        if t not in cache:
            continue
        for nm, mem in structs.items():
            if not all(m in cache for m in mem[:2]):
                continue
            ps = np.mean([cache[mem[0]][0], cache[mem[1]][0], cache[t][0]], axis=0)
            ys = cache[mem[0]][1]
            v = macro(ys, ps)
            d = v - base_vals.get(nm, np.nan)
            print(f"  {mem[0][:14]}+{mem[1][:14]}+{t:<22} {v:.6f}  ({d:+.6f})")
            worst[t] = max(worst.get(t, -9), v)

    # 3c. base 当第 4 成员
    print("\n  -- base 作第 4 成员（加到 #17）--")
    for t in TARGETS:
        if t not in cache:
            continue
        mem = structs["#17  v7+v72+fixres_v31_512"]
        if not all(m in cache for m in mem):
            continue
        ps = np.mean([cache[m][0] for m in mem] + [cache[t][0]], axis=0)
        ys = cache[mem[0]][1]
        print(f"  #17+{t:<24} {macro(ys, ps):.6f}  ({macro(ys, ps)-base_vals['#17  v7+v72+fixres_v31_512']:+.6f})")

    print("\n=== 4. 判决线 ===")
    print("  门槛：0.78 线上 → 本地 0.817237（gap 均值 0.037237）")
    print("  历史融合最高 #22 = 0.815731")


if __name__ == "__main__":
    main()
