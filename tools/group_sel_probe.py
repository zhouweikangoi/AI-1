#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""体位分层选择探针（**只读 valid，绝不读 test 任何字段**）。

为什么做这个
------------
`135` 测出：AP 体位组是瓶颈（valid 上纯 AP 组 Study-AUC 0.7447，非 AP 0.8713），
而 test 的纯 AP 占比 59.3% > valid 51.5%。此前想「按 test 体位构成加权重排成员」
——**违规**（规则第 5 条：测试集不得用于 checkpoint 选择或任何参数拟合）。

合规的替代：**只按 valid 自身的体位分层**来定义选择判据。判据的输入只有
valid 的图像标签与官方体位元数据，不含 test 任何统计量。这是公平性文献里的
worst-group / group-balanced 标准做法（`Pereira 2024` 的 TPR disparity 同源思路）。

四种判据（全部只用 valid）
--------------------------
- all     : 标准 macro AUC（现状，#17 用的就是它）
- grpmean : {纯 AP 组, 非纯 AP 组} 两个 macro AUC 的等权均值
- grpmin  : 两组的较小值（worst-group）
- ap      : 只看纯 AP 组

要回答三个问题
--------------
Q1 换判据会不会换成员？（117 个成员在四种判据下的排名相关）
Q2 按新判据全枚举 C(n,3)，argmax 是谁、标准口径下它多少分？
Q3 ★ 5 折 CV：新判据在折外是否真有信号，还是又一次在选择噪声？
   （判据：折外 Δ > 0 且显著优于「固定 #17」才算真）
"""
import argparse
import glob
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "code"))

import triple_enum as T  # noqa: E402
from triple_enum import fast_auc, macro_auc  # noqa: E402


def load_groups():
    """返回 (studies_order, is_ap) —— 与 triple_enum.load_all 的 Study 顺序对齐。"""
    cand = sorted(glob.glob(os.path.join(T.CACHE, "*_valid_fp16.npz")))
    z = np.load(cand[0], allow_pickle=True)
    order = [str(x) for x in pd.unique(z["sid"])]

    dv = pd.read_csv(os.path.join(HERE, "data/raw/cxr_first/valid.csv"))
    dv["ViewPosition"] = dv.ViewPosition.fillna("NaN")
    vset = dv.groupby("Study_id").ViewPosition.apply(lambda s: "+".join(sorted(set(s))))
    grp = np.array([vset.get(k, "OTHER") for k in order])
    is_ap = grp == "AP"
    return order, is_ap, grp


def crit_scores(Y, P, is_ap):
    """四个判据，全部只用 valid。"""
    a_all = macro_auc(Y, P)[0]
    a_ap = macro_auc(Y[is_ap], P[is_ap])[0]
    a_na = macro_auc(Y[~is_ap], P[~is_ap])[0]
    return {
        "all": a_all,
        "grpmean": 0.5 * (a_ap + a_na),
        "grpmin": min(a_ap, a_na),
        "ap": a_ap,
        "nonap": a_na,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", type=float, default=0.785)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crit", default="grpmean", choices=["grpmean", "grpmin", "ap"])
    ap.add_argument("--no-enum", action="store_true", help="跳过 26 万组合全枚举")
    ap.add_argument("--cv-pool", type=int, default=12,
                    help="CV 用的成员池：四种判据各取前 N 名的并集（全枚举做 CV 太慢）")
    a = ap.parse_args()

    order, is_ap, grp = load_groups()
    data = T.load_all()
    Y = list(data.values())[0][1]
    assert len(is_ap) == len(Y), f"group {len(is_ap)} vs Y {len(Y)}"

    print(f"valid Study {len(Y)}  纯AP {int(is_ap.sum())} ({is_ap.mean()*100:.1f}%)  "
          f"非纯AP {int((~is_ap).sum())}")
    print(f"缓存成员 {len(data)}")

    # ---------- Q1 成员级：四种判据下的排名 ----------
    rows = []
    for n, (P, y) in data.items():
        rows.append({"run": n, **crit_scores(Y, P, is_ap)})
    df = pd.DataFrame(rows).set_index("run")
    df = df[df["all"] >= a.floor].sort_values("all", ascending=False)
    print(f"\n单模 >= {a.floor} 的成员 {len(df)} 个")
    print("\n=== 四种判据的成员级 Spearman 相关 ===")
    cc = df[["all", "grpmean", "grpmin", "ap"]].corr(method="spearman")
    print(cc.to_string(float_format=lambda v: f"{v:.4f}"))

    print("\n=== 单模前 10（按 all）===")
    print(df.head(10)[["all", "ap", "nonap", "grpmean", "grpmin"]]
          .to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n=== 按 ap 判据前 10 ===")
    print(df.sort_values("ap", ascending=False).head(10)[["all", "ap", "nonap"]]
          .to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n=== 按 grpmean 前 10 ===")
    print(df.sort_values("grpmean", ascending=False).head(10)[["all", "ap", "nonap", "grpmean"]]
          .to_string(float_format=lambda v: f"{v:.4f}"))

    # ---------- 基准三成员 ----------
    base = [m for m in T.BASE_MEMBERS if m in data]
    Pb = np.mean([data[m][0] for m in base], axis=0)
    print(f"\n=== 基准 #17（{base}）===")
    print({k: round(v, 6) for k, v in crit_scores(Y, Pb, is_ap).items()})

    names = list(df.index)
    M = np.stack([data[n][0] for n in names])
    combos = np.array(list(itertools.combinations(range(len(names)), 3)))
    print(f"\n组合数 C({len(names)},3) = {len(combos)}")

    def score(Msub, combos_sub, rows_idx, key):
        yy = Y[rows_idx]
        apm = is_ap[rows_idx]
        idx_ap = np.where(apm)[0]
        idx_na = np.where(~apm)[0]
        out = np.empty(len(combos_sub))
        for c, tri in enumerate(combos_sub):
            P = Msub[list(tri)][:, rows_idx].mean(0)
            if key == "all":
                out[c] = macro_auc(yy, P)[0]
            else:
                v1 = macro_auc(yy[idx_ap], P[idx_ap])[0]
                v2 = macro_auc(yy[idx_na], P[idx_na])[0]
                out[c] = 0.5 * (v1 + v2) if key == "grpmean" else (
                    min(v1, v2) if key == "grpmin" else v1)
        return out

    allrows = np.arange(len(Y))
    # ---------- Q2 全枚举 ----------
    if not a.no_enum:
        print(f"\n=== Q2 按 {a.crit} 全枚举 ===", flush=True)
        s_all = score(M, combos, allrows, "all")
        s_new = score(M, combos, allrows, a.crit)
        k = int(np.argmax(s_new))
        ka = int(np.argmax(s_all))
        print(f"argmax({a.crit}) = {[names[i] for i in combos[k]]}")
        print(f"  该组合 {a.crit} = {s_new[k]:.6f} / all = {s_all[k]:.6f}")
        print(f"  all 判据的 argmax 在 {a.crit} 下排第 "
              f"{int((s_new > s_new[ka]).sum()) + 1} 位 "
              f"（all={s_all[ka]:.6f} / {a.crit}={s_new[ka]:.6f}）")
        order_new = np.argsort(-s_new)
        print(f"\n  {a.crit} 前 {a.topk}：")
        for r, i in enumerate(order_new[: a.topk], 1):
            print(f"   {r:2d}. {a.crit}={s_new[i]:.6f}  all={s_all[i]:.6f}  "
                  + " + ".join(names[j][:26] for j in combos[i]))
        np.save(os.path.join(HERE, "runs", f"_group_sel_{a.crit}.npy"),
                np.stack([s_new, s_all]))

    # ---------- Q3 5 折 CV（受限成员池，否则 10 次全枚举太慢）----------
    pool = set()
    for kk in ("all", "grpmean", "grpmin", "ap"):
        pool |= set(df.sort_values(kk, ascending=False).head(a.cv_pool).index)
    pool = sorted(pool)
    pos = {n: i for i, n in enumerate(names)}
    pool_i = [pos[n] for n in pool if n in pos]
    Mn = M[pool_i]
    combos_cv = np.array(list(itertools.combinations(range(len(pool_i)), 3)))
    print(f"\n=== Q3 5 折 CV（判据 {a.crit}）===")
    print(f"成员池 {len(pool_i)} 个 → C = {len(combos_cv)} 种组合", flush=True)

    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(Y))
    folds = np.array_split(perm, a.folds)
    oof_new, oof_all, oof_base = [], [], []
    for f in range(a.folds):
        tr = np.concatenate([folds[j] for j in range(a.folds) if j != f])
        te = folds[f]
        i_new = int(np.argmax(score(Mn, combos_cv, tr, a.crit)))
        i_all = int(np.argmax(score(Mn, combos_cv, tr, "all")))
        Pn = Mn[list(combos_cv[i_new])][:, te].mean(0)
        Pa = Mn[list(combos_cv[i_all])][:, te].mean(0)
        oof_new.append(macro_auc(Y[te], Pn)[0])
        oof_all.append(macro_auc(Y[te], Pa)[0])
        oof_base.append(macro_auc(Y[te], Pb[te])[0])
        print(f"  折{f}: {a.crit}选 → 折外 all={oof_new[-1]:.6f} | "
              f"all选 → {oof_all[-1]:.6f} | 固定#17 → {oof_base[-1]:.6f}", flush=True)

    m_new, m_all, m_b = np.mean(oof_new), np.mean(oof_all), np.mean(oof_base)
    sd = np.std(oof_base, ddof=1)
    print(f"\n  OOF 均值：{a.crit}选 {m_new:.6f} / all选 {m_all:.6f} / 固定#17 {m_b:.6f}")
    print(f"  Δ({a.crit}选 − 固定#17) = {m_new - m_b:+.6f}   （折间 SD {sd:.6f}）")
    print(f"  Δ({a.crit}选 − all选)   = {m_new - m_all:+.6f}")
    print(f"  Δ/σ = {(m_new - m_b) / sd:+.3f}")


if __name__ == "__main__":
    main()
