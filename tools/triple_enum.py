#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""三成员全枚举 + 5 折交叉验证的选择偏差检验（只读缓存）。

为什么做这个
------------
`120`／`129` 封的都是「**加**第 4 成员」和「**加权**」，`65` 只在 40 个成员上
全枚举过（封顶 0.8122）。但 **111+ 个缓存里「三成员选哪三个」这个空间
（C(n,3)）从未全枚举**，而它恰好是本项目唯一没被选择偏差检验过的位置：
结构不变（仍是 3 成员等权），按 #18/#19 的结论 gap 应当保持在 3 成员水平 0.036857。

设计（关键是第 3 步）
--------------------
1. 加载所有合法 valid 缓存（1422×10，排除融合/校准产物），算单模 macro。
2. 过滤单模 < --floor 的成员（弱成员进池只稀释，`54` 已证），在剩下的成员上
   **全枚举三成员**，得到 valid 上的 argmax。
3. ★ **5 折 CV**：Study 随机分 5 折，4 折上选 argmax、留 1 折评，轮换。
   同一流程再跑一遍「固定 #17 不选」。两者 OOF 均值之差 =
   **换成员的真实可迁移增益**（选 max 的那部分虚高被折外评估剥掉）。
4. top-K 候选做 Study 级 bootstrap，输出 95% CI。
"""
import argparse
import glob
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "code"))
CACHE = os.path.join(HERE, "runs", ".cache_valid_pred")

EXCLUDE_PREFIX = ("fuse", "ref_", "path_", "calib")
BASE_MEMBERS = ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]


def fast_auc(y, s):
    """Mann-Whitney AUC（scipy rankdata，C 实现，比手写 ties 循环快一个量级）。"""
    from scipy.stats import rankdata

    n = len(y)
    pos = y == 1
    npos = int(pos.sum())
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(s, method="average")
    return (r[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def macro_auc(y, s):
    a = [fast_auc(y[:, k], s[:, k]) for k in range(y.shape[1])]
    a = [v for v in a if not np.isnan(v)]
    return float(np.mean(a)) if a else np.nan, a


def load_all():
    out = {}
    for p in sorted(glob.glob(os.path.join(CACHE, "*_valid_fp16.npz"))):
        name = os.path.basename(p)[: -len("_valid_fp16.npz")]
        if name.startswith(EXCLUDE_PREFIX) or "BAD" in name:
            continue
        z = np.load(p, allow_pickle=True)
        if "p" not in z or z["p"].shape != (1422, 10):
            continue
        p_, y_, sid = z["p"].astype(np.float64), z["y"].astype(np.int32), z["sid"]
        cols = [f"p{k}" for k in range(10)]
        df = pd.DataFrame(p_, columns=cols)
        df["sid"], df["yi"] = sid, range(len(sid))
        g = df.groupby("sid", sort=False)
        out[name] = (g[cols].mean().to_numpy(), y_[g["yi"].first().to_numpy()])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", type=float, default=0.790,
                    help="单模 macro 下限，低于此不进枚举")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--cv-cand", type=int, default=0,
                    help="CV 阶段候选集大小（0=每次在训练折上重跑全枚举，慢但严谨；"
                         ">0 时只拿全 valid 上的前 N 名进 CV，会低估选择偏差）")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    data = load_all()
    Y = None
    for n, (p, y) in data.items():
        if Y is None:
            Y = y
        elif not (y == Y).all():
            raise SystemExit(f"label mismatch: {n}")
    singles = {n: macro_auc(Y, p)[0] for n, (p, y) in data.items()}
    s = pd.Series(singles).sort_values(ascending=False)
    print(f"缓存 {len(data)} 个（1422 图 / 859 Study），单模 macro 前 20：")
    print(s.head(20).to_string(float_format=lambda v: f"{v:.6f}"))

    keep = [n for n in s.index if s[n] >= a.floor]
    for b in BASE_MEMBERS:          # 基线成员必须在内，否则算不出 Δ
        if b in singles and b not in keep:
            keep.append(b)
            print(f"  (force-keep baseline member {b} @ {singles[b]:.6f})")
    print(f"\n单模 ≥ {a.floor} 的成员 {len(keep)} 个 → 三成员组合 "
          f"{len(keep)*(len(keep)-1)*(len(keep)-2)//6}")

    M = np.stack([data[n][0] for n in keep])  # (m, study, class)
    combos = list(itertools.combinations(range(len(keep)), 3))
    print(f"枚举 {len(combos)} 组 ...")

    def score_all(idx_rows, member_idx=None):
        """在给定 Study 行子集上，算所有组合的 macro。"""
        yy = Y[idx_rows]
        out = np.empty(len(combos))
        for c, tri in enumerate(combos):
            P = M[list(tri)][:, idx_rows].mean(0)
            out[c] = macro_auc(yy, P)[0]
        return out

    rows_all = np.arange(len(Y))
    full = score_all(rows_all)
    order = np.argsort(-full)[: a.topk]
    base_tri = tuple(sorted(keep.index(n) for n in BASE_MEMBERS))
    base_full = full[combos.index(base_tri)] if base_tri in combos else np.nan

    print(f"\n=== 全 valid 上的 argmax ===")
    print(f"#17 基线 {base_full:.6f}")
    for r in order:
        tri = combos[r]
        print(f"  {full[r]:.6f} ({full[r]-base_full:+.6f})  "
              + " + ".join(keep[i] for i in tri))

    # ---- 5 折 CV ----
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(Y))
    folds = np.array_split(perm, a.folds)
    cand = np.arange(len(combos))
    if a.cv_cand:
        cand = np.argsort(-full)[: a.cv_cand]
        print(f"\nCV 候选集 = 全 valid 前 {len(cand)} 名")
    oof_sel, oof_base = [], []
    for f in range(a.folds):
        tr = np.concatenate([folds[j] for j in range(a.folds) if j != f])
        te = folds[f]
        if a.cv_cand:
            yy = Y[tr]
            sc = np.array([macro_auc(yy, M[list(combos[c])][:, tr].mean(0))[0]
                           for c in cand])
            best = int(cand[int(np.argmax(sc))])
        else:
            best = int(np.argmax(score_all(tr)))
        P = M[list(combos[best])][:, te].mean(0)
        oof_sel.append(macro_auc(Y[te], P)[0])
        Pb = M[list(base_tri)][:, te].mean(0)
        oof_base.append(macro_auc(Y[te], Pb)[0])
    d = np.array(oof_sel) - np.array(oof_base)
    print(f"\n=== {a.folds} 折 CV（4 折选 → 1 折评）===")
    print(f"  选择式 OOF {np.mean(oof_sel):.6f} ｜ 固定 #17 OOF {np.mean(oof_base):.6f}")
    print(f"  差值 {d.mean():+.6f} ｜ 折间 SD {d.std(ddof=1):.6f} ｜ "
          f"各折 {np.round(d, 6)}")
    print(f"  全 valid 上 argmax 的虚高 = {full[order[0]] - np.mean(oof_sel):+.6f}")

    # ---- bootstrap top 候选 ----
    print(f"\n=== Study 级 bootstrap（{a.boot} 次）+ 最优组合 ===")
    best = int(order[0])
    P_best = M[list(combos[best])].mean(0)
    Pb = M[list(base_tri)].mean(0)
    idx = rng.integers(0, len(Y), size=(a.boot, len(Y)))
    bs = []
    for b in range(a.boot):
        ii = idx[b]
        bs.append(macro_auc(Y[ii], P_best[ii])[0] - macro_auc(Y[ii], Pb[ii])[0])
    bs = np.array(bs)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"  Δ = {bs.mean():+.6f}  95% CI [{lo:+.6f}, {hi:+.6f}]  "
          f"P(Δ>0) = {(bs > 0).mean():.3f}")


if __name__ == "__main__":
    main()
