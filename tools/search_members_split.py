"""成员组合搜索 —— 用「半集选、半集验」压住选择偏差。

为什么不能直接取 valid 最大值
------------------------------
2026-11-05：D5a 从 56 个三成员组合里选出 0.813429（预测 0.7767），线上实测 0.7763。
估值虚高 0.0004。若把候选池从 8 个扩到 90 个（C(90,3)≈11.7 万），
最大值的虚高会按 sqrt(2 ln N) 放大到 0.009 量级 —— 选出来的组合在线上必然回吐。

正确做法：把 859 个 Study 随机对半分，
  · A 半集：贪心选出 K 个成员（只用 A 的分数）
  · B 半集：评估这个组合 vs 基线的增益（B 的分数从未参与选择）
重复 R 次，看增益的均值与正号率。只有留出增益稳定为正，才值得开训练/提交通路。

用法
----
    python tools/search_members_split.py --k 3 --repeats 60
    python tools/search_members_split.py --k 4 --repeats 60
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = ROOT / "runs/.cache_valid_pred"

# 这些名字本身是「别人融合出来的产物」，放进池子里会循环自证
DERIVED_PREFIX = ("path_A", "path_B", "ref_", "fuse_", "soup", "calib_", "FIX_")
# fixres_* / @size 变体是同一权重的不同推理尺寸，属合法成员（不是别人的融合结果），保留

BASELINE = ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]


def load_pool():
    """返回 (成员 Study 级概率, Study 级标签, 跳过名单)。

    注意：aggregate_study 返回的是 Study 级 (Y, P)；标签必须取它的 Y，
    不能用 npz 里的图级 y —— 图级长度 1422，Study 级 859，混用会静默错位。
    """
    P, Y, S = {}, None, None
    skipped = []
    for f in sorted(CACHE.glob("*.npz")):
        name = f.stem.replace("_valid_fp16", "")
        if name.startswith(DERIVED_PREFIX):
            skipped.append(name)
            continue
        try:
            z = np.load(f, allow_pickle=True)
            p, y, sid = z["p"], z["y"], z["sid"]
        except Exception:
            skipped.append(name)
            continue
        if p.ndim != 2 or p.shape[1] != 10 or len(p) != 1422:
            skipped.append(name)
            continue
        Ys, Ps = aggregate_study(y, p, sid)
        if Y is None:
            Y, S = Ys, np.unique(sid)
        assert Ys.shape == Y.shape, name
        P[name] = Ps
    return P, Y, list(skipped)


def auc(y, p):
    return macro_auc(y, p)[0]


def greedy(P, names, y, idx, k, seed_set=()):
    """在给定索引集上贪心选 k 个成员（等权平均）。"""
    chosen = list(seed_set)
    acc = None
    for c in chosen:
        acc = P[c][idx] if acc is None else acc + P[c][idx]
    while len(chosen) < k:
        best, best_a = None, -1
        for n in names:
            if n in chosen:
                continue
            cand = P[n][idx] if acc is None else acc + P[n][idx]
            a = auc(y[idx], cand / (len(chosen) + 1))
            if a > best_a:
                best, best_a = n, a
        if best is None:
            break
        chosen.append(best)
        acc = P[best][idx] if acc is None else acc + P[best][idx]
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    P, Y, skipped = load_pool()
    n = len(Y)
    names = list(P.keys())
    print(f"[池] {len(names)} 个单模成员，{n} 个 Study；跳过 {len(skipped)} 个（派生/不一致）")

    base = [b for b in BASELINE if b in P]
    if len(base) != len(BASELINE):
        print(f"!!! 基线成员缺失: {set(BASELINE) - set(P)}")
        return
    Pbase = sum(P[b] for b in base) / len(base)

    rng = np.random.default_rng(a.seed)
    deltas, sel_sets = [], []
    for r in range(a.repeats):
        perm = rng.permutation(n)
        A, B = perm[: n // 2], perm[n // 2:]
        chosen = greedy(P, names, Y, A, a.k)
        pB = sum(P[c] for c in chosen) / len(chosen)
        d = auc(Y[B], pB[B]) - auc(Y[B], Pbase[B])
        deltas.append(d)
        sel_sets.append(tuple(chosen))
        print(f"  [{r+1:2d}/{a.repeats}] 选中 {'+'.join(chosen)}  "
              f"留出Δ={d:+.4f}", flush=True)

    d = np.array(deltas)
    print()
    print(f"=== K={a.k}  留出半集增益（{a.repeats} 次重抽，每次独立选）===")
    print(f"  均值 {d.mean():+.5f}   SE {d.std(ddof=1)/np.sqrt(len(d)):.5f}   "
          f"sd {d.std(ddof=1):.5f}")
    print(f"  正号 {(d>0).sum()}/{len(d)} = {(d>0).mean()*100:.0f}%   "
          f"95%CI [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}]")

    from collections import Counter
    cnt = Counter()
    for s in sel_sets:
        cnt.update(s)
    print("\n  成员被选中频次 TOP12：")
    for name, c in cnt.most_common(12):
        print(f"    {name:<44s} {c:3d}/{a.repeats}")
    print("\n  出现最多的完整组合：")
    for s, c in Counter(sel_sets).most_common(5):
        print(f"    {'+'.join(s):<70s} {c}")


if __name__ == "__main__":
    main()
