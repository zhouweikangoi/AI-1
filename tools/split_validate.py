"""选择偏差量化：在 valid 的一半上挑最优融合组合，到另一半上复测。

动机
----
σ_seed = 0.0053（4 个同配置 seed 实测），而我们一直从 560 组（2/3 模型）里
挑 study AUC 最高的那个当"最优方案"。从 N 组里取最大值，本身就带
多重比较偏差 —— 挑出来的 +0.001 很可能是噪声。

本脚本用患者级折半重复，量出"挑选动作"的过拟合幅度：
  在 A 半选最优组合 → 记 A 半分数；到 B 半复测 → 看掉多少。
下跌幅度就是选择偏差的无偏估计。

用法：python tools/split_validate.py [--reps 30] [--k 3]
"""
import sys, os, itertools, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rank_combos import load_all, CACHE           # noqa: E402


def fast_auc(y, p):
    """秩和公式（含 ties 平均秩），比 sklearn 快一个数量级"""
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def macro_auc(Y, P):
    v = [fast_auc(Y[:, k], P[:, k]) for k in range(Y.shape[1])]
    v = [x for x in v if not np.isnan(x)]
    return float(np.mean(v)) if v else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--k", type=int, default=3, help="组合大小（2=二模型，3=三模型）")
    ap.add_argument("--topn", type=int, default=30, help="只在全量 TopN 组合里做挑选，控制多重比较")
    args = ap.parse_args()

    import csv, collections
    order, Y, P = load_all()
    rows = list(csv.DictReader(open(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data/raw/cxr_first/valid.csv"), encoding="utf-8")))
    sub_of = {}
    for r in rows:
        sub_of[r["Study_id"]] = r["Subject_id"]
    subs = np.array([sub_of[s] for s in order])

    names = sorted(P)
    combos = list(itertools.combinations(names, args.k))
    full = [(macro_auc(Y, np.mean([P[c] for c in cb], axis=0)), cb) for cb in combos]
    full.sort(reverse=True)
    pool = [c for _, c in full[:args.topn]]

    print(f"模型 {len(names)} / 组合 {len(combos)}（k={args.k}）/ 挑选池 Top{args.topn}")
    print(f"全量最优: {full[0][0]:.4f}  {' + '.join(full[0][1])}\n")

    pats = sorted(set(subs))
    rng = np.random.default_rng(0)
    a_sel, b_of_sel, b_of_full = [], [], []
    win_full = collections.Counter()
    for _ in range(args.reps):
        rng.shuffle(pats)
        ha = set(pats[: len(pats) // 2])
        ma = np.array([s in ha for s in subs])
        mb = ~ma

        best_a, best_c = -1, None
        for c in pool:
            s = macro_auc(Y[ma], np.mean([P[x][ma] for x in c], axis=0))
            if s > best_a:
                best_a, best_c = s, c
        a_sel.append(best_a)
        b_of_sel.append(macro_auc(Y[mb], np.mean([P[x][mb] for x in c], axis=0)))
        # 对照：固定用全量选出的那个组合
        b_of_full.append(macro_auc(Y[mb], np.mean([P[x][mb] for x in full[0][1]], axis=0)))
        win_full[best_c] += 1

    a_sel = np.array(a_sel); b_of_sel = np.array(b_of_sel); b_of_full = np.array(b_of_full)
    print(f"{args.reps} 次患者级折半（A 半 {len(ha)} 患者量级）")
    print(f"  A 半选中组合的平均分      : {a_sel.mean():.4f}")
    print(f"  同一组合在 B 半的平均分    : {b_of_sel.mean():.4f}")
    print(f"  → 选择偏差（下跌）        : {a_sel.mean()-b_of_sel.mean():+.4f}")
    print(f"  固定用全量最优组合在 B 半  : {b_of_full.mean():.4f}")
    print(f"  → 动态挑 vs 固定挑         : {b_of_sel.mean()-b_of_full.mean():+.4f}")
    print("\nA 半选中次数最多的组合：")
    for c, n in win_full.most_common(5):
        print(f"  {n:3d}/{args.reps}  {' + '.join(c)}")


if __name__ == "__main__":
    main()
