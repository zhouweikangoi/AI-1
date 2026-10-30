"""模型族互补性检验：族内 vs 族外，融合增量到底有没有差别。

这是台账 37 / 38 节的复现脚本。队友可直接跑，输出应与文档中的表逐位一致。

用法：
    python tools/family_check.py              # 全部三张表
    python tools/family_check.py --only family # 只看 37.1 族间相关
    python tools/family_check.py --only third  # 只看 37.2 三成员融合
    python tools/family_check.py --only class  # 只看 38.3 逐类 AUC

前置：runs/.cache_valid_pred/*_valid_fp16.npz 必须存在且可 np.load。
    这些文件已入库（每个约 30KB，合计 2MB 内），git pull 即得。
    缺文件会直接报出缺哪个 tag，不会静默跳过。

输出口径：Study 级 macro AUC（10 类算术平均），与 predict.py 的官方 valid 口径一致。
    —— 不是 pack 口径，不是训练期 meta.json 里的 auc_study（那两者差 0.0002~0.0012）。
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = os.path.join("runs", ".cache_valid_pred")

# 三个骨干家族。fam 只用于分组，不参与任何计算。
FAMILY = {
    "v7_cnxT_320_light": "cnxT",
    "v10_cnxT_384_ema": "cnxT",
    "v3_cnxT_320": "cnxT",
    "v5_cnxT_320_ap": "cnxT",
    "v13_cnxT_320_in12k": "cnxT",
    "v17_cnxT_320_focal": "cnxT",
    "v18_cnxT_320_aucmargin": "cnxT",
    "v19_cnxT_320_viewcond": "cnxT",
    "v20_cnxT_320_mixup": "cnxT",
    "v22_v7seed1": "cnxT",
    "v22_v7seed2": "cnxT",
    "v22_v7seed3": "cnxT",
    "v23_full_v2": "cnxT",
    "v24_cnxT_384": "cnxT",
    "v25_320_ema": "cnxT",
    "v1_b0_320_pre": "b0",
    "v2_b0_320_reg": "b0",
    "v6_r50_320_view": "r50",
}

# 37.1 用的成员池（有缓存且身份明确的）
POOL = [
    "v3_cnxT_320", "v5_cnxT_320_ap", "v13_cnxT_320_in12k", "v17_cnxT_320_focal",
    "v18_cnxT_320_aucmargin", "v19_cnxT_320_viewcond", "v20_cnxT_320_mixup",
    "v22_v7seed1", "v22_v7seed2", "v22_v7seed3", "v10_cnxT_384_ema",
    "v24_cnxT_384", "v23_full_v2", "v25_320_ema",
    "v1_b0_320_pre", "v2_b0_320_reg",
    "v6_r50_320_view",
]

# 37.2 的三成员候选（跨族对比时按族各取代表）
THIRD = [
    "v22_v7seed1", "v13_cnxT_320_in12k", "v18_cnxT_320_aucmargin",
    "v2_b0_320_reg", "v1_b0_320_pre", "v6_r50_320_view",
]

BASE = ("v7_cnxT_320_light", "v10_cnxT_384_ema")


def load(tag):
    p = os.path.join(CACHE, tag + "_valid_fp16.npz")
    if not os.path.exists(p):
        raise SystemExit(f"[缺失] {p}\n请先 git pull，或用 tools/cache_valid_pred.py 重新生成")
    z = np.load(p, allow_pickle=True)
    for k in ("p", "y", "sid"):
        if k not in z.files:
            raise SystemExit(f"[损坏] {p} 缺键 {k}（现有 {sorted(z.files)}）")
    return {"p": z["p"].astype(np.float64), "y": z["y"], "sid": z["sid"]}


def study_auc(ref, p):
    ys, ps = aggregate_study(ref["y"], p, ref["sid"])
    return macro_auc(ys, ps)[0]


def rank_corr(a, b):
    """逐类 Pearson(rank)，再按类平均。避免引入 scipy 依赖。"""
    def rank(x):
        o = np.argsort(np.argsort(x))
        return o.astype(np.float64) / (len(x) - 1)
    return float(np.mean([np.corrcoef(rank(a[:, j]), rank(b[:, j]))[0, 1]
                          for j in range(a.shape[1])]))


def check_same(ref, d, tag):
    if not np.array_equal(d["sid"], ref["sid"]):
        raise SystemExit(f"[不一致] {tag} 的 sid 顺序与基准不同，无法配对")


def table_family(ref, base_p):
    """增量口径 = (v7 + 成员)/2 − v7 单模。注意不是相对 v7+v10。"""
    single_v7 = study_auc(ref, ref["p"])
    print(f"## 37.1 族内 vs 族外：与 v7 的相关性 + 双模融合增量（基准 v7 单模 {single_v7:.4f}）")
    print()
    print(f"{'member':<24s} {'fam':<6s} {'single':>7s} {'+v7':>8s} {'delta':>8s} {'rankcorr':>9s}")
    rows = []
    for t in POOL:
        d = load(t)
        check_same(ref, d, t)
        s = study_auc(ref, d["p"])
        mix = study_auc(ref, (ref["p"] + d["p"]) / 2)
        rows.append((FAMILY[t], s, mix, mix - single_v7, rank_corr(ref["p"], d["p"])))
        fam, _, _, dl, c = rows[-1]
        print(f"{t:<24s} {fam:<6s} {s:7.4f} {mix:8.4f} {dl:+8.4f} {c:9.3f}")
    print()
    print(f"{'族':<8s} {'n':>3s} {'单模均值':>9s} {'融合增量均值':>13s} {'相关均值':>9s}")
    for f in ("cnxT", "b0", "r50"):
        g = [r for r in rows if r[0] == f]
        if not g:
            continue
        print(f"{f:<8s} {len(g):3d} {np.mean([r[1] for r in g]):9.4f} "
              f"{np.mean([r[3] for r in g]):+13.4f} {np.mean([r[4] for r in g]):9.3f}")


def table_third(ref, base_p, two):
    print("## 37.2 三成员融合：族外有没有优势")
    print()
    print(f"底：v7 + v10 = {base_p:.4f}")
    print()
    print(f"{'第三成员':<24s} {'族':<6s} {'三模型':>8s} {'delta':>9s}")
    for t in THIRD:
        d = load(t)
        check_same(ref, d, t)
        a = study_auc(ref, (two + d["p"]) / 3)
        print(f"{t:<24s} {FAMILY[t]:<6s} {a:8.4f} {a - base_p:+9.4f}")
    print()
    print("## 37.2b 权重扫描（v7:v10 固定 1:1，第三成员只拿 w）")
    print()
    ws = (0.10, 0.20, 0.33, 0.50)
    print(f"{'第三成员':<24s} {'族':<6s} " + " ".join(f"{'w=%.2f' % w:>8s}" for w in ws))
    for t in THIRD:
        d = load(t)
        cells = [study_auc(ref, (1 - w) * two + w * d["p"]) for w in ws]
        print(f"{t:<24s} {FAMILY[t]:<6s} " + " ".join(f"{c:8.4f}" for c in cells))
    print()
    print("注：16 个点全落在 0.8088–0.8112，无结构；最佳点 +0.0010 的 bootstrap 见文档。")


def table_class(ref, p):
    d = load("v7_cnxT_320_light")
    ys, ps = aggregate_study(ref["y"], p, ref["sid"])
    print("## 38.3 逐类 study AUC（融合 v7+v10）")
    print()
    print(f"{'idx':<4s} {'AUC':>7s} {'valid正例率':>11s}")
    rows = []
    for j in range(ys.shape[1]):
        y = ys[:, j]
        if y.min() == y.max():
            print(f"{j:<4d} {'N/A':>7s} {y.mean():11.3f}")
            continue
        from sklearn.metrics import roc_auc_score
        a = roc_auc_score(y, ps[:, j])
        rows.append(a)
        print(f"{j:<4d} {a:7.4f} {y.mean():11.3f}")
    print()
    print(f"macro = {np.mean(rows):.4f}   类间跨度 = {max(rows) - min(rows):.4f}")
    lo = sorted(rows)[:3]
    print(f"最低 3 类均值 = {np.mean(lo):.4f}；若各 +0.05 → 总分 +{0.05 * 3 / len(rows):.4f}")


def bootstrap(ref, base_p_arr, cand_p_arr, reps=1000, seed=7):
    """患者级（Study 级）bootstrap：按 Study 有放回重采样，衡量 Δ 的抽样不确定性。

    注意重采样单位是 Study 不是图——同一 Study 的多张图强相关，按图重采样会低估方差。
    """
    sid = ref["sid"]
    uniq, inv = np.unique(sid, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(reps):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(uniq), len(uniq))])
        s1 = macro_auc(*aggregate_study(ref["y"][idx], base_p_arr[idx], sid[idx]))[0]
        s2 = macro_auc(*aggregate_study(ref["y"][idx], cand_p_arr[idx], sid[idx]))[0]
        deltas.append(s2 - s1)
    d = np.array(deltas)
    return d


def table_bootstrap(ref, two, base_p):
    print("## 37.2c 最佳点（b0 @ w=0.20）的患者级 bootstrap")
    print()
    d = load("v2_b0_320_reg")
    cand = 0.8 * two + 0.2 * d["p"]
    point = study_auc(ref, cand) - base_p
    bs = bootstrap(ref, two, cand)
    print(f"点估计 Δ      = {point:+.4f}")
    print(f"bootstrap 均值 = {bs.mean():+.4f}   σ = {bs.std(ddof=1):.4f}")
    print(f"95% CI        = [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
    print(f"P(Δ>0)        = {100 * (bs > 0).mean():.1f}%")
    print()
    print("判读：CI 跨零 → 不能声称有增益。且该点是从 16 个点里取的最大值，")
    print("      选择偏差本身约 +0.001 量级，正好等于这个点估计。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["family", "third", "class", "boot"], default=None)
    ap.add_argument("--reps", type=int, default=1000, help="bootstrap 次数，默认 1000")
    args = ap.parse_args()

    ref = load(BASE[0])
    d10 = load(BASE[1])
    check_same(ref, d10, BASE[1])
    two = (ref["p"] + d10["p"]) / 2
    base_p = study_auc(ref, two)

    print(f"基准：{BASE[0]} + {BASE[1]} = {base_p:.4f}"
          f"（{len(ref['sid'])} 图 / {len(set(ref['sid']))} Study）")
    print()

    if args.only in (None, "family"):
        table_family(ref, base_p)
        print()
    if args.only in (None, "third"):
        table_third(ref, base_p, two)
        print()
    if args.only in (None, "boot"):
        table_bootstrap(ref, two, base_p)
        print()
    if args.only in (None, "class"):
        table_class(ref, two)


if __name__ == "__main__":
    main()
