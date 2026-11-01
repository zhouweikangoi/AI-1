"""AP 内部可挖空间的天花板探测（零 GPU）

问题：图级 AP macro 0.7543、PA 0.8586，差 0.104。这 0.104 里有多少是模型没抓到的信号，
有多少是 AP 投照下标签与图像对应关系本身的噪声（挖不到）？

判据：融合是现有最强的信号提取手段（8 种子 +0.0041 已被线上证实）。如果**把全部可用成员
融合后 AP 内仍上不去**，说明 AP 内的信号已被现有表征榨干，加大模型容量/更多训练都无用；
如果融合后 AP 内明显上升而 PA 内饱和，说明 AP 还有可挖空间，值得单独投算力。

⚠️ 本脚本只在 valid 上做诊断，不选 checkpoint、不拟合任何参数，不产生提交依据。
   "最好 3 成员"一栏是**乐观上界**（在 valid 上挑最优组合会虚高），只用来估计天花板量级。
"""
import itertools
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))

from data import CLASS_NAMES, study_views  # noqa: E402
from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = os.path.join(ROOT, "runs", ".cache_valid_pred")

SEEDS8 = ["v7_cnxT_320_light", "v22_v7seed1", "v22_v7seed2", "v22_v7seed3",
          "v22_v7seed4", "v22_v7seed5", "v22_v7seed6", "v22_v7seed7"]
HETERO = ["v10_cnxT_384_ema", "v24_cnxT_384", "v25b_320_ema", "v13_cnxT_320_in12k",
          "v17_cnxT_320_focal", "v1_b0_320_pre", "v6_r50_320_view"]
ALL = SEEDS8 + HETERO


def load(tag):
    p = os.path.join(CACHE, f"{tag}_valid_fp16.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    if not {"p", "y", "sid", "vp"} <= set(z.keys()):
        return None
    return {k: z[k] for k in ("p", "y", "sid", "vp")}


def pack(d, mask=None):
    y, p = d["y"], d["p"].astype(np.float64)
    sid, vp = d["sid"], d["vp"]
    if mask is not None:
        y, p, sid, vp = y[mask], p[mask], sid[mask], vp[mask]
    ys, ps = aggregate_study(y, p, sid)
    return ys, ps


def main():
    D = {}
    for t in ALL:
        d = load(t)
        if d is not None:
            D[t] = d
    print(f"可用成员 {len(D)}: {list(D)}\n")

    ref = D[SEEDS8[0]]
    img_view = np.array(["AP" if v == 1 else "PA" if v == 2 else "LATERAL" if v == 3
                         else "LL" if v == 4 else "NA" for v in ref["vp"]])
    m_ap, m_pa = img_view == "AP", img_view == "PA"
    print(f"图级 AP={m_ap.sum()}  PA={m_pa.sum()}\n")

    # 统一 Study 顺序（各缓存的 sid 顺序必须一致，否则平均无意义）
    base_ap = pack(ref, m_ap)
    base_pa = pack(ref, m_pa)

    def ens(tags, mask):
        """成员概率平均（Study 级）→ (y, p)"""
        ys0, ps0 = pack(D[tags[0]], mask)
        acc = np.zeros_like(ps0)
        for t in tags:
            y, p = pack(D[t], mask)
            assert np.array_equal(y, ys0), f"{t} 标签/顺序不一致"
            acc += p
        return ys0, acc / len(tags)

    # ---- 单模基线 ----
    print("=" * 76)
    print("单模基线（图级分组，Study 级聚合）")
    print("=" * 76)
    print(f"{'成员':<24}{'AP':>9}{'PA':>9}{'全局':>9}")
    for t in D:
        a_ap = macro_auc(*pack(D[t], m_ap))[0]
        a_pa = macro_auc(*pack(D[t], m_pa))[0]
        a_all = macro_auc(*pack(D[t]))[0]
        print(f"{t:<24}{a_ap:>9.4f}{a_pa:>9.4f}{a_all:>9.4f}")

    # ---- 集成天花板 ----
    print("\n" + "=" * 76)
    print("集成天花板（成员概率平均，不做任何挑选）")
    print("=" * 76)
    print(f"{'组合':<24}{'AP':>9}{'PA':>9}{'全局':>9}{'AP增益':>9}")
    ref_ap = macro_auc(*pack(D[SEEDS8[0]], m_ap))[0]
    ref_pa = macro_auc(*pack(D[SEEDS8[0]], m_pa))[0]
    for nm, tags in [("8 种子（同族）", [t for t in SEEDS8 if t in D]),
                     ("7 异构", [t for t in HETERO if t in D]),
                     ("15 全部", [t for t in D])]:
        a_ap = macro_auc(*ens(tags, m_ap))[0]
        a_pa = macro_auc(*ens(tags, m_pa))[0]
        a_all = macro_auc(*ens(tags, None))[0]
        print(f"{nm + f'({len(tags)})':<24}{a_ap:>9.4f}{a_pa:>9.4f}{a_all:>9.4f}{a_ap - ref_ap:>+9.4f}")

    # ---- 乐观上界：valid 上挑最优 3 成员（会虚高，只看量级）----
    print("\n" + "=" * 76)
    print("乐观上界：逐组枚举「3 成员平均」（在 valid 上挑最优 = 虚高，仅估量级）")
    print("=" * 76)
    tags = list(D)
    best_ap, best_pa = [], []
    for combo in itertools.combinations(tags, 3):
        a_ap = macro_auc(*ens(list(combo), m_ap))[0]
        a_pa = macro_auc(*ens(list(combo), m_pa))[0]
        best_ap.append((a_ap, combo))
        best_pa.append((a_pa, combo))
    best_ap.sort(reverse=True, key=lambda x: x[0])
    best_pa.sort(reverse=True, key=lambda x: x[0])
    print(f"  AP 内最优 3 成员：{best_ap[0][0]:.4f}  {best_ap[0][1]}")
    print(f"  PA 内最优 3 成员：{best_pa[0][0]:.4f}  {best_pa[0][1]}")
    print(f"  AP 内最优 vs 单模基线 {ref_ap:.4f} → 增益 {best_ap[0][0] - ref_ap:+.4f}")
    print(f"  PA 内最优 vs 单模基线 {ref_pa:.4f} → 增益 {best_pa[0][0] - ref_pa:+.4f}")
    ap_gains = np.array([a for a, _ in best_ap]) - ref_ap
    print(f"  全部 {len(ap_gains)} 个组合的 AP 增益：mean {ap_gains.mean():+.4f}  "
          f"p95 {np.percentile(ap_gains, 95):+.4f}  max {ap_gains.max():+.4f}")

    # ---- 关键：AP 的最优组合是不是就是 PA 的最优组合 ----
    print("\n  AP 最优组合里有没有 PA 最优组合的成员：",
          set(best_ap[0][1]) & set(best_pa[0][1]))

    # ---- AP 内逐类：集成后仍有哪几类上不去 ----
    print("\n" + "=" * 76)
    print("AP 内逐类：单模 vs 15 成员集成（看差距是「类」的还是「整体」的）")
    print("=" * 76)
    y_s, p_s = pack(D[SEEDS8[0]], m_ap)
    y_e, p_e = ens(list(D), m_ap)
    print(f"{'类别':<16}{'单模':>9}{'集成':>9}{'增益':>9}{'n+':>6}")
    for k, nm in enumerate(CLASS_NAMES):
        yt = y_s[:, k]
        if yt.min() == yt.max():
            print(f"{nm:<16}{'—':>9}{'—':>9}{'':>9}{int(yt.sum()):>6}")
            continue
        a1 = roc_auc_score(yt, p_s[:, k])
        a2 = roc_auc_score(yt, p_e[:, k])
        print(f"{nm:<16}{a1:>9.4f}{a2:>9.4f}{a2 - a1:>+9.4f}{int(yt.sum()):>6}")


if __name__ == "__main__":
    main()
