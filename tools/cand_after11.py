"""#11 出分后的候选枚举（2026-11-01 13:20）

已知线上点（单模）：
    #09 v7  (320 无EMA) 本地 0.8043 线上 0.7604 gap -0.0439
    #11 v24 (384 无EMA) 本地 0.7913 线上 0.7620 gap -0.0293
    #10 v10 (384 EMA)   本地 0.8018 线上 0.7677 gap -0.0341
    v25b(320 EMA)      本地 0.8025 线上 未知

融合 gap 的预估模型：成员 gap 的算术平均。
    校准证据：#03 = v7+v10，成员 gap 均值 -0.0390，实测 -0.0380（误差 0.001）
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from metrics import aggregate_study, macro_auc          # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"

ONLINE = {   # tag -> (本地, 线上, gap)
    "v7_cnxT_320_light": (0.8043, 0.7604, -0.0439),
    "v24_cnxT_384": (0.7913, 0.7620, -0.0293),
    "v10_cnxT_384_ema": (0.8018, 0.7677, -0.0341),
}
# v25b 无线上点 -> 做敏感性分析
V25B_LOCAL = 0.8025
V25B_GAP_CASES = {"EMA让gap变差同384": -0.0487, "gap保持不变": -0.0439, "EMA改善gap": -0.0350}


def load(tag):
    z = np.load(CACHE / f"{tag}_valid_fp16.npz", allow_pickle=True)
    p, y, sid = z["p"].astype(np.float64), z["y"], z["sid"]
    ys, ps = aggregate_study(y, p, sid)
    return ys, ps


def main():
    ys, _ = load("v7_cnxT_320_light")
    P = {t: load(t)[1] for t in ONLINE}
    P["v25b_320_ema"] = load("v25b_320_ema")[1]

    print("=" * 78)
    print("单模本地分（pack 通路重算，与线上口径的本地分是同一通路）")
    print("=" * 78)
    for t in P:
        print(f"  {t:22} {macro_auc(ys, P[t])[0]:.6f}")

    # 校准：v7+v10 的本地融合 vs 实测线上
    p0 = (P["v7_cnxT_320_light"] + P["v10_cnxT_384_ema"]) / 2
    a0 = macro_auc(ys, p0)[0]
    g_mean = (-0.0439 + -0.0341) / 2
    print(f"\n[校准] v7+v10 本地 {a0:.6f}  成员gap均值 {g_mean:+.4f}  "
          f"预测线上 {a0+g_mean:.4f}  实测 0.7722  → 误差 {0.7722-(a0+g_mean):+.4f}")

    print("\n" + "=" * 78)
    print("候选枚举（gap 预估 = 成员 gap 算术平均；v25b 三档敏感性）")
    print("=" * 78)

    def gap_of(tag, v25b_gap):
        if tag == "v25b_320_ema":
            return v25b_gap
        return ONLINE[tag][2]

    rows = []
    pool = ["v7_cnxT_320_light", "v24_cnxT_384", "v10_cnxT_384_ema", "v25b_320_ema"]
    for k in (1, 2, 3):
        for combo in itertools.combinations(pool, k):
            p = np.mean([P[t] for t in combo], axis=0)
            loc = macro_auc(ys, p)[0]
            for cname, v25bg in V25B_GAP_CASES.items():
                if "v25b_320_ema" in combo or k > 1:
                    pass
                g = np.mean([gap_of(t, v25bg) for t in combo])
                rows.append(dict(combo=combo, k=k, local=loc, gap=g,
                                 pred=loc + g, case=cname,
                                 has_v25b="v25b_320_ema" in combo))

    # 无 v25b 的组合只出现一次
    rows_nv = [r for r in rows if not r["has_v25b"]]
    rows_v = [r for r in rows if r["has_v25b"]]

    print("\n--- 不含 v25b（gap 全已知，预测可信）---")
    print(f"{'组合':<46}{'本地':>10}{'gap':>9}{'预测线上':>10}{'vs 0.7722':>11}")
    for r in sorted(rows_nv, key=lambda x: -x["pred"]):
        nm = " + ".join(t.replace("_cnxT_320_light", "").replace("_cnxT_384", "")
                        .replace("_cnxT_384_ema", "+ema").replace("_320_ema", "+ema")
                        for t in r["combo"])
        print(f"{nm:<46}{r['local']:>10.6f}{r['gap']:>+9.4f}{r['pred']:>10.4f}"
              f"{r['pred']-0.7722:>+11.4f}")

    print("\n--- 含 v25b（三种 gap 假设并列）---")
    print(f"{'组合':<34}{'本地':>9}{'假设':<20}{'gap':>8}{'预测':>9}{'vs0.7722':>10}")
    for r in sorted(rows_v, key=lambda x: (x["combo"], -x["pred"])):
        if r["pred"] < 0.760:
            continue
        nm = " + ".join(t.replace("_cnxT_320_light", "").replace("_cnxT_384", "")
                        .replace("_cnxT_384_ema", "+ema").replace("_320_ema", "+ema")
                        for t in r["combo"])
        print(f"{nm:<34}{r['local']:>9.6f}{r['case']:<20}{r['gap']:>+8.4f}"
              f"{r['pred']:>9.4f}{r['pred']-0.7722:>+10.4f}")


if __name__ == "__main__":
    main()
