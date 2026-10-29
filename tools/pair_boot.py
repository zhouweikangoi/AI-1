#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""两个模型的配对 bootstrap：ΔAUC 的置信区间

为什么必须配对：两个模型在同一批 valid 图上评估，误差高度相关（同一批难样本都难）。
独立比较各自的 CI 会把共模噪声算进差值里，严重低估分辨率。
配对 bootstrap 在同一次重采样上同时算两个模型，只保留"模型间差异"的方差。

为什么不用 metrics.macro_auc：它逐类调 sklearn.roc_auc_score，3000 次重采样 ×
10 类 = 3 万次调用，直接超时。这里用秩和公式（Mann-Whitney U），纯 numpy，
快两个数量级，结果与 sklearn 逐位相同（见 verify_against_sklearn）。

用法
----
    python tools/pair_boot.py --a v7_cnxT_320_light --b v19_cnxT_320_viewcond
    python tools/pair_boot.py --a v2_b0_320_reg --b v7_cnxT_320_light --n 1000
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"


def fast_auc(y, p):
    """秩和公式算 Macro-AUC（跳过全 0/全 1 的类），与 sklearn 等价

    必须用平均秩处理并列值：概率相同的样本 sklearn 会给同一个（平均）秩，
    用 np.arange 直接编号会引入 ~1e-6 的偏差。
    """
    from scipy.stats import rankdata

    aucs = []
    for k in range(y.shape[1]):
        yt = y[:, k]
        n1 = float(yt.sum())
        n0 = float(len(yt) - n1)
        if n1 == 0 or n0 == 0:
            continue
        ranks = rankdata(p[:, k], method="average")
        aucs.append((ranks[yt == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    return float(np.mean(aucs)) if aucs else float("nan")


def load(tag):
    z = np.load(CACHE / f"{tag}_valid_fp16.npz", allow_pickle=True)
    return z["p"].astype(np.float32), z["y"].astype(np.float32), z["sid"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--split", default="valid")
    args = ap.parse_args()

    pa, ya, sid = load(args.a)
    pb, yb, _ = load(args.b)
    assert np.array_equal(ya, yb), "两个缓存的标签不一致，不是同一批样本"

    ya_s, pa_s = aggregate_study(ya, pa, sid)
    yb_s, pb_s = aggregate_study(yb, pb, sid)
    sid_stu = np.array(list(dict.fromkeys(sid)))

    df = pd.read_csv(ROOT / "data/raw/cxr_first" / f"{args.split}.csv",
                     encoding="utf-8-sig", dtype=str)
    st2s = dict(zip(df.Study_id, df.Subject_id))
    subj = np.array([st2s[s] for s in sid_stu])
    uniq = np.unique(subj)

    # 先校验 fast_auc 与项目主指标一致（否则所有结论不可信）
    m_sk, _ = macro_auc(ya_s, pa_s)
    m_fast = fast_auc(ya_s, pa_s)
    print(f"[校验] fast_auc vs sklearn: {m_fast:.6f} vs {m_sk:.6f} "
          f"→ 差 {abs(m_fast-m_sk):.2e}")
    assert abs(m_fast - m_sk) < 1e-9, "fast_auc 与主指标不等价，停止"

    base_a = fast_auc(ya_s, pa_s)
    base_b = fast_auc(yb_s, pb_s)
    print(f"\n[数据] {len(sid_stu)} Study / {len(uniq)} 患者 "
          f"({len(sid_stu)/len(uniq):.1f} Study/患者)")
    print(f"  A = {args.a:<26} {base_a:.4f}")
    print(f"  B = {args.b:<26} {base_b:.4f}")
    print(f"  Δ = B − A = {base_b - base_a:+.4f}")

    grp = {s: np.where(subj == s)[0] for s in uniq}
    rng = np.random.default_rng(7)
    da, db, dd = [], [], []
    for _ in range(args.n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([grp[s] for s in pick])
        ma = fast_auc(ya_s[idx], pa_s[idx])
        mb = fast_auc(yb_s[idx], pb_s[idx])
        if np.isnan(ma) or np.isnan(mb):
            continue
        da.append(ma); db.append(mb); dd.append(mb - ma)
    da, db, dd = np.array(da), np.array(db), np.array(dd)

    lo, hi = np.percentile(dd, [2.5, 97.5])
    print(f"\n[配对 bootstrap n={len(dd)}]")
    print(f"  各自 σ:   A {da.std():.4f}   B {db.std():.4f}")
    print(f"  Δ 的 σ:   {dd.std():.4f}    ← 共模噪声已被抵消，"
          f"分辨率提升 {da.std()/max(dd.std(),1e-9):.1f}x")
    print(f"  Δ 95% CI: [{lo:+.4f}, {hi:+.4f}]")
    print(f"  P(Δ>0) = {(dd > 0).mean():.1%}")
    if hi < 0:
        verdict = "B 显著更差"
    elif lo > 0:
        verdict = "B 显著更好"
    else:
        verdict = "不显著（两者无法区分）"
    print(f"  判定：{verdict}")
    print(f"\n[换算线上] 线上 σ ≈ {dd.std()*0.78:.4f}（test 136 患者 vs valid 228）")


if __name__ == "__main__":
    main()
