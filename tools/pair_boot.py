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
    python tools/pair_boot.py --a v22_v7seed2 --b v7_cnxT_320_light --n 300 --per-class

⚠️ 判定口径（2026-10-31 起）
---------------------------
本工具的 bootstrap 只覆盖「valid 只有 859 Study」这一种误差，
**不含「重新训练一次会变多少」**。两者量级接近（配对 σ ≈ 0.0046 vs 跨 seed σ = 0.0053），
所以它会给"只换了 seed"的两个模型判出"B 显著更好"（实测 v22_v7seed2 vs v7：
Δ +0.0117、CI 不含零、P=98.3%，而两者配方逐位相同）。

因此输出现有两条判定：
  1) `判定：` —— 原有 bootstrap 判定，措辞未改，便于与历史日志对齐
  2) `[门槛]` —— 新增，|Δ| ≥ 重训练噪声门槛 且 CI 不跨零，才算「可判」
两者冲突时以 `[门槛]` 为准，工具会打 ⚠️ 明示。
门槛值来源 `31-逐类噪声门槛表.md`（4 seed 实测），**不要手改**。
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

# ============================================================================
# 噪声门槛（唯一来源：31-逐类噪声门槛表.md，4 seed 实测，不要手改）
#
# 为什么需要它：本工具的 P(Δ>0) 是「条件于这两个已训练好的模型」的配对 bootstrap，
# 只覆盖「valid 只有 859 Study」这一种误差，**完全不含「重新训练一次会变多少」**。
# 所以它会给"只换了 seed"的两个模型判出"显著更好"
# （v22_v7seed2 vs v7：Δ +0.0117、CI 不含零、P=98.3%，而两者配方逐位相同）。
#
# 门槛 = 2√2·σ（两次独立训练的配对噪声是 σ√2，取 2 倍）。
# 判定必须同时满足：|Δ| ≥ 门槛 且 bootstrap CI 不跨零。否则一律「噪声内」。
# ============================================================================
NOISE = {  # idx: (sigma, min_delta)
    0: (0.0110, 0.0311),
    1: (0.0118, 0.0334),
    2: (0.0081, 0.0228),
    3: (0.0127, 0.0358),
    4: (0.0030, 0.0084),
    5: (0.0074, 0.0209),
    6: (0.0041, 0.0116),
    7: (0.0095, 0.0268),
    8: (0.0018, 0.0050),
    9: (0.0043, 0.0121),
}
MACRO_SIGMA, MACRO_THRESH = 0.0053, 0.0150

# 门槛是**协议相关**的：同一个工具，换个评估协议，门槛差 4 倍以上。
# 所以协议必须显式声明并与数据实际形态交叉校验，不能靠"我记得这时该用哪张表"。
PROTO = {  # name: (macro_sigma, macro_thresh, 说明)
    "single": (0.0053, 0.0150, "official valid 859 Study，两候选各训一次"),
    "oof5": (0.0017, 0.0034, "五折 OOF 折内配对（同 seed），σ_fold=0.001712"),
    "oof5-crossseed": (0.0038, 0.0075, "五折 OOF 但两候选 seed 不同，训练方差回来"),
}


def infer_protocol(n_study, has_fold):
    """按数据形态推协议：带 fold 键或 Study 数远超 859 → 五折；否则单次 valid"""
    if has_fold or n_study >= 2000:
        return "oof5"
    return "single"


def gate(delta, lo, hi, thresh):
    """双重判定：幅度够门槛 且 CI 不跨零 才算「可判」"""
    if abs(delta) < thresh:
        return "噪声内"
    if lo > 0:
        return "可判：正向"
    if hi < 0:
        return "可判：负向"
    return "噪声内"


def auc_per_class(y, p):
    """逐类 AUC（秩和，与 fast_auc 同口径），无效类返回 nan"""
    from scipy.stats import rankdata

    out = []
    for k in range(y.shape[1]):
        yt = y[:, k]
        n1 = float(yt.sum())
        n0 = float(len(yt) - n1)
        if n1 == 0 or n0 == 0:
            out.append(float("nan"))
            continue
        ranks = rankdata(p[:, k], method="average")
        out.append((ranks[yt == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    return out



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
    return (z["p"].astype(np.float32), z["y"].astype(np.float32), z["sid"],
            "fold" in z.files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--per-class", action="store_true",
                    help="追加逐类表（idx/类名/A/B/Δ/门槛/判定）。不带时输出与历史版本一致")
    ap.add_argument("--protocol", choices=sorted(PROTO), default=None,
                    help="评估协议，决定用哪张门槛表。不给则按数据形态推断，与自己声明的不符会直接退出")
    args = ap.parse_args()

    pa, ya, sid, fold_a = load(args.a)
    pb, yb, _, fold_b = load(args.b)
    assert np.array_equal(ya, yb), "两个缓存的标签不一致，不是同一批样本"

    ya_s, pa_s = aggregate_study(ya, pa, sid)
    yb_s, pb_s = aggregate_study(yb, pb, sid)
    sid_stu = np.array(list(dict.fromkeys(sid)))

    # ── 口径闸门：门槛与协议绑定，改协议=换尺子，必须显式声明 ──────────────
    auto_proto = infer_protocol(len(sid_stu), fold_a or fold_b)
    if args.protocol is not None and args.protocol != auto_proto:
        sys.exit(
            f"\n[口径不符] 你声明 --protocol {args.protocol}，但这份数据是 "
            f"{len(sid_stu)} Study / {'带 fold 键' if (fold_a or fold_b) else '无 fold 键'}"
            f" → 实际协议 {auto_proto}。\n"
            f"  单次 valid 门槛 {PROTO['single'][1]:.4f} vs 五折门槛 {PROTO['oof5'][1]:.4f}"
            f" 差 {PROTO['single'][1]/PROTO['oof5'][1]:.1f} 倍，用错会直接判反结论。\n"
            f"  去掉 --protocol 让工具自己推断，或换成 --protocol {auto_proto}。")
    proto = args.protocol or auto_proto
    macro_sigma, macro_thresh = PROTO[proto][0], PROTO[proto][1]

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
    pa_cls, pb_cls = [], []
    for _ in range(args.n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([grp[s] for s in pick])
        ma = fast_auc(ya_s[idx], pa_s[idx])
        mb = fast_auc(yb_s[idx], pb_s[idx])
        if np.isnan(ma) or np.isnan(mb):
            continue
        da.append(ma); db.append(mb); dd.append(mb - ma)
        if args.per_class:
            # 逐类沿用**同一次**重采样索引，不是每类各采一次
            pa_cls.append(auc_per_class(ya_s[idx], pa_s[idx]))
            pb_cls.append(auc_per_class(yb_s[idx], pb_s[idx]))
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

    # 门槛判定：bootstrap 只看抽样误差，必须再过一道重训练噪声门槛
    d_macro = base_b - base_a
    v_gate = gate(d_macro, lo, hi, macro_thresh)
    print(f"[口径] {proto}（{PROTO[proto][2]}）｜门槛 {macro_thresh:.4f}")
    print(f"[门槛] macro |Δ| = {abs(d_macro):.4f} vs 门槛 {macro_thresh:.4f}"
          f"（σ {macro_sigma:.4f}，来源 31-逐类噪声门槛表.md）→ {v_gate}")
    if v_gate == "噪声内" and verdict != "不显著（两者无法区分）":
        print(f"       ⚠️ 上一条「{verdict}」不成立：bootstrap 只覆盖"
              f"「valid 只有 859 Study」这一种误差，不含重训练方差；"
              f"幅度 {abs(d_macro):.4f} 未达门槛 {macro_thresh:.4f}")

    print(f"\n[换算线上] 线上 σ ≈ {dd.std()*0.78:.4f}（test 136 患者 vs valid 228）")

    if args.per_class:
        from data import CLASS_NAMES

        A_cls = auc_per_class(ya_s, pa_s)
        B_cls = auc_per_class(yb_s, pb_s)
        PA_arr = np.array(pa_cls)
        PB_arr = np.array(pb_cls)
        print("\n[逐类] 与 macro 同一套重采样；判定需 |Δ|≥门槛 且 CI 不跨零")
        print("  idx 类名             A        B         Δ      门槛     判定")
        for k in range(10):
            if np.isnan(A_cls[k]):
                continue
            d_k = B_cls[k] - A_cls[k]
            dv_k = PB_arr[:, k] - PA_arr[:, k]
            dv_k = dv_k[~np.isnan(dv_k)]   # 某些重采样里该类无正例 → AUC nan，必须剔掉再取分位
            if dv_k.size == 0:
                continue
            lo_k, hi_k = np.percentile(dv_k, [2.5, 97.5])
            th = NOISE[k][1]
            print(f"  {k:3d} {CLASS_NAMES[k]:<13} {A_cls[k]:.4f}  {B_cls[k]:.4f}  "
                  f"{d_k:+.4f}  {th:.4f}  "
                  f"{gate(d_k, lo_k, hi_k, th):<9} "
                  f"CI[{lo_k:+.4f},{hi_k:+.4f}]")


if __name__ == "__main__":
    main()
