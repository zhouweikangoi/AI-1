#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""体位分层 AUC 分解 —— 检验"train→test 体位构成漂移"能否解释线上落差。

核心问题：
  valid 上 study_view = 0.7893，线上只有 0.7650，差 −0.024。
  如果模型在 AP（床旁/重症）子集上明显弱于 PA（门诊/站立）子集，
  而 test 的 AP 占比从 40% 涨到 49%，那么线上低于 valid 是**必然**的，
  与模型好坏无关 —— 这叫"评测集构成偏移"，不是过拟合。

做法：
  1. 在 valid 上按 ViewPosition 分组算每类 AUC
  2. 用 test 的体位构成对 valid 的分组 AUC 做重加权 → 预测线上分
  3. 与真实线上 0.7650 比对，看差多少

用法：
  python tools/audit_view_auc.py --probs runs/audit/probs_valid.npy
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from metrics import macro_auc  # noqa: E402

NAMES = ["纵隔心影增大", "气胸", "肺部实变", "肺炎", "肺水肿",
         "心影扩大", "肺不张", "肺部阴影", "胸腔积液", "无异常"]


def auc_1d(y, p):
    """单类 AUC（Mann-Whitney），含并列处理。无正例或无负例返回 nan。"""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    npos, nneg = y.sum(), (1 - y).sum()
    if npos == 0 or nneg == 0:
        return np.nan
    order = np.argsort(p, kind="mergesort")
    ps, ys = p[order], y[order]
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    r = np.empty(len(p), dtype=np.float64)
    r[order] = ranks
    return (r[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def load_split(split, probs_path):
    df = pd.read_csv(ROOT / "data/raw/cxr_first" / f"{split}.csv",
                     encoding="utf-8-sig", dtype=str)
    df["ViewPosition"] = df["ViewPosition"].fillna("nan")
    if "Predict_class" in df.columns:
        df["labels"] = df["Predict_class"].apply(
            lambda s: {int(x) for x in str(s).replace(" ", "").split(";") if x})
        df["y"] = df["labels"].apply(lambda s: [1.0 if c in s else 0.0 for c in range(1, 11)])
    P = np.load(probs_path)
    assert len(P) == len(df), f"{split}: probs {len(P)} vs csv {len(df)}"
    return df, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default="runs/audit/probs_valid.npy")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--per-class", default=None,
                    help="逐类概率路径（default 同 probs）")
    args = ap.parse_args()

    df, P = load_split(args.split, ROOT / args.probs)
    Y = np.array(df["y"].tolist(), dtype=np.float32)
    te = pd.read_csv(ROOT / "data/raw/cxr_first/test.csv", encoding="utf-8-sig", dtype=str)
    te["ViewPosition"] = te["ViewPosition"].fillna("nan")

    print("=" * 92)
    print(f"[1] {args.split} 整体 vs 按体位分层 的逐类 AUC（图级）")
    print("=" * 92)
    vps = [v for v in ["PA", "AP", "LATERAL", "LL"] if (df.ViewPosition == v).sum() >= 60]
    hdr = f"{'类别':<14}{'全体':>8}"
    for v in vps:
        hdr += f"{v:>9}"
    hdr += f"{'AP−PA':>9}{'样本n(AP)':>10}"
    print(hdr)
    print("-" * len(hdr))

    per_vp = {}
    for v in vps:
        m = (df.ViewPosition == v).values
        per_vp[v] = (m, np.array([auc_1d(Y[m, c], P[m, c]) for c in range(10)]))

    allc = np.array([auc_1d(Y[:, c], P[:, c]) for c in range(10)])
    for c in range(10):
        row = f"{NAMES[c]:<14}{allc[c]:>8.4f}"
        for v in vps:
            row += f"{per_vp[v][1][c]:>9.4f}"
        d = (per_vp["AP"][1][c] - per_vp["PA"][1][c]) if ("AP" in vps and "PA" in vps) else np.nan
        row += f"{d:>+9.4f}{int(per_vp['AP'][0].sum()) if 'AP' in vps else 0:>10}"
        print(row)

    print("-" * len(hdr))
    macro_all = np.nanmean(allc)
    row = f"{'Macro':<14}{macro_all:>8.4f}"
    for v in vps:
        row += f"{np.nanmean(per_vp[v][1]):>9.4f}"
    print(row)

    print("\n" + "=" * 92)
    print("[2] 用 test 的体位构成重加权 → 预测线上 Macro-AUC")
    print("=" * 92)
    tw = {v: (te.ViewPosition == v).mean() for v in vps}
    print("test 体位构成:", {k: f"{v:.4f}" for k, v in tw.items()})
    vw = {v: (df.ViewPosition == v).mean() for v in vps}
    print("valid 体位构成:", {k: f"{v:.4f}" for k, v in vw.items()})

    # 重加权：每类 AUC 按体位构成加权
    pred_auc = []
    for c in range(10):
        num = sum(tw[v] * per_vp[v][1][c] for v in vps if not np.isnan(per_vp[v][1][c]))
        den = sum(tw[v] for v in vps if not np.isnan(per_vp[v][1][c]))
        pred_auc.append(num / den)
    pred_auc = np.array(pred_auc)
    print(f"\nvalid 原始 Macro（图级）      : {macro_all:.4f}")
    print(f"test 构成重加权后 Macro（图级）: {np.nanmean(pred_auc):.4f}")
    print(f"体位漂移带来的变化            : {np.nanmean(pred_auc) - macro_all:+.4f}")

    print("\n逐类对比：")
    print(f"{'类别':<14}{'valid':>9}{'重加权':>10}{'变化':>9}")
    for c in range(10):
        print(f"{NAMES[c]:<14}{allc[c]:>9.4f}{pred_auc[c]:>10.4f}{pred_auc[c]-allc[c]:>+9.4f}")

    print("\n" + "=" * 92)
    print("[3] 若把模型退化为『只看体位先验』，AUC 会是多少（下界参照）")
    print("=" * 92)
    # 只用体位编码当分数，检验体位本身携带多少可分信息
    vp_code = df.ViewPosition.map({"AP": 1.0, "PA": 0.6, "LATERAL": 0.5, "LL": 0.7, "nan": 0.5}).values
    print(f"{'类别':<14}{'模型AUC':>9}{'仅体位AUC':>11}{'差距':>9}")
    vp_aucs = []
    for c in range(10):
        a = auc_1d(Y[:, c], vp_code)
        vp_aucs.append(a)
        print(f"{NAMES[c]:<14}{allc[c]:>9.4f}{a:>11.4f}{allc[c]-a:>+9.4f}")
    print(f"{'Macro':<14}{macro_all:>9.4f}{np.nanmean(vp_aucs):>11.4f}"
          f"{macro_all-np.nanmean(vp_aucs):>+9.4f}")
    print("\n注：'仅体位AUC' 若显著 >0.5，说明体位本身就是强预测因子（人群混杂），")
    print("    模型很可能部分依赖这一线索；而它在 test 上的分布与 train 不同。")


if __name__ == "__main__":
    main()
