#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用「训练头 + 10% s3 探针」升级每个成员，再等权融合，产出 submission.csv。

与 valid 侧口径完全一致（同一份代码路径）：
    图级 head 概率 → Study 均值
    图级 s3 特征   → Study 均值 → StandardScaler(train) → balanced LR(C=0.01) → sigmoid
    成员 = 0.9·head + 0.1·probe
    融合 = 成员等权平均

纪律：C、share、tap、池化全部固定，逐成员一致，不在此处做任何选择。
      要改就改常量并重跑**所有**成员，绝不允许逐成员挑参数（那会重现 §92 的 −0.004）。

用法：
    python tools/build_upgraded_sub.py --out submission_26_upgraded.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SHARE, C_FIX, TAP = 0.10, 0.01, "s3"
SPECS = [("v7", "runs/.feat/v7"), ("v72", "runs/.feat/v72"), ("v31", "runs/.feat/v31_512")]


def pool(sid, f, how="mean"):
    us, inv = np.unique(sid, return_inverse=True)
    f = f.astype(np.float64)
    if how == "mean":
        acc = np.zeros((len(us), f.shape[1]))
        np.add.at(acc, inv, f)
        acc /= np.bincount(inv)[:, None]
    else:
        acc = np.full((len(us), f.shape[1]), -np.inf)
        np.maximum.at(acc, inv, f)
    return us, acc


def labels(sid, y):
    us, inv = np.unique(sid, return_inverse=True)
    yy = np.zeros((len(us), y.shape[1]), np.float32)
    for i, s in enumerate(inv):
        if not yy[s].any():
            yy[s] = y[i]
    return yy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag-name", default="")
    a = ap.parse_args()

    order = pd.read_csv("data/pack320/test_index.csv", dtype={"Subject_id": str, "Study_id": str})
    _, first = np.unique(order["Study_id"].values, return_index=True)
    sub_studies = order["Study_id"].values[np.sort(first)]
    sub_subjects = order["Subject_id"].values[np.sort(first)]
    assert len(sub_studies) == 1414, len(sub_studies)

    acc, per_member = None, []
    for name, pre in SPECS:
        tr = np.load(f"{pre}_train@feat.npz")
        te = np.load(f"{pre}_test@feat.npz")
        utr, Xtr = pool(tr["sid"], tr[TAP])
        ytr = labels(tr["sid"], tr["y"].astype(np.float32))
        sc = StandardScaler().fit(Xtr)
        Xs = sc.transform(Xtr)
        coef = np.zeros((10, Xtr.shape[1]))
        ic = np.zeros(10)
        for c in range(10):
            lr = LogisticRegression(C=C_FIX, class_weight="balanced", solver="liblinear",
                                    max_iter=2000, tol=1e-5)
            lr.fit(Xs, ytr[:, c])
            coef[c] = lr.coef_[0] / sc.scale_
            ic[c] = lr.intercept_[0] - coef[c] @ sc.mean_

        ute, Xte = pool(te["sid"], te[TAP])
        Hte = pool(te["sid"], te["head"])[1]
        qte = 1.0 / (1.0 + np.exp(-(Xte @ coef.T + ic)))
        blend = (1 - SHARE) * Hte + SHARE * qte
        # 对齐到提交顺序
        idx = [list(ute).index(s) for s in sub_studies]
        p = blend[idx]
        per_member.append(p)
        acc = p if acc is None else acc + p
        print(f"{name:<8} {pre:<18} test {p.shape}  mean {p.mean():.4f}")
        np.savez_compressed(f"{pre}_readout.npz", coef=coef, intercept=ic,
                            share=np.float64(SHARE), C=np.float64(C_FIX))

    P = acc / len(SPECS)
    rows = []
    for i, (sj, st) in enumerate(zip(sub_subjects, sub_studies)):
        for c in range(10):
            rows.append((sj, st, c + 1, round(float(P[i, c]), 6), ""))
    df = pd.DataFrame(rows, columns=["Subject_id", "Study_id", "Predict_class",
                                     "Probability", "Gate"])
    df.to_csv(a.out, index=False)
    print(f"\n→ {a.out}  {len(df)} 行 / {df.Study_id.nunique()} Study / "
          f"{df.Subject_id.nunique()} Subject")
    print(f"  概率范围 {df.Probability.min():.6f}~{df.Probability.max():.6f} | "
          f"NaN {int(df.Probability.isna().sum())}")


if __name__ == "__main__":
    main()
