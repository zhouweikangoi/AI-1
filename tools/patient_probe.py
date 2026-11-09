#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""患者内 vs 患者间 的 AUC 分拆诊断（只读，不改任何产物）。

动机
----
test 有 1414 Study / 136 患者（10.40 Study/人），valid 是 859 / 228（3.77）。
同一患者的多次检查图像高度相似、但标签实测有 ~25% 的类-对不一致
（train 0.2363 / valid 0.2559，见 `131`）。若模型对同患者不同 Study 的预测
难以区分，这些「患者内一正一负」的对就是 AUC 的短板。

回答三问
--------
Q1 每类「患者内负对」占该类全部负对的比例（= AUC 里的权重）。
Q2 患者内负对的 AUC vs 患者间负对的 AUC，差多少。
Q3 把患者内 AUC 全拉到患者间水平，macro 能涨多少（理论上界）。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "code"))
CACHE = os.path.join(HERE, "runs", ".cache_valid_pred")
RAW = os.path.join(HERE, "data", "raw", "cxr_first")

DEFAULT_MEMBERS = ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]


def load(name):
    z = np.load(os.path.join(CACHE, f"{name}_valid_fp16.npz"), allow_pickle=True)
    return z["p"].astype(np.float64), z["y"].astype(np.int32), z["sid"]


def aggregate(p, y, sid):
    cols = [f"p{k}" for k in range(p.shape[1])]
    df = pd.DataFrame(p, columns=cols)
    df["sid"] = sid
    df["yi"] = range(len(sid))
    g = df.groupby("sid", sort=False)
    prob = g[cols].mean().to_numpy()
    idx = g["yi"].first().to_numpy()
    return prob, y[idx], np.asarray(g.size().index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="*", default=None)
    a = ap.parse_args()
    names = a.members or DEFAULT_MEMBERS

    acc, y0, sid0 = None, None, None
    for n in names:
        p, y, sid = load(n)
        if acc is None:
            acc = np.zeros_like(p)
            y0, sid0 = y, sid
        else:
            assert len(y) == len(y0) and (sid == sid0).all(), f"cache mismatch: {n}"
        acc += p
        print(f"  loaded {n}: {p.shape}")
    P, Y, SID = aggregate(acc / len(names), y0, sid0)
    print(f"\nStudy 级: {P.shape[0]} study x {P.shape[1]} class")

    meta = pd.read_csv(os.path.join(RAW, "valid.csv"))
    subj = meta.groupby("Study_id")["Subject_id"].first()
    SUBJ = subj.reindex(SID).to_numpy()
    assert not pd.isna(SUBJ).any(), "some study id not in valid.csv"
    print(f"患者数: {len(set(SUBJ))}")

    from metrics import macro_auc

    macro, per = macro_auc(Y, P)
    print(f"\n{len(names)} 成员等权 Study 级 macro-AUC = {macro:.6f}")

    rows = []
    for k in range(P.shape[1]):
        yt, ps, sj = Y[:, k], P[:, k], SUBJ
        if yt.min() == yt.max():
            continue
        pos, neg = ps[yt == 1], ps[yt == 0]
        pos_s, neg_s = sj[yt == 1], sj[yt == 0]

        gt = pos[:, None] > neg[None, :]
        eq = pos[:, None] == neg[None, :]
        same = pos_s[:, None] == neg_s[None, :]
        contrib = gt + 0.5 * eq  # 每对 1 / 0.5 / 0

        d_in = int(same.sum())
        d_out = int((~same).sum())
        a_in = float(contrib[same].mean()) if d_in else float("nan")
        a_out = float(contrib[~same].mean()) if d_out else float("nan")
        rows.append(dict(cls=k + 1, auc=per[k], n_pos=int(len(pos)), n_neg=int(len(neg)),
                         npair_in=d_in, frac_in=d_in / (d_in + d_out),
                         auc_in=a_in, auc_out=a_out, delta=a_in - a_out))

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print("\n=== Q1/Q2 逐类：患者内 vs 患者间（AUC 按负对加权） ===")
    print(df.to_string(index=False))

    print(f"\n患者内负对总计 {int(df.npair_in.sum())}，"
          f"占全部负对 {df.npair_in.sum() / (df.n_pos * df.n_neg).sum():.4f}")
    print(f"患者内 AUC（类等权）{df.auc_in.mean():.4f} ｜ 患者间 {df.auc_out.mean():.4f} "
          f"｜ 差 {df.delta.mean():+.4f}")

    # Q3：AUC_k = frac_in*auc_in + (1-frac_in)*auc_out；把 auc_in 拉到 auc_out 的增益
    gain_k = df.frac_in * (df.auc_out - df.auc_in)
    gain = float(gain_k.mean())
    print(f"\n=== Q3 上界：患者内负对全部改判为患者间水平 -> macro {macro + gain:.6f} "
          f"（{gain:+.6f}）")
    print("   逐类增益：" + "  ".join(f"c{int(c)}:{v:+.4f}"
                                    for c, v in zip(df.cls, gain_k)))
    print("   注：这是把「患者内」当成可自由修正的量，实际做不到；只作空间上界。")


if __name__ == "__main__":
    main()
