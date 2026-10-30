#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""替代任务探针：逐类融合权重 + Study 级聚合方式（零训练，只吃 OOF）。

背景：逐类 stacking 已在 stack_probe.py 里否决（20 维秩归一 = 等权平均，Δ=0.0000）。
本脚本测两个更朴素、参数更少的方向：
    A. 逐类融合权重 α_c：p = α_c*p1 + (1-α_c)*p2，每类只 1 个参数（vs stacking 24 个）
       outer-CV：fold k 的 α 只在 fold!=k 上选，避免自选
    B. Study 级聚合方式：mean / max / logit-mean / min

用法：
    python tools/agg_probe.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from stack_probe import load_oof, fold_id, SHORT


def macro_from_study(sid, y, score):
    ys = pd.DataFrame(y); ys["sid"] = sid; ys = ys.groupby("sid").mean()
    aucs = np.array([roc_auc_score(ys[c], score[c]) for c in range(y.shape[1])])
    return aucs


def study_agg(sid, v, how):
    df = pd.DataFrame({"sid": sid, "p": np.clip(v, 1e-6, 1 - 1e-6)})
    if how == "mean":
        return df.groupby("sid")["p"].mean()
    if how == "max":
        return df.groupby("sid")["p"].max()
    if how == "min":
        return df.groupby("sid")["p"].min()
    if how == "logit":
        lg = np.log(df["p"] / (1 - df["p"]))
        return pd.DataFrame({"sid": sid, "p": lg}).groupby("sid")["p"].mean()
    raise ValueError(how)


def sel_alpha(y, p1, p2, mask, grid=np.linspace(0, 1, 21)):
    """在 mask 子集上为每类选使图像级 AUC 最大的 α（筛选用图像级，报告用 Study 级）。"""
    out = []
    for c in range(y.shape[1]):
        best, ba = 0.5, -1.0
        for a in grid:
            auc = roc_auc_score(y[mask, c], a * p1[mask, c] + (1 - a) * p2[mask, c])
            if auc > ba:
                ba, best = auc, a
        out.append(best)
    return np.array(out)


def main():
    sid, y, p1, _ = load_oof("oof")
    _, _, p2, _ = load_oof("oof2")
    fid = fold_id(len(sid))
    n = len(sid)

    base = {}
    for name, p in [("oof", p1), ("oof2", p2), ("等权平均", (p1 + p2) / 2)]:
        base[name] = np.array([roc_auc_score(
            pd.DataFrame(y)[c].groupby(sid).mean(),
            study_agg(sid, p[:, c], "mean")) for c in range(10)])
        print(f"基线 {name:<8} {base[name].mean():.4f}")
    eq = base["等权平均"]
    print()

    # ---------- A. 逐类融合权重（outer-CV 选 α）----------
    pa = np.zeros_like(p1)
    alphas = np.zeros((5, 10))
    for k in range(5):
        tr, te = fid != k, fid == k
        a = sel_alpha(y, p1, p2, tr)
        alphas[k] = a
        for c in range(10):
            pa[te, c] = a[c] * p1[te, c] + (1 - a[c]) * p2[te, c]
    aa = macro_from_study(sid, y, {c: study_agg(sid, pa[:, c], "mean") for c in range(10)})
    print(f"A 逐类权重(outer-CV)  {aa.mean():.4f}  Δ={aa.mean()-eq.mean():+.4f}")
    print("   " + "  ".join(f"{s}:{v:.4f}" for s, v in zip(SHORT, aa)))
    print("   各折 α（1=全用 oof，0=全用 oof2）:")
    for k in range(5):
        print("     fold%d " % k + " ".join(f"{x:.2f}" for x in alphas[k]))
    a_all = sel_alpha(y, p1, p2, np.ones(n, bool))
    pu = np.stack([a_all[c] * p1[:, c] + (1 - a_all[c]) * p2[:, c] for c in range(10)], 1)
    au = macro_from_study(sid, y, {c: study_agg(sid, pu[:, c], "mean") for c in range(10)})
    print(f"   [参考] 全集选 α = {au.mean():.4f}  Δ={au.mean()-eq.mean():+.4f}（含自选偏差，仅作上界）\n")

    # ---------- B. Study 级聚合方式 ----------
    pm = (p1 + p2) / 2
    print("B Study 级聚合方式（对等权平均）")
    for how, label in [("mean", "mean（当前）"), ("max", "max"), ("logit", "logit-mean"), ("min", "min")]:
        s = macro_from_study(sid, y, {c: study_agg(sid, pm[:, c], how) for c in range(10)})
        print(f"   {label:<14} {s.mean():.4f}  Δ={s.mean()-eq.mean():+.4f}   "
              + " ".join(f"{v:.3f}" for v in s))


if __name__ == "__main__":
    main()
