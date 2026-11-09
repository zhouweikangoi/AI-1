#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""冻结特征上的读出重拟合 —— 复刻队友的 s2gap 探针并扫描变体。

协议（与 training_team/refit_peer_readout.py 对齐）：
    图级特征 → Study 内均值池化 → StandardScaler(train) →
    每类一个 LogisticRegression(C=0.01, class_weight="balanced", liblinear)

与队友的两点差异（必须写清，否则数字不可比）：
  1. 他们在 train+valid 上拟合，**我们只在 train 上拟合**。原因是我们要用 valid
     测增益，若把 valid 并入拟合就变成 in-sample，测不出任何东西。代价是他们的
     0.8398 这类数字与我们不同口径，不可直接比。
  2. 他们在 320 推理、用 jpg 现解码；我们用 data/pack320（INTER_AREA 缩放到
     320，正是训练时的数据源），因此与训练分布一致。

用法：
    python tools/readout_fit.py --feat runs/.feat/v72 --grid
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def load_feat(prefix: str, split: str):
    p = Path(f"{prefix}_{split}@feat.npz")
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=False)
    return {k: d[k] for k in d.files}


def pool_by_study(feat: np.ndarray, sid: np.ndarray, y: np.ndarray, how="mean"):
    """图级 → Study 级。返回 (唯一 sid, 池化特征, 标签)"""
    us, inv = np.unique(sid, return_inverse=True)
    f = feat.astype(np.float32)
    if how == "mean":
        acc = np.zeros((len(us), f.shape[1]), np.float32)
        np.add.at(acc, inv, f)
        acc /= np.bincount(inv)[:, None]
    elif how == "max":
        acc = np.full((len(us), f.shape[1]), -np.inf, np.float32)
        np.maximum.at(acc, inv, f)
    else:
        raise ValueError(how)
    yy = np.zeros((len(us), y.shape[1]), np.float32)
    seen = set()
    for i, s in enumerate(inv):
        if s not in seen:
            yy[s] = y[i]
            seen.add(s)
    return us, acc, yy


def macro_auc(yt, ys):
    a = []
    for k in range(yt.shape[1]):
        if yt[:, k].min() == yt[:, k].max():
            continue
        a.append(roc_auc_score(yt[:, k], ys[:, k]))
    return float(np.mean(a))


def fit_eval(xtr, ytr, xva, yva, C=0.01, balanced=True):
    sc = StandardScaler().fit(xtr)
    X, V = sc.transform(xtr), sc.transform(xva)
    out = np.zeros((len(xva), ytr.shape[1]))
    for c in range(ytr.shape[1]):
        if ytr[:, c].min() == ytr[:, c].max():
            out[:, c] = 0.5
            continue
        lr = LogisticRegression(C=C, class_weight="balanced" if balanced else None,
                                solver="liblinear", max_iter=2000, tol=1e-5)
        lr.fit(X, ytr[:, c])
        out[:, c] = lr.decision_function(V)
    return macro_auc(yva, out), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True, help="runs/.feat/<tag> 前缀")
    ap.add_argument("--taps", default="s3")
    ap.add_argument("--Cs", default="0.003,0.01,0.03,0.1,0.3")
    ap.add_argument("--pool", default="mean", choices=["mean", "max"])
    ap.add_argument("--combo", default="", help="逗号分隔的 tap 组合，如 s3,glob")
    ap.add_argument("--save-best", default="", help="保存最优探针到该路径（.npz）")
    a = ap.parse_args()

    tr = load_feat(a.feat, "train")
    va = load_feat(a.feat, "valid")
    if tr is None or va is None:
        raise SystemExit(f"缺少特征文件：{a.feat}_train/valid@feat.npz")

    taps = a.taps.split(",")
    combos = [c.split("+") for c in a.combo.split(";")] if a.combo else [taps]
    Cs = [float(c) for c in a.Cs.split(",")]

    print(f"特征 train {tr['s3'].shape} valid {va['s3'].shape} | "
          f"taps={' '.join(combos[0])} pool={a.pool}")
    print(f"{'特征':<18}{'C':>7}{'balanced':>10}{'valid macro-AUC':>18}")
    best = (-1, None)
    for combo in combos:
        for pool in ([a.pool] if a.pool else ["mean"]):
            xtr_list, xva_list = [], []
            for t in combo:
                _, p, _ = pool_by_study(tr[t], tr["sid"], tr["y"].astype(np.float32), pool)
                _, q, _ = pool_by_study(va[t], va["sid"], va["y"].astype(np.float32), pool)
                xtr_list.append(p)
                xva_list.append(q)
            xtr = np.concatenate(xtr_list, 1)
            xva = np.concatenate(xva_list, 1)
            ytr = pool_by_study(tr["glob"], tr["sid"], tr["y"].astype(np.float32), "mean")[2]
            yva = pool_by_study(va["glob"], va["sid"], va["y"].astype(np.float32), "mean")[2]
            for C in Cs:
                auc, pred = fit_eval(xtr, ytr, xva, yva, C=C)
                name = "+".join(combo) + ("" if pool == "mean" else f"({pool})")
                print(f"{name:<18}{C:>7}{'yes':>10}{auc:>18.6f}")
                if auc > best[0]:
                    best = (auc, (combo, pool, C, pred))
    combo, pool, C, pred = best[1]
    print(f"\n最优：{'+'.join(combo)} pool={pool} C={C} → {best[0]:.6f}")

    if a.save_best:
        np.savez_compressed(a.save_best, pred=pred.astype(np.float32),
                            y=pool_by_study(va["glob"], va["sid"], va["y"].astype(np.float32), "mean")[2],
                            sid=pool_by_study(va["glob"], va["sid"], va["y"].astype(np.float32), "mean")[0],
                            auc=np.float32(best[0]), combo=np.array(["+".join(combo)]),
                            C=np.float32(C))
        print(f"已保存 valid 预测 → {a.save_best}")


if __name__ == "__main__":
    main()
