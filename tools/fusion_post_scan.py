#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""后处理口径扫描：不改任何权重，只改 Study 聚合与成员融合的方式。

目的：在官方 valid（859 Study）上对比**零参数**的几种口径，看有没有不训练
就能拿到的增益。所有变体除 §C/§D 外都不含拟合参数。

与 tools/fusion_scan.py 的区别：那个扫的是「成员组合饱和」（谁跟谁搭），
这个扫的是「给定这三个成员，怎么拼」（聚合规则 / 归一化方式）。

用法：python tools/fusion_post_scan.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "code")
from metrics import macro_auc

C = Path("runs/.cache_valid_pred")
MEMBERS = [
    ("v7_320", "v7_cnxT_320_light_valid_fp16.npz"),
    ("v31_s22_384", "v31_384ema_s22_valid_fp16.npz"),
    ("v31_auc_512", "fixres_v31_512_valid_fp16.npz"),
]


def load(name):
    z = np.load(C / name, allow_pickle=True)
    return z["p"], z["y"], z["sid"]


def agg(y_score, sid, how="mean"):
    order, idx = np.unique(sid, return_inverse=True)
    P = np.zeros((len(order), y_score.shape[1]), dtype=np.float64)
    for j in range(len(order)):
        blk = y_score[idx == j]
        if how == "mean":
            P[j] = blk.mean(0)
        elif how == "max":
            P[j] = blk.max(0)
        elif how == "top2mean":
            P[j] = blk[0] if blk.shape[0] == 1 else np.sort(blk, axis=0)[-2:].mean(0)
        else:
            raise ValueError(how)
    return P


def study_truth(y, sid):
    order, idx = np.unique(sid, return_inverse=True)
    Y = np.zeros((len(order), y.shape[1]), dtype=np.float64)
    for j in range(len(order)):
        Y[j] = y[idx == j][0]
    return Y


def rank01(x):
    """逐类百分位秩，尺度无关；并列取平均秩。"""
    n, k = x.shape
    out = np.empty((n, k))
    for c in range(k):
        order = np.argsort(x[:, c], kind="mergesort")
        r = np.empty(n)
        r[order] = np.arange(n, dtype=np.float64)
        v = x[order, c]
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[j + 1] == v[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        out[:, c] = (r + 0.5) / n
    return out


def zscore(x):
    s = x.std(0, keepdims=True)
    s[s == 0] = 1.0
    return (x - x.mean(0, keepdims=True)) / s


def logit(x, eps=1e-6):
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x))


def main():
    ps, y, sid = [], None, None
    for _, f in MEMBERS:
        p, yy, ss = load(f)
        ps.append(p)
        if y is None:
            y, sid = yy, ss
    Y = study_truth(y, sid)
    n = len(Y)
    print("图片 %s  Study %d" % ([p.shape[0] for p in ps], n))

    print("\n=== A. Study 聚合口径 ===")
    for how in ["mean", "max", "top2mean"]:
        singles = [macro_auc(Y, agg(p, sid, how))[0] for p in ps]
        f3 = macro_auc(Y, agg(np.mean(ps, 0), sid, how))[0]
        print("  %-9s 单模 %s | 三成员 %.6f"
              % (how, " ".join("%.4f" % v for v in singles), f3))

    P = [agg(p, sid, "mean") for p in ps]
    print("\n=== B. 融合口径（聚合固定 mean）===")
    base = (P[0] + P[1] + P[2]) / 3.0
    R = [rank01(x) for x in P]
    Z = [zscore(x) for x in P]
    L = [logit(x) for x in P]
    vr = (R[0] + R[1] + R[2]) / 3.0
    variants = {
        "概率等权（现行）": base,
        "logit 等权": (L[0] + L[1] + L[2]) / 3.0,
        "逐类秩等权": vr,
        "逐类 z 等权": (Z[0] + Z[1] + Z[2]) / 3.0,
        "概率·秩 各半": 0.5 * base + 0.5 * vr,
        "概率 0.75 + 秩 0.25": 0.75 * base + 0.25 * vr,
    }
    b0 = macro_auc(Y, base)[0]
    for name, v in variants.items():
        a = macro_auc(Y, v)[0]
        print("  %-22s %.6f  %+.4f" % (name, a, a - b0))

    print("\n=== C. ★在 859 Study 上拟合（仅上界，不采信）===")
    best = (-1, None)
    for w1 in np.arange(0, 1.001, 0.1):
        for w2 in np.arange(0, 1.001 - w1, 0.1):
            w3 = 1 - w1 - w2
            a = macro_auc(Y, w1 * P[0] + w2 * P[1] + w3 * P[2])[0]
            if a > best[0]:
                best = (a, (round(w1, 1), round(w2, 1), round(w3, 1)))
    print("  加权最优 %s -> %.6f (等权 %.6f, 虚增 %+.4f)"
          % (best[1], best[0], b0, best[0] - b0))

    from sklearn.metrics import roc_auc_score
    tot, picks = 0.0, []
    for c in range(Y.shape[1]):
        aucs = [roc_auc_score(Y[:, c], P[i][:, c]) for i in range(3)]
        j = int(np.argmax(aucs))
        picks.append(j + 1)
        tot += aucs[j]
    print("  逐类选模 %s -> %.6f (等权 %.6f, 虚增 %+.4f)"
          % (picks, tot / Y.shape[1], b0, tot / Y.shape[1] - b0))

    print("\n=== D. 配对 bootstrap（2000 次，按 Study 重抽）===")
    rng = np.random.default_rng(42)
    d = {"秩融合": [], "各半": [], "logit": []}
    vl = variants["logit 等权"]
    for _ in range(2000):
        i = rng.integers(0, n, n)
        b = macro_auc(Y[i], base[i])[0]
        d["秩融合"].append(macro_auc(Y[i], vr[i])[0] - b)
        d["各半"].append(macro_auc(Y[i], variants["概率·秩 各半"][i])[0] - b)
        d["logit"].append(macro_auc(Y[i], vl[i])[0] - b)
    for k, v in d.items():
        v = np.array(v)
        print("  %-8s Δ=%+.4f SE=%.4f 95%%CI[%+.4f,%+.4f] 正号 %d/2000"
              % (k, v.mean(), v.std(ddof=1), np.percentile(v, 2.5),
                 np.percentile(v, 97.5), int((v > 0).sum())))


if __name__ == "__main__":
    main()
