"""stacking 探针 2：加体位特征能否救活

背景
----
`tools/stack_probe.py` 已测：v7 OOF 10 维逐类 LR，留一折 Δ = −0.0010（负）。
`24-新队友提问回收.md` 提出一个我们**没测过**的变体：再加 Study 主导体位 5 维
（VIEW_POSITIONS = NA/AP/PA/LATERAL/LL），共 15 维。

体位是已知的强混杂（valid 上 AP 组 Study-AUC 0.745 vs PA 0.873），
它可能提供"跨类共享"的信息，是 10 维概率特征里没有的。所以这个变体值得单独判一次。

协议（与 24 号 Q2.5 一致，只改一处）
--------------------------------------
- 特征：v7 OOF 逐类概率（折内秩归一）+ Study 主导体位 5 维 one-hot
- 拟合/评估：OOF 内留一折（4 折拟合、1 折预测，轮换 5 次）—— 与 24 号相同
- 判据：与 24 号相同，但**门槛用实测 bootstrap 2σ，不用死记 0.002**
- 体位 one-hot 不参与秩归一（它本来就是 0/1）

用法：
    python tools/stack_probe2.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "code"))

from oof_eval import load_oof, macro_auc, fast_auc, patient_of  # noqa: E402
from data import dominant_view, VIEW_POSITIONS                   # noqa: E402
from sklearn.linear_model import LogisticRegression              # noqa: E402

C = 0.1
LOW = [0, 3, 7]
B = 600


def study_view_onehot(order):
    """Study 主导体位 one-hot（5 维），顺序与 order 一致。"""
    csv = ROOT / "data/raw/cxr_first/train.csv"
    df = pd.read_csv(csv, encoding="utf-8-sig", dtype=str)
    view_of = {s: dominant_view(list(g.fillna("NA")))
               for s, g in df.groupby("Study_id", sort=False).ViewPosition}
    X = np.zeros((len(order), len(VIEW_POSITIONS)), np.float64)
    miss = 0
    for i, s in enumerate(order):
        v = view_of.get(s)
        if v is None:
            miss += 1
            v = "NA"
        X[i, VIEW_POSITIONS.index(v)] = 1.0
    print(f"[体位] {len(order)} Study，{miss} 个未在 train.csv 找到（记 NA）")
    print(f"[体位] 分布 " + " ".join(
        f"{VIEW_POSITIONS[j]}={int(X[:, j].sum())}" for j in range(len(VIEW_POSITIONS))))
    return X


def loo_stack(X, Y, folds):
    """留一折：每个折轮流当测试折，其余 4 折拟合。逐类独立 LR。"""
    S = np.zeros_like(Y, dtype=np.float64)
    uniq = list(dict.fromkeys(folds))
    for f in uniq:
        te = folds == f
        tr = ~te
        for k in range(Y.shape[1]):
            if Y[tr, k].min() == Y[tr, k].max():
                S[te, k] = 0.5
                continue
            clf = LogisticRegression(C=C, max_iter=2000)
            clf.fit(X[tr], Y[tr, k])
            S[te, k] = clf.predict_proba(X[te])[:, 1]
    return S, uniq


def paired_boot(Y, base, new, subj, B=B):
    """患者级配对 bootstrap：macro Δ 的分布。"""
    up = np.unique(subj)
    rng = np.random.default_rng(7)
    ds = []
    for _ in range(B):
        u = rng.choice(up, size=len(up), replace=True)
        idx = np.concatenate([np.where(subj == x)[0] for x in u])
        Ys, Ps, Sn = Y[idx], base[idx], new[idx]
        ok = [k for k in range(Y.shape[1]) if 0 < Ys[:, k].sum() < len(Ys)]
        if len(ok) < Y.shape[1]:
            continue
        a = np.mean([fast_auc(Ys[:, k], Ps[:, k]) for k in ok])
        b = np.mean([fast_auc(Ys[:, k], Sn[:, k]) for k in ok])
        ds.append(b - a)
    ds = np.array(ds)
    return ds


def main():
    order, Y, P, folds, _ = load_oof(str(ROOT / "runs/cv/oof_fold*.npz"), rank=True)
    print(f"[数据] {len(order)} Study，{Y.shape[1]} 类，折 = {list(dict.fromkeys(folds))}")
    base = macro_auc(Y, P)
    print(f"[基线] v7 OOF 10 维（折内秩归一）macro = {base:.6f}\n")

    V = study_view_onehot(order)
    results = {}

    for name, X in [("10 维（仅概率）", P),
                    ("15 维（概率+体位）", np.concatenate([P, V], axis=1)),
                    ("5 维（仅体位）", V)]:
        S, uniq = loo_stack(X, Y, folds)
        m = macro_auc(Y, S)
        results[name] = (S, m)
        print(f"--- {name} ---")
        print(f"  macro = {m:.6f}   Δ = {m - base:+.6f}")
        per = []
        for f in uniq:
            mm = folds == f
            per.append(macro_auc(Y[mm], S[mm]) - macro_auc(Y[mm], P[mm]))
        print(f"  逐折 Δ: " + "  ".join(f"{f}:{d:+.4f}" for f, d in zip(uniq, per)))
        print(f"  同向折数: {sum(1 for d in per if d > 0)}/5")
        print()

    print("--- 逐类 AUC（三个低类）---")
    S15 = results["15 维（概率+体位）"][0]
    for k in LOW:
        print(f"  idx{k}: base {fast_auc(Y[:, k], P[:, k]):.4f}"
              f" → stack15 {fast_auc(Y[:, k], S15[:, k]):.4f}"
              f"  Δ {fast_auc(Y[:, k], S15[:, k]) - fast_auc(Y[:, k], P[:, k]):+.4f}")

    print("\n--- 患者级配对 bootstrap（15 维 vs 基线）---")
    d15 = results["15 维（概率+体位）"][1] - base
    if d15 <= 0:
        # 5 折全负时不需要 CI：正负号已经确定，bootstrap 只是给幅度加精度
        print(f"  Δ = {d15:+.6f} < 0，逐折全负 → 跳过 bootstrap（CI 不可能给出正结论）")
        print("\n--- 判断 ---")
        print(f"  ✗ 为负：Δ{d15:+.6f}，关闭这条路")
        return
    subj = patient_of(order)
    ds = paired_boot(Y, P, S15, subj)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    print(f"  Δ 均值 {ds.mean():+.6f}  sd {ds.std():.6f}  95%CI [{lo:+.6f},{hi:+.6f}]"
          f"  P(Δ>0)={100*np.mean(ds>0):.1f}%")
    print(f"  2σ 分辨力 = {2*ds.std():.6f}（门槛）")

    print("\n--- 判断 ---")
    thr = 2 * ds.std()
    if d15 >= thr and np.mean(ds > 0) > 0.95:
        print(f"  ✅ 有信号：Δ{d15:+.6f} ≥ 2σ({thr:.6f})，值得补 v10 OOF")
    elif abs(d15) < thr:
        print(f"  ✗ 判不动：|Δ{d15:+.6f}| < 2σ({thr:.6f})，落在噪声里，关闭")
    else:
        print(f"  ✗ 为负：Δ{d15:+.6f}，关闭")


if __name__ == "__main__":
    main()
