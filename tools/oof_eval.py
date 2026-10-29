#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合并 OOF 预测并评估，给出折间方差与配对比较。

为什么不用 valid
----------------
valid 只有 228 患者 / 434 个有效观测（按 ICC=0.154 折算），配对 σ=0.0052；
线上够到 78 分需 +0.0078，而单次训练分辨力是 0.011 —— 真能涨 0.008 的改动
有 15% 概率在本地被判成负的。OOF 覆盖 train 全部 18513 Study / 15351 有效观测
（35 倍），配对 σ 理论降到 ~0.0009。

用法：
    # 单模型诊断
    python tools/oof_eval.py --tag v7 --pattern "runs/cv/oof_fold*.npz"

    # 两模型配对比较（同一套 fold，患者级 cluster bootstrap）
    python tools/oof_eval.py --cmp v7 runs/cv/oof_v7_fold*.npz new runs/cv/oof_new_fold*.npz
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))


def fast_auc(y, p):
    """平均秩 AUC，处理 ties（与 sklearn 差 <1e-8，快 100 倍以上）。"""
    y = np.asarray(y, float)
    n = len(y)
    if y.sum() == 0 or y.sum() == n:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    sp = p[order]
    ranks = np.empty(n, float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2.0)
                 / (pos.sum() * (n - pos.sum())))


def macro_auc(Y, P):
    vals = [fast_auc(Y[:, k], P[:, k]) for k in range(Y.shape[1])
            if 0 < Y[:, k].sum() < len(Y)]
    return float(np.mean(vals))


def rank_norm(P, folds):
    """折内百分位秩归一化 —— OOF 跨折合并的**必需**步骤。

    每折由不同模型产出，概率分布天然不同（实测三折均值 0.2912 / 0.3200 / 0.3233）。
    直接合并做全局排序时，偏保守那折的高分被系统压低，AUC 会凭空掉 0.005
    （实测 0.7954 vs 正确值 0.8002）。而且这个偏移随模型校准变化，
    两次比较之间不一定相同 → 会伪造出差异。
    折内秩化把每折映射到同一 [0,1] 尺度，仅保留折内排序信息。
    """
    Pn = np.zeros_like(P, dtype=np.float64)
    for f in np.unique(folds):
        m = folds == f
        n = int(m.sum())
        for c in range(P.shape[1]):
            Pn[m, c] = np.argsort(np.argsort(P[m, c])) / max(n - 1, 1)
    return Pn


def load_oof(pattern, rank=True):
    """读若干 oof_fold*.npz → (study_order, Y, P, folds, per_fold_auc)。

    P 默认已做折内秩归一化；评估必须在同一口径下比较，
    否则 0.005 的跨折偏移会把真实差异盖掉。
    """
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"没匹配到文件：{pattern}")
    order, ys, ps, folds = [], [], [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        sid, y, p = d["sid"], d["y"], d["p"]
        # 图级 → Study 级（同 Study 标签已实测一致，取首图；概率取均值）
        idx = {}
        for i, s in enumerate(sid):
            idx.setdefault(s, []).append(i)
        for s, ii in idx.items():
            order.append(s)
            ys.append(y[ii[0]])
            ps.append(p[ii].mean(axis=0))
        folds += [Path(f).stem.replace("oof_", "").replace(".npz", "")] * len(idx)
        print(f"  {Path(f).name}: {len(idx)} Study")
    order, Y, P = np.array(order), np.array(ys), np.array(ps)
    folds = np.array(folds)
    per = {f: macro_auc(Y[folds == f], P[folds == f]) for f in dict.fromkeys(folds)}
    if rank:
        P = rank_norm(P, folds)
    return order, Y, P, folds, per


def patient_of(study_ids, csv_path="data/raw/cxr_first/train.csv"):
    import csv
    m = {}
    with open(csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            m[r["Study_id"]] = r["Subject_id"]
    return np.array([m[s] for s in study_ids])


def cluster_boot(Y, Pa, Pb, subj, reps=2000, seed=0):
    """患者级 cluster bootstrap 的配对差值。"""
    uniq = list(dict.fromkeys(subj))
    gidx = {s: np.where(subj == s)[0] for s in uniq}
    rng = np.random.default_rng(seed)
    d = np.empty(reps)
    for b in range(reps):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([gidx[s] for s in pick])
        d[b] = macro_auc(Y[idx], Pa[idx]) - macro_auc(Y[idx], Pb[idx])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="runs/cv/oof_fold*.npz")
    ap.add_argument("--cmp", nargs=4, metavar=("TAG_A", "PAT_A", "TAG_B", "PAT_B"),
                    help="配对比较两套 OOF")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--no-rank", action="store_true",
                    help="关闭折内秩归一化（仅用于复现 0.7954 这类错误口径，日常别用）")
    args = ap.parse_args()

    print("=" * 66)
    order, Y, P, folds, per = load_oof(args.pattern, rank=not args.no_rank)
    print(f"合计 {len(order)} Study")
    a = macro_auc(Y, P)
    print(f"\nOOF macro-AUC = {a:.4f}"
          f"（{'折内秩归一后合并' if not args.no_rank else '原始概率合并'}）")
    print("\n分折（未归一化，反映各折真实水平）：")
    for f, v in per.items():
        print(f"  {f:12s} {int((folds == f).sum()):5d} Study  {v:.4f}")
    vals = list(per.values())
    if len(vals) > 1:
        print(f"  分折平均 {np.mean(vals):.4f}  折间 σ = {np.std(vals, ddof=1):.4f}")
        print(f"  → 折间 σ 是**折难度差异**，不是训练噪声；它不会随样本量增加而变小，"
              f"\n    只在同一折集合内做配对比较时才被消掉")

    if args.cmp:
        ta, pa, tb, pb = args.cmp
        print("\n" + "=" * 66)
        print(f"配对比较：{ta}  vs  {tb}")
        oa, Ya, Pa, fa, _ = load_oof(pa, rank=not args.no_rank)
        ob, Yb, Pb, fb, _ = load_oof(pb, rank=not args.no_rank)
        if not (np.array_equal(oa, ob) and np.array_equal(Ya, Yb)):
            raise SystemExit("两套 OOF 的 Study 顺序/标签不一致，不能配对比较")
        da = macro_auc(Ya, Pa)
        db = macro_auc(Yb, Pb)
        print(f"  {ta}: {da:.4f}   {tb}: {db:.4f}   Δ = {da - db:+.4f}")
        subj = patient_of(oa)
        d = cluster_boot(Ya, Pa, Pb, subj, reps=args.reps)
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"  患者级 bootstrap ({args.reps} 次, {len(set(subj))} 患者)：")
        print(f"    Δ 均值 {d.mean():+.4f}  σ {d.std():.4f}  "
              f"95%CI [{lo:+.4f}, {hi:+.4f}]  P(Δ>0) = {(d > 0).mean() * 100:.1f}%")
        print(f"    → 2σ 分辨力 {2 * d.std():.4f}（准入线；低于它不做）")


if __name__ == "__main__":
    main()
