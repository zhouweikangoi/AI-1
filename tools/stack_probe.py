#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐类 stacking 的可行性探针（零训练，只吃 OOF 缓存）。

目的：在让队友动手之前，先用现有 OOF 回答两个问题
    ① 类间信息能不能提升本类排序？（单套内部 outer-CV）
    ② 系数能不能跨配方迁移？（oof 拟合 → oof2 评，反向也做）

协议要点：
    - 特征 = 两套 OOF 的 10 类概率（oof 基线配方 / oof2 强增强+EMA），共 20 维
    - 目标 = 同一批图的 10 类标签
    - outer CV = 原 5 折（患者级分组，fold 文件已入库），fold k 只在 fold!=k 上拟合
    - 折内百分位秩归一化：不同折的模型尺度不同，不归一化则拼接后 AUC 有偏
    - 评估一律 **Study 级**（按 sid 取均值到 18513 Study），否则与 0.8043 不可比

用法：
    python tools/stack_probe.py            # 全部四个实验
    python tools/stack_probe.py --only base
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
CV = ROOT / "runs" / "cv"
# 类名从 code/data.py 取单一来源（2026-10-31），原因见 fusion_scan.py 同处注释。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from data import CLASS_NAMES as CLASSES  # noqa: E402
SHORT = ["idx0", "idx1", "idx2", "idx3", "idx4", "idx5", "idx6", "idx7", "idx8", "idx9"]


def load_oof(prefix):
    sid, y, p, rows = [], [], [], []
    for f in range(5):
        d = np.load(CV / f"{prefix}_fold{f}.npz", allow_pickle=True)
        sid.append(d["sid"]); y.append(d["y"]); p.append(d["p"]); rows.append(d["rows"])
    return (np.concatenate(sid), np.concatenate(y).astype(np.float64),
            np.concatenate(p).astype(np.float64), np.concatenate(rows))


def fold_id(n):
    fid = np.full(n, -1, dtype=int)
    for f in range(5):
        d = np.load(CV / f"fold{f}.npz")
        fid[d["valid_rows"]] = f
    assert (fid >= 0).all(), "fold 文件与 OOF 行数不对齐"
    return fid


def rank_norm(x, fid):
    """折内百分位秩归一化：同一折内 0..1，跨折尺度统一。"""
    out = np.empty_like(x)
    for f in np.unique(fid):
        m = fid == f
        for c in range(x.shape[1]):
            v = x[m, c]
            r = pd.Series(v).rank(pct=True).to_numpy()
            out[m, c] = r
    return out


def study_mean(sid, v):
    return pd.DataFrame({"sid": sid, "v": v}).groupby("sid")["v"].mean()


def macro_auc(sid, y, p):
    ys = pd.DataFrame(y); ys["sid"] = sid; ys = ys.groupby("sid").mean()
    aucs = np.array([roc_auc_score(ys[c], study_mean(sid, p[:, c])) for c in range(len(ys.columns))])
    return aucs


def fit_stack(X, y, fid, C=1.0, per_class_from=None):
    """outer-CV：fold k 的预测只由 fold!=k 拟合。返回 (n,10) 概率。"""
    out = np.zeros((len(y), y.shape[1]))
    for c in range(y.shape[1]):
        yc = y[:, c]
        if per_class_from is not None and per_class_from != c:
            continue
        for k in np.unique(fid):
            tr, te = fid != k, fid == k
            if yc[tr].min() == yc[tr].max():
                out[te, c] = yc[tr].mean()
                continue
            clf = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
            clf.fit(X[tr], yc[tr])
            out[te, c] = clf.predict_proba(X[te])[:, 1]
    return out


def report(name, sid, y, p, base=None):
    aucs = macro_auc(sid, y, p)
    line = f"{name:<28} macro={aucs.mean():.4f}"
    if base is not None:
        line += f"  Δ={(aucs.mean()-base.mean()):+.4f}"
    print(line)
    print("     " + "  ".join(f"{s}:{a:.4f}" for s, a in zip(SHORT, aucs)))
    return aucs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", choices=["all", "base", "transfer"])
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()

    sid, y, p1, rows = load_oof("oof")
    sid2, y2, p2, rows2 = load_oof("oof2")
    assert np.array_equal(sid, sid2) and np.array_equal(rows, rows2) and np.allclose(y, y2)
    fid = fold_id(len(sid))
    print(f"[数据] 图像 {len(sid)} 行 / Study {len(np.unique(sid))} 个 / 折标签 {np.bincount(fid)}\n")

    # 基线：两套各自的原始分、两套等权平均
    b1 = report("基线A oof（基线配方）", sid, y, p1)
    b2 = report("基线B oof2（强增强+EMA）", sid, y, p2)
    bm = report("基线C 两套等权平均", sid, y, (p1 + p2) / 2)

    if args.only == "base":
        return

    Xr = rank_norm(np.concatenate([p1, p2], 1), fid)
    Xu = np.concatenate([p1, p2], 1)

    # ① 单套内部：10 维类间 stacking（oof2 为特征源，outer-CV）
    s_oof2 = fit_stack(rank_norm(p2, fid), y, fid, C=args.C)
    report(f"① oof2 类间 stacking(10d)", sid, y, s_oof2, base=b2)

    # ② 两套 20 维 stacking（outer-CV）
    s_both = fit_stack(Xr, y, fid, C=args.C)
    report(f"② 20维 stacking(秩归一)", sid, y, s_both, base=bm)
    s_bothu = fit_stack(Xu, y, fid, C=args.C)
    report(f"② 20维 stacking(不归一)", sid, y, s_bothu, base=bm)

    # ③ 迁移检验：oof 拟合的系数直接套到 oof2 特征上（不重训，看是否仍涨）
    #    做法：在 oof 上 outer-CV 拟合每类系数，再用全量 oof 系数作用到 oof2
    coef_effect = np.zeros_like(y)
    for c in range(10):
        clf = LogisticRegression(C=args.C, max_iter=2000)
        clf.fit(rank_norm(p1, fid), y[:, c])
        coef_effect[:, c] = clf.predict_proba(rank_norm(p2, fid))[:, 1]
    report("③ oof 系数→oof2 特征", sid, y, coef_effect, base=b2)


if __name__ == "__main__":
    main()
