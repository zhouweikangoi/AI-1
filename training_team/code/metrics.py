#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""指标：宏平均 AUC（主）+ 宏平均 F1（辅），图级 → Study 级聚合"""
import numpy as np
from sklearn.metrics import roc_auc_score


def macro_auc(y_true: np.ndarray, y_score: np.ndarray):
    """逐类 AUC 后取宏平均。

    某类在数据里全 0/全 1 时 AUC 未定义（sklearn 会抛异常）——
    跳过该类并在返回的逐类表里记 None。官方测试集 1414 次检查下
    罕见病类别完全可能全 0，这个分支迟早会走到。
    """
    aucs = []
    for k in range(y_true.shape[1]):
        yt = y_true[:, k]
        if yt.min() == yt.max():
            aucs.append(None)
            continue
        aucs.append(float(roc_auc_score(yt, y_score[:, k])))
    valid = [a for a in aucs if a is not None]
    macro = float(np.mean(valid)) if valid else float("nan")
    return macro, aucs


def macro_f1(y_true: np.ndarray, y_score: np.ndarray, thresh: float = 0.5):
    """逐类 F1（阈值二值化）取宏平均；某类无正样本/无预测时该类记 0"""
    from sklearn.metrics import f1_score
    preds = (y_score >= thresh).astype(int)
    f1s = []
    for k in range(y_true.shape[1]):
        yt = y_true[:, k]
        if yt.min() == yt.max():
            f1s.append(0.0)
            continue
        f1s.append(float(f1_score(yt, preds[:, k], zero_division=0)))
    return float(np.mean(f1s))


def aggregate_study(y_true, y_score, study_ids):
    """同 Study 多图的概率取 mean（官方按 Study_id 评分）。

    聚合方式已在 2026-11-06 实测对比（118 号），valid 859 Study / 多图占 54.5%：
        mean    0.813429   <- 现行，最优
        median  0.813672   (+0.0002，四成员下只剩 +0.00005，不可复现)
        top2    0.812889   (-0.0005)
        gmean   0.812165   (-0.0013)
        max     0.810775   (-0.0027)
    结论：mean 保持。原文那行「待官方群确认后可改 max 对比」的 TODO 已完成，
    max 方向明确更差，不要再试。
    """
    import pandas as pd
    df = pd.DataFrame(y_score, columns=[f"p{k}" for k in range(y_score.shape[1])])
    df["sid"] = study_ids
    df["y"] = [tuple(map(int, row)) for row in y_true]
    g = df.groupby("sid", sort=False)
    prob = g[[f"p{k}" for k in range(y_score.shape[1])]].mean().to_numpy()
    y = np.array(g["y"].first().tolist(), dtype=np.float32)
    return y, prob
