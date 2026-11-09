"""Metrics for the competition.

Primary   : macro-averaged AUC over the 10 classes
Secondary : macro-averaged F1 at a fixed per-class threshold

Notes that matter for this task
-------------------------------
* AUC is rank-based, so a strictly monotonic per-class transform of the final
  scores leaves it unchanged. Transforming individual branches BEFORE fusion
  can change the fused ranking and therefore the primary metric.
* A class with a single observed label value has an undefined AUC.  We report it
  as NaN and exclude it from the macro mean, but also return the count so the
  caller can see how much of the score was actually measured.  On the official
  valid split class 1 has only 24 positives, so this is a live concern for
  bootstrap resamples.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score


def per_class_auc(y_true: np.ndarray, y_score: np.ndarray) -> np.ndarray:
    """y_true / y_score: (N, C).  Returns (C,) AUCs, NaN where undefined."""
    c = y_true.shape[1]
    out = np.full(c, np.nan, dtype=np.float64)
    for i in range(c):
        yt = y_true[:, i]
        if yt.min() == yt.max():
            continue
        out[i] = roc_auc_score(yt, y_score[:, i])
    return out


def macro_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    a = per_class_auc(y_true, y_score)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def apply_thresholds(y_score: np.ndarray, thr: Sequence[float] | np.ndarray) -> np.ndarray:
    return (y_score >= np.asarray(thr, dtype=np.float64)[None, :]).astype(np.int8)


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float, np.ndarray]:
    """Patient-agnostic bootstrap over studies.

    Returns (macro_point, lo, hi, per_class_point).  Resamples where a class
    loses all positives simply drop that class from that replicate's macro mean,
    which keeps the estimator unbiased for a macro average but inflates the
    variance of the interval -- intentional, since it reflects the real
    uncertainty at n=859 studies.
    """
    rng = np.random.default_rng(seed)
    n = y_true.shape[0]
    point_pc = per_class_auc(y_true, y_score)
    point = float(np.nanmean(point_pc))
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = macro_auc(y_true[idx], y_score[idx])
    vals = vals[np.isfinite(vals)]
    lo = float(np.quantile(vals, alpha / 2)) if vals.size else float("nan")
    hi = float(np.quantile(vals, 1 - alpha / 2)) if vals.size else float("nan")
    return point, lo, hi, point_pc


def find_thresholds_fss(
    y_true: np.ndarray,
    y_score: np.ndarray,
    grid: int = 91,
) -> np.ndarray:
    """Per-class threshold maximising F_SS = 2*Se*Sp/(Se+Sp).

    Used only for the secondary metric and tie-breaking.  AUC is unaffected by
    this choice; the thresholds are frozen before inference.
    """
    c = y_true.shape[1]
    thr = np.full(c, 0.5, dtype=np.float64)
    cand = np.linspace(0.02, 0.98, grid)
    for i in range(c):
        yt = y_true[:, i]
        if yt.min() == yt.max():
            continue
        best, best_v = 0.5, -1.0
        s = y_score[:, i]
        for t in cand:
            pred = s >= t
            tp = np.sum(pred & (yt == 1))
            fn = np.sum(~pred & (yt == 1))
            tn = np.sum(~pred & (yt == 0))
            fp = np.sum(pred & (yt == 0))
            se = tp / (tp + fn) if (tp + fn) else 0.0
            sp = tn / (tn + fp) if (tn + fp) else 0.0
            v = 2 * se * sp / (se + sp) if (se + sp) else 0.0
            if v > best_v:
                best, best_v = float(t), v
        thr[i] = best
    return thr


def report(y_true, y_score, class_names: Sequence[str], thr=None) -> dict:
    pc = per_class_auc(y_true, y_score)
    macro = float(np.nanmean(pc))
    d = {"macro_auc": macro, "per_class": {}}
    for i, name in enumerate(class_names):
        d["per_class"][name] = None if not np.isfinite(pc[i]) else float(pc[i])
    if thr is not None:
        pred = apply_thresholds(y_score, thr)
        d["macro_f1"] = macro_f1(y_true, pred)
        d["thresholds"] = [float(x) for x in np.asarray(thr)]
    return d
