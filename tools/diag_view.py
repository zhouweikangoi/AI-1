#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""体位分层诊断：解释并校正 valid→test 的分数落差。

背景（2026-10-28 实测）
----------------------
三个 split 的元数据分布明显不同：

    split   图    Study  Subject  图/Study  AP     PA     LATERAL  LL
    train  30344 18513  11055     1.64      40.0%  25.1%  21.6%    9.3%
    valid   1422   859    228     1.66      41.1%  25.6%  20.0%   10.6%
    test    2218  1414    136     1.57      49.1%  18.1%  16.7%    9.8%

两处系统性差异：
  1) 测试集 AP（床旁便携片）占比高 8 个百分点，PA 低 7.5 个百分点。
     AP 片是便携机拍的重症患者，几何/对比度都与 PA 不同，通常更难。
  2) 测试集只有 136 个患者却有 1414 个 Study（人均 10.4 次），
     患者的多次检查高度相关 → 有效样本量远小于 1414，指标方差大。

因此直接用 valid 的 Macro-AUC 预测线上分数会系统性偏高。本脚本做两件事：
  · 按体位分层报 AUC，定位落差来源
  · 用测试集的体位分布对 valid 做重要性加权，给出"像测试集"的估计

用法
----
  python tools/diag_view.py --ckpts runs/v1_b0_320_pre/best.pt runs/v2_b0_320_reg/best.pt \
      --data-root data/raw/cxr_first
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from data import XrayDataset                             # noqa: E402
from metrics import aggregate_study, macro_auc           # noqa: E402
from predict import load_model, predict_file             # noqa: E402

CACHE = Path("runs/.cache_valid_pred")


def get_preds(ckpt, data_root, split="valid", amp=True):
    """跑一遍官方通路并把 (概率, Study, 体位) 缓存成 npz，避免重复推理"""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = f"{Path(ckpt).parent.name}_{split}_{'fp16' if amp else 'fp32'}.npz"
    f = CACHE / key
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return z["p"], z["y"], z["sid"], z["vp"]

    model, device, ma, _ = load_model(Path(ckpt), amp=amp)
    ds = XrayDataset(data_root, split=split, size=ma["img_size"], train=False)
    df = pd.read_csv(Path(data_root) / f"{split}.csv", encoding="utf-8-sig",
                     dtype=str)
    vp_of = {}
    for r in df.itertuples():
        vp_of.setdefault(r.Study_id, r.ViewPosition or "NA")

    ps, ys, sids = [], [], []
    for rel, sid, y in ds.rows:
        ps.append(predict_file(model, device, ds.img_root / rel, ma["img_size"],
                               amp=amp))
        ys.append(y)
        sids.append(sid)
    p, y, sid = np.stack(ps), np.stack(ys), np.array(sids)
    vp = np.array([vp_of.get(s, "NA") for s in sid])
    np.savez_compressed(f, p=p, y=y, sid=sid, vp=vp)
    return p, y, sid, vp


def study_view(sid, vp):
    """每个 Study 取首张图的体位作为该 Study 的代表体位"""
    out = {}
    for s, v in zip(sid, vp):
        out.setdefault(s, v)
    return out


def reweighted_auc(y_stu, p_stu, stu_vp, w_by_view):
    """按体位重要性权重算加权 Macro-AUC（逐类加权 AUC 后取平均）。

    权重 w = P_test(体位) / P_valid(体位)，即把 valid 重加权成测试集的体位构成。
    """
    from sklearn.metrics import roc_auc_score
    w = np.array([w_by_view.get(v, 1.0) for v in stu_vp])
    aucs = []
    for k in range(y_stu.shape[1]):
        yk = y_stu[:, k]
        if yk.min() == yk.max():
            continue
        aucs.append(roc_auc_score(yk, p_stu[:, k], sample_weight=w))
    return float(np.mean(aucs)), np.array(aucs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    root = Path(args.data_root)
    test_vp = pd.read_csv(root / "test.csv", encoding="utf-8-sig", dtype=str)
    test_dist = test_vp.ViewPosition.fillna("NA").value_counts(normalize=True)

    print(f"[测试集体位构成] {dict(test_dist.round(3))}\n")

    for ckpt in args.ckpts:
        p, y, sid, vp = get_preds(ckpt, root, args.split, args.amp)
        y_stu, p_stu = aggregate_study(y, p, sid)
        sid_u = list(dict.fromkeys(sid))
        sv = study_view(sid, vp)
        stu_vp = np.array([sv[s] for s in sid_u])
        valid_dist = pd.Series(stu_vp).value_counts(normalize=True)

        base, _ = macro_auc(y_stu, p_stu)
        w_by_view = {v: float(test_dist.get(v, 0.0) / valid_dist.get(v, 1e-9))
                     for v in valid_dist.index}
        # 权重归一化到均值 1，避免整体缩放影响 AUC（AUC 对整体缩放不敏感，保险起见）
        scale = np.mean([w_by_view[v] for v in stu_vp])
        w_by_view = {k: v / scale for k, v in w_by_view.items()}
        rw, _ = reweighted_auc(y_stu, p_stu, stu_vp, w_by_view)

        print(f"=== {Path(ckpt).parent.name} ===")
        print(f"  valid 原始 Macro-AUC = {base:.4f}")
        print(f"  按 test 体位加权后     = {rw:.4f}  （差 {rw - base:+.4f}）")
        print(f"  {'体位':<8}{'Study 数':>8}{'占比':>8}{'权重':>7}{'该体位 Macro-AUC':>18}")
        for v in valid_dist.index:
            m = stu_vp == v
            if m.sum() < 20:
                continue
            a, _ = macro_auc(y_stu[m], p_stu[m])
            print(f"  {v:<8}{int(m.sum()):>8}{valid_dist[v]*100:>7.1f}%"
                  f"{w_by_view[v]:>7.2f}{a:>18.4f}")
        print()


if __name__ == "__main__":
    main()
