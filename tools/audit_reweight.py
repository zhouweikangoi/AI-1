#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检验 study_view 的「分层加权」近似是否偏离「真实混合 AUC」。

问题：eval_pool.py 的 stratified() 算的是 Σ w_v · AUC_v，
但官方在 test 上是**把全部 Study 混在一起排一次序**，真 AUC ≠ 分层加权平均。
两者在「不同体位的预测分布不重叠」时会明显分叉。

做法：按 test 的 Study 级体位构成对 valid 的 Study 做**有放回分层重采样**，
重新聚合、重算混合 AUC，重复 N 次得到均值 ± 标准差。
这个值才是"若 test 是这样一个 Study 集合"的无偏估计。

输出对比：
  study        无加权（valid 原始构成）
  study_view   分层加权近似（现用选优口径）
  study_boot   分层重采样后的真实混合 AUC（新口径）
  线上          0.7650（实际）

用法：python tools/audit_reweight.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from metrics import aggregate_study, macro_auc  # noqa: E402

NAMES = ["纵隔心影增大", "气胸", "肺部实变", "肺炎", "肺水肿",
         "心影扩大", "肺不张", "肺部阴影", "胸腔积液", "无异常"]
ONLINE = 0.7650


def study_view_dist(path, level="study"):
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    df["ViewPosition"] = df.ViewPosition.fillna("NA")
    if level == "image":
        s = df.ViewPosition
    else:
        s = df.groupby("Study_id").ViewPosition.agg(lambda x: x.value_counts().idxmax())
    return s.value_counts(normalize=True).to_dict()


def stratified_vec(y, p, vp, target, min_n=20):
    vp = np.asarray(vp)
    num = den = 0.0
    detail = {}
    for v, w in target.items():
        k = vp == v
        if k.sum() < min_n:
            continue
        a, _ = macro_auc(y[k], p[k])
        if np.isnan(a):
            continue
        num += a * w
        den += w
        detail[v] = (a, int(k.sum()), w)
    return (num / den if den else np.nan), detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default="runs/audit/probs_valid.npy")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "data/raw/cxr_first/valid.csv",
                     encoding="utf-8-sig", dtype=str)
    df["ViewPosition"] = df.ViewPosition.fillna("NA")
    df["y"] = df.Predict_class.apply(
        lambda s: [1 if int(c) in set(int(x) for x in str(s).split(";") if x) else 0
                   for c in range(1, 11)])
    P = np.load(ROOT / args.probs)
    Y = np.array(df["y"].tolist(), dtype=np.float32)
    sid = df.Study_id.values

    # --- Study 级聚合 ---
    y_stu, p_stu = aggregate_study(Y, P, sid)
    g = pd.DataFrame({"sid": sid, "vp": df.ViewPosition.values}).groupby("sid", sort=False)
    vp_stu = g.vp.agg(lambda x: x.value_counts().idxmax()).to_numpy()
    n_imgs = g.size().to_numpy()
    assert len(vp_stu) == len(y_stu)

    tgt = study_view_dist(ROOT / "data/raw/cxr_first/test.csv", "study")
    tgt_img = study_view_dist(ROOT / "data/raw/cxr_first/test.csv", "image")
    print("valid Study 级体位构成:", {k: f"{v:.3f}" for k, v in
                                pd.Series(vp_stu).value_counts(normalize=True).items()})
    print("test  Study 级体位构成:", {k: f"{v:.3f}" for k, v in tgt.items()})

    a_stu, per = macro_auc(y_stu, p_stu)
    a_sv, det = stratified_vec(y_stu, p_stu, vp_stu, tgt)

    # --- 图级对照 ---
    a_img, _ = macro_auc(Y, P)
    vp_img = df.ViewPosition.values
    a_iv, det_i = stratified_vec(Y, P, vp_img, tgt_img)

    print("\n" + "=" * 80)
    print("[1] 三种口径对照")
    print("=" * 80)
    print(f"{'口径':<34}{'Macro-AUC':>12}")
    print(f"{'图级 无加权':<34}{a_img:>12.4f}")
    print(f"{'图级 分层加权（含跨层误差）':<34}{a_iv:>12.4f}")
    print(f"{'Study 级 无加权 (study)':<34}{a_stu:>12.4f}")
    print(f"{'Study 级 分层加权 (study_view)':<34}{a_sv:>12.4f}")
    print(f"{'线上实测':<34}{ONLINE:>12.4f}")

    print("\n分层明细（Study 级）：")
    print(f"{'体位':<10}{'valid n':>9}{'valid 占比':>11}{'test 目标':>11}"
          f"{'组内AUC':>10}{'加权贡献':>11}")
    vc = pd.Series(vp_stu).value_counts()
    for v, (a, n, w) in sorted(det.items(), key=lambda x: -x[1][2]):
        print(f"{v:<10}{n:>9}{n/len(vp_stu):>11.3f}{w:>11.3f}{a:>10.4f}{a*w:>11.4f}")

    # --- 分层有放回重采样 → 真实混合 AUC ---
    print("\n" + "=" * 80)
    print(f"[2] 分层重采样模拟（{args.n_boot} 次）→ 真实混合 AUC")
    print("=" * 80)
    rng = np.random.default_rng(args.seed)
    groups = {v: np.where(vp_stu == v)[0] for v in tgt}
    total = len(vp_stu)
    boots = []
    for b in range(args.n_boot):
        idx = []
        for v, w in tgt.items():
            pool = groups.get(v)
            if pool is None or len(pool) == 0:
                continue
            k = max(1, int(round(w * total)))
            idx.append(rng.choice(pool, size=k, replace=True))
        idx = np.concatenate(idx)
        a, _ = macro_auc(y_stu[idx], p_stu[idx])
        if not np.isnan(a):
            boots.append(a)
    boots = np.array(boots)
    print(f"重采样混合 AUC: {boots.mean():.4f} ± {boots.std():.4f}  "
          f"（5%~95%: {np.percentile(boots,5):.4f}~{np.percentile(boots,95):.4f}）")
    print(f"对比 study_view 分层近似: {a_sv:.4f}  →  偏差 {boots.mean()-a_sv:+.4f}")
    print(f"对比线上实测 {ONLINE:.4f}       →  偏差 {boots.mean()-ONLINE:+.4f}")
    print(f"\n结论：真实混合口径把 valid→线上的落差从 "
          f"{(ONLINE-a_sv):+.4f} 修正为 {(ONLINE-boots.mean()):+.4f}")

    # --- 各体位贡献分解：若 AP 组 AUC 提升到 PA 水平，整体能涨多少 ---
    print("\n" + "=" * 80)
    print("[3] 反事实：把 AP/LL 的组内 AUC 抬到 PA 水平，混合 Macro 能涨多少")
    print("=" * 80)
    a_pa = det.get("PA", (np.nan,))[0]
    base = boots.mean()
    for lift in ("AP", "LL"):
        if lift not in det:
            continue
        cur = det[lift][0]
        w = det[lift][2]
        gain = (a_pa - cur) * w
        print(f"  {lift}: 组内 {cur:.4f} → {a_pa:.4f}（权重 {w:.3f}）"
              f"  → 混合 Macro 约 {base + gain:+.4f}")
    print("\n注：这是上限估计。AP 组本身就更难（床旁片、图像质量差、病灶被设备遮挡），")
    print("    抬到 PA 水平不现实；但把 AP 从 0.754 提到 0.78 是有物理依据的目标。")


if __name__ == "__main__":
    main()
