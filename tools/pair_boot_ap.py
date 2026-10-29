#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AP 组（test 权重 62.6%）的配对 bootstrap

动机：全体 Study AUC 上"融合 vs 单模型"不显著（P=90.7%），但 AP 组是短板
且占 test 权重 62.6%。若 AP 上的增益显著，融合就是真收益，只是被其他体位稀释了。

用法：
    python tools/pair_boot_ap.py --a v7_cnxT_320_light --b v2_b0_320_reg,v7_cnxT_320_light
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from data import VIEW_POSITIONS, dominant_view          # noqa: E402
from metrics import aggregate_study                     # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
from pair_boot import fast_auc                          # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"
VIEWS = ("AP", "PA", "LATERAL", "LL")


def load_spec(spec):
    tags = [t.strip() for t in spec.split(",") if t.strip()]
    ps, y, sid = [], None, None
    for t in tags:
        z = np.load(CACHE / f"{t}_valid_fp16.npz", allow_pickle=True)
        ps.append(z["p"].astype(np.float32))
        y = z["y"].astype(np.float32)
        sid = z["sid"]
    return np.mean(ps, axis=0), y, sid, tags


def study_views(sid, data_root):
    """图级真实体位（从 csv 重建）→ Study 主导体位"""
    df = pd.read_csv(Path(data_root) / "valid.csv", encoding="utf-8-sig", dtype=str)
    vp = df.ViewPosition.fillna("NA").str.strip().str.upper().values
    vp = np.where(np.isin(vp, VIEW_POSITIONS), vp, "NA")
    grp = pd.DataFrame({"sid": sid, "vp": vp}).groupby("sid", sort=False).vp.agg(
        lambda x: dominant_view(list(x)))
    return grp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--data-root", default=str(ROOT / "data/raw/cxr_first"))
    args = ap.parse_args()

    pa, ya, sid, ta = load_spec(args.a)
    pb, yb, _, tb = load_spec(args.b)
    assert np.array_equal(ya, yb)

    ya_s, pa_s = aggregate_study(ya, pa, sid)
    yb_s, pb_s = aggregate_study(yb, pb, sid)
    sid_stu = np.array(list(dict.fromkeys(sid)))
    grp = study_views(sid, args.data_root)
    vp_stu = np.array([grp[s] for s in sid_stu])

    df = pd.read_csv(Path(args.data_root) / "valid.csv", encoding="utf-8-sig", dtype=str)
    st2s = dict(zip(df.Study_id, df.Subject_id))
    subj = np.array([st2s[s] for s in sid_stu])
    uniq = np.unique(subj)

    print(f"数据：{len(sid_stu)} Study / {len(uniq)} 患者")

    boots = {}
    for v in VIEWS:
        k = vp_stu == v
        if k.sum() < 30:
            print(f"  [跳过] {v}，组内仅 {k.sum()} 个 Study")
            continue
        sub_idx = np.where(k)[0]
        sub_subj = subj[sub_idx]
        u = np.unique(sub_subj)
        g = {s: sub_idx[np.where(sub_subj == s)[0]] for s in u}
        a0 = fast_auc(ya_s[k], pa_s[k])
        b0 = fast_auc(yb_s[k], pb_s[k])
        rng = np.random.default_rng(7)
        dd, da, db = [], [], []
        for _ in range(args.n):
            pick = rng.choice(u, size=len(u), replace=True)
            idx = np.concatenate([g[s] for s in pick])
            m1 = fast_auc(ya_s[idx], pa_s[idx])
            m2 = fast_auc(yb_s[idx], pb_s[idx])
            if np.isnan(m1) or np.isnan(m2):
                continue
            da.append(m1)
            db.append(m2)
            dd.append(m2 - m1)
        dd, da, db = np.array(dd), np.array(da), np.array(db)
        lo, hi = np.percentile(dd, [2.5, 97.5])
        sig = "显著更差" if hi < 0 else ("显著更好" if lo > 0 else "不显著")
        print(f"\n=== {v} 组（{int(k.sum())} Study / {len(u)} 患者）===")
        print(f"  A {a0:.4f}  →  B {b0:.4f}   Δ {b0-a0:+.4f}")
        print(f"  各自 σ: {da.std():.4f} / {db.std():.4f}    Δ 的 σ: {dd.std():.4f}")
        print(f"  Δ 95% CI [{lo:+.4f}, {hi:+.4f}]   P(Δ>0) = {(dd>0).mean():.1%}   → {sig}")
        boots[v] = (b0 - a0, lo, hi)

    print("\n" + "=" * 60)
    print("A = " + "+".join(ta))
    print("B = " + "+".join(tb))


if __name__ == "__main__":
    main()
