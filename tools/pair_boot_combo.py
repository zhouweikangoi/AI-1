#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""配对 bootstrap：支持单模型或"逗号分隔的组合"（取算术平均）

    python tools/pair_boot_combo.py --a v7_cnxT_320_light --b v2_b0_320_reg,v7_cnxT_320_light
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from metrics import aggregate_study  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
from pair_boot import fast_auc       # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"

def load_spec(spec):
    tags = [t.strip() for t in spec.split(",") if t.strip()]
    ps, y, sid = [], None, None
    for t in tags:
        z = np.load(CACHE / f"{t}_valid_fp16.npz", allow_pickle=True)
        ps.append(z["p"].astype(np.float32)); y = z["y"].astype(np.float32); sid = z["sid"]
    return np.mean(ps, axis=0), y, sid, tags

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--n", type=int, default=1500)
    args = ap.parse_args()
    pa, ya, sid, ta = load_spec(args.a)
    pb, yb, _, tb = load_spec(args.b)
    assert np.array_equal(ya, yb)
    ya_s, pa_s = aggregate_study(ya, pa, sid)
    yb_s, pb_s = aggregate_study(yb, pb, sid)
    sid_stu = np.array(list(dict.fromkeys(sid)))
    df = pd.read_csv(ROOT/"data/raw/cxr_first/valid.csv", encoding="utf-8-sig", dtype=str)
    st2s = dict(zip(df.Study_id, df.Subject_id))
    subj = np.array([st2s[s] for s in sid_stu]); uniq = np.unique(subj)
    aa, bb = fast_auc(ya_s, pa_s), fast_auc(yb_s, pb_s)
    print(f"A = {'+'.join(ta):<34} {aa:.4f}")
    print(f"B = {'+'.join(tb):<34} {bb:.4f}")
    print(f"Δ = B − A = {bb-aa:+.4f}")
    grp = {s: np.where(subj == s)[0] for s in uniq}
    rng = np.random.default_rng(7); dd, da, db = [], [], []
    for _ in range(args.n):
        idx = np.concatenate([grp[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        m1, m2 = fast_auc(ya_s[idx], pa_s[idx]), fast_auc(yb_s[idx], pb_s[idx])
        if np.isnan(m1) or np.isnan(m2): continue
        da.append(m1); db.append(m2); dd.append(m2-m1)
    dd, da, db = np.array(dd), np.array(da), np.array(db)
    lo, hi = np.percentile(dd, [2.5, 97.5])
    print(f"\n各自 σ: A {da.std():.4f}  B {db.std():.4f}  ｜ Δ 的 σ {dd.std():.4f}"
          f"  (分辨率提升 {da.std()/max(dd.std(),1e-9):.1f}x)")
    print(f"Δ 95% CI [{lo:+.4f}, {hi:+.4f}]   P(Δ>0) = {(dd>0).mean():.1%}")
    print("判定：" + ("B 显著更好" if lo>0 else ("B 显著更差" if hi<0 else "不显著")))
if __name__ == "__main__":
    main()
