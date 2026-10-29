#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用配对 bootstrap 重排模型池（以 v7 为基准）

为什么重排：`runs/pool_eval.csv` 的排名基于两点：(1) study_view，一个取决于
Study 内并列规则、跨度可达 0.014 的脆弱口径；(2) 独立比较，把共模噪声算进了差值。
本轮实测配对 bootstrap 能把 Δ 的 σ 从 0.018 压到 0.003~0.005（提升 4~6x），
足以分辨此前被判为"噪声内"的 0.002~0.004 差距，因此需要重排。

输出：按 Δ（相对基准）排序的表，含 95% CI 与 P(Δ>0)。

用法
----
    python tools/rank_models.py --base v7_cnxT_320_light --n 1000
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))
from metrics import aggregate_study  # noqa: E402
from pair_boot import fast_auc       # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"


def load_spec(spec):
    tags = [t.strip() for t in spec.split(",") if t.strip()]
    ps, y, sid = [], None, None
    for t in tags:
        z = np.load(CACHE / f"{t}_valid_fp16.npz", allow_pickle=True)
        ps.append(z["p"].astype(np.float32))
        y, sid = z["y"].astype(np.float32), z["sid"]
    return np.mean(ps, axis=0), y, sid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v7_cnxT_320_light")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--extra", default="",
                    help="额外要评的组合，逗号分隔的 spec，用 | 分隔多个：a+b|c+d")
    args = ap.parse_args()

    y, sid = None, None
    P = {}
    specs = [p.name.replace("_valid_fp16.npz", "")
             for p in sorted(CACHE.glob("*_valid_fp16.npz"))]
    for s in specs:
        p, y2, sid2 = load_spec(s)
        P[s] = p
        y, sid = y2, sid2

    # 组合候选
    if args.extra:
        for spec in args.extra.split("|"):
            spec = spec.strip()
            if not spec:
                continue
            p, _, _ = load_spec(spec)
            P["+".join(x.split("_")[0] for x in spec.split(","))] = p

    ya_s = {k: aggregate_study(y, v, sid) for k, v in P.items()}
    sid_stu = np.array(list(dict.fromkeys(sid)))

    df = pd.read_csv(ROOT / "data/raw/cxr_first/valid.csv", encoding="utf-8-sig", dtype=str)
    st2s = dict(zip(df.Study_id, df.Subject_id))
    subj = np.array([st2s[s] for s in sid_stu])
    uniq = np.unique(subj)
    grp = {s: np.where(subj == s)[0] for s in uniq}

    names = list(P.keys())
    base = args.base
    print(f"[基准] {base} ｜ {len(sid_stu)} Study / {len(uniq)} 患者 ｜ "
          f"{len(names)} 个候选 ｜ n={args.n}")

    # 一次重采样，同时算所有候选 —— 省时间，且保证配对严格一致
    rng = np.random.default_rng(7)
    draws = []
    for _ in range(args.n):
        idx = np.concatenate([grp[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        draws.append(idx)

    auc = {k: [] for k in names}
    for idx in draws:
        for k in names:
            ys, ps = ya_s[k]
            auc[k].append(fast_auc(ys[idx], ps[idx]))

    base_vals = np.array(auc[base])
    rows = []
    for k in names:
        v = np.array(auc[k])
        ok = ~(np.isnan(v) | np.isnan(base_vals))
        d = v[ok] - base_vals[ok]
        m = fast_auc(*ya_s[k])
        rows.append(dict(
            model=k,
            study=round(float(m), 4),
            delta=round(float(m - fast_auc(*ya_s[base])), 4),
            ci_lo=round(float(np.percentile(d, 2.5)), 4),
            ci_hi=round(float(np.percentile(d, 97.5)), 4),
            p_better=round(float((d > 0).mean()), 3),
            sigma_d=round(float(d.std()), 4),
        ))
    T = pd.DataFrame(rows).sort_values("delta", ascending=False)
    print()
    print(T.to_string(index=False))
    print("\n判读：ci_lo > 0 = 显著优于基准；ci_hi < 0 = 显著更差；"
          "CI 跨 0 = 无法区分")
    T.to_csv(ROOT / "runs" / "rank_pairboot.csv", index=False, encoding="utf-8-sig")
    print(f"[写出] runs/rank_pairboot.csv")


if __name__ == "__main__":
    main()
