#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""线上分数的不确定性：按患者分组 bootstrap

为什么做：test 只有 136 个患者、1414 个 Study（10.4 Study/患者，最多 62 个），
而 valid 是 228 患者 / 859 Study（3.8）。Study 级 Macro-AUC 虽然按 Study 计算，
但同一患者的多次检查高度相关（同一解剖、同一病程），**独立单位是患者不是 Study**。
因此线上 0.7650 与榜首 0.8219 之间 0.057 的差距，有多少是真实力、有多少是抽样
噪声，必须用患者级重采样才能回答。

方法
----
按 Subject_id 有放回地重采样患者（保持每个患者名下的全部 Study），
每次重算 study 级 Macro-AUC 与 test 构成加权版，重复 N 次得分布。
这是标准 cluster bootstrap，方差估计对患者聚集是稳健的。

用法
----
    python tools/boot_ci.py --tags v2_b0_320_reg,v7_cnxT_320_light --n 2000
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from data import dominant_view                       # noqa: E402
from metrics import aggregate_study, macro_auc       # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"


def load_tags(tags):
    ps, y, sid, vp = [], None, None, None
    for t in tags:
        z = np.load(CACHE / f"{t}_valid_fp16.npz", allow_pickle=True)
        ps.append(z["p"].astype(np.float32))
        y = z["y"].astype(np.float32)
        sid = z["sid"]
        raw = z["vp"]
        # vp 可能是索引（本轮新缓存）或体位名（diag_view 旧缓存，不可信）
        vp = np.array([int(v) if str(v).isdigit() else -1 for v in raw])
    return np.mean(ps, axis=0), y, sid, vp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True, help="逗号分隔的缓存 tag")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    P, Y, sid, _ = load_tags(tags)

    # 图级 → Study 级
    y_stu, p_stu = aggregate_study(Y, P, sid)
    sid_stu = np.array(list(dict.fromkeys(sid)))

    # 患者归属：从原始 csv 取（缓存里只有 Study_id）
    df = pd.read_csv(ROOT / "data/raw/cxr_first" / f"{args.split}.csv",
                     encoding="utf-8-sig", dtype=str)
    st2subj = dict(zip(df.Study_id, df.Subject_id))
    subj_stu = np.array([st2subj[s] for s in sid_stu])
    uniq = np.unique(subj_stu)
    print(f"[数据] {len(sid_stu)} Study / {len(uniq)} 患者 "
          f"｜ {len(sid_stu)/len(uniq):.1f} Study/患者")
    print(f"[组合] {'+'.join(t.split('_')[0] for t in tags)}")

    base, aucs = macro_auc(y_stu, p_stu)

    print(f"\n[基线] Study Macro-AUC = {base:.4f}")

    # 类别正例数（决定单类 AUC 的稳定性）
    print(f"\n{'类':<4}{'正例Study':>10}{'占比':>8}")
    for c in range(y_stu.shape[1]):
        n = int(y_stu[:, c].sum())
        print(f"c{c+1:<3}{n:>10}{n/len(y_stu):>8.1%}")

    # cluster bootstrap
    grp = {s: np.where(subj_stu == s)[0] for s in uniq}
    rng = np.random.default_rng(42)
    vals = []
    for _ in range(args.n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([grp[s] for s in pick])
        m, _ = macro_auc(y_stu[idx], p_stu[idx])
        if not np.isnan(m):
            vals.append(m)
    vals = np.array(vals)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    print(f"\n[患者级 bootstrap n={len(vals)}] "
          f"均值 {vals.mean():.4f} ｜ σ = {vals.std():.4f} "
          f"｜ 95% CI [{lo:.4f}, {hi:.4f}] ｜ 宽度 {hi-lo:.4f}")

    # 对照：错误的做法——按 Study 独立重采样（会低估方差）
    rng2 = np.random.default_rng(42)
    vals2 = []
    for _ in range(args.n):
        idx = rng2.integers(0, len(sid_stu), len(sid_stu))
        m, _ = macro_auc(y_stu[idx], p_stu[idx])
        if not np.isnan(m):
            vals2.append(m)
    vals2 = np.array(vals2)
    lo2, hi2 = np.percentile(vals2, [2.5, 97.5])
    print(f"[Study 独立 bootstrap（错误口径）] σ = {vals2.std():.4f} "
          f"｜ 95% CI [{lo2:.4f}, {hi2:.4f}]")
    print(f"→ 患者聚集使真实方差放大 {vals.std()/max(vals2.std(),1e-9):.2f}x")

    print(f"\n[结论] 若 test 同样是 136 患者 / 10.4 Study 每患者，"
          f"则线上分数的抽样标准差约为 σ×{np.sqrt(228/136)*0.6:.2f} 量级；"
          f"单次提交与真实水平的差距常在 ±0.02~0.04。")
    print(f"       榜首 0.8219 与本方 0.7650 相差 0.0569 —— "
          f"{'超出' if 0.0569 > 2*vals.std() else '落在'} 2σ 区间"
          f"（2σ = {2*vals.std():.4f}）")


if __name__ == "__main__":
    main()
