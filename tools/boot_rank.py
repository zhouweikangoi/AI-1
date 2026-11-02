#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""候选排名稳定性：Study 级 bootstrap 重采样，看"最高分"到底有多稳。

为什么要做
----------
`candidates.tsv` 里 9 个候选的本地分只差 0.0011（0.8112~0.8123），
而 859 个 Study 的重采样噪声比这个大得多。如果排名频繁翻动，
那"每天发最高分"就是伪策略，应改成"最大覆盖"（每天换不同成员组合）。

方法
----
有放回抽 859 个 Study（患者级独立性不做额外处理，与 `pair_boot.py` 口径一致），
每次重算各候选的 macro AUC，统计：
  1. 每个候选排第 1 / 第 2 / … 的频率
  2. 点估计第 1 名的夺冠率
  3. 配对差（候选 − 冠军）的均值、sd、P(反超)

用法
----
    python tools/boot_rank.py                  # 默认 1000 次
    python tools/boot_rank.py --reps 2000
    python tools/boot_rank.py --extra "v7_cnxT_320_light,v40_384ema_s12@448,fixres_v31_448"

输出耗时约 0.18 秒/次/候选（859 Study × 10 类），1000 次 × 10 候选约 3 分钟。
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

_spec = importlib.util.spec_from_file_location("fs", ROOT / "tools" / "fuse_search.py")
_fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fs)

from metrics import macro_auc  # noqa: E402


def get_order():
    for name in ("path_B_320_448", "ref_v7_v31auc", "v7_cnxT_320_light"):
        d = _fs.load(name)
        if d is not None:
            return list(dict.fromkeys(d[2].tolist()))
    raise SystemExit("!! 找不到 valid 缓存做对齐基准")


def study_of(name, order):
    d = _fs.load(name)
    if d is None:
        return None
    p, y, sid = d
    return _fs.study_level(p, y, sid, order)


def build(members, order):
    ps = []
    for m in members:
        r = study_of(m, order)
        if r is None:
            return None
        ps.append(r[0])
    return np.mean(ps, axis=0)


def read_candidates(order):
    """从 runs/candidates.tsv 读 9 个日历候选"""
    out = {}
    tsv = ROOT / "runs" / "candidates.tsv"
    if not tsv.exists():
        return out
    for line in tsv.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.startswith("date"):
            continue
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        pairs = [m.split("::")[1] for m in parts[3].split() if "::" in m]
        P = build(pairs, order)
        if P is not None:
            out[parts[1]] = P
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--extra", default=None,
                    help="额外候选，逗号分隔的成员缓存名，结果记作 EXTRA")
    args = ap.parse_args()

    order = get_order()
    N = len(order)
    cands = read_candidates(order)

    if args.extra:
        P = build([x.strip() for x in args.extra.split(",")], order)
        if P is not None:
            cands["EXTRA"] = P

    if not cands:
        raise SystemExit("!! 没有可用的候选（先跑 cache_valid_pred.py）")

    Y = study_of("v7_cnxT_320_light", order)[1]
    point = {k: macro_auc(Y, P)[0] for k, P in cands.items()}

    print("候选 %d 个 / %d 个 Study / reps=%d\n" % (len(cands), N, args.reps))
    for k in sorted(point, key=point.get, reverse=True):
        print("  %-24s %.4f" % (k, point[k]))

    names = list(cands)
    rng = np.random.default_rng(args.seed)
    rank_hist = {n: np.zeros(len(names) + 1, dtype=int) for n in names}
    first_cnt = {n: 0 for n in names}
    scores_all = {n: np.empty(args.reps) for n in names}
    nan_cnt = 0

    t0 = time.time()
    for r in range(args.reps):
        idx = rng.integers(0, N, N)
        sc, bad = {}, False
        for n in names:
            v = macro_auc(Y[idx], cands[n][idx])[0]
            if np.isnan(v):
                bad = True
                break
            sc[n] = v
            scores_all[n][r] = v
        if bad:
            nan_cnt += 1
            continue
        rk = sorted(names, key=lambda x: -sc[x])
        for pos, n in enumerate(rk):
            rank_hist[n][pos + 1] += 1
        first_cnt[rk[0]] += 1

    valid = args.reps - nan_cnt
    print("\n完成：有效 %d / NaN %d，耗时 %.0f 秒\n" % (valid, nan_cnt, time.time() - t0))

    hdr = "%-24s %6s %6s %6s %6s %7s %9s" % ("候选", "1st", "2nd", "3rd", "4th", "5th+", "点估计")
    print(hdr)
    print("-" * len(hdr))
    for n in sorted(names, key=lambda x: -first_cnt[x]):
        rh = rank_hist[n]
        print("%-24s %6d %6d %6d %6d %7d %9.4f"
              % (n, rh[1], rh[2], rh[3], rh[4], rh[5:].sum(), point[n]))

    champ = max(point, key=point.get)
    print("\n点估计第 1 名：%s（%.4f）" % (champ, point[champ]))
    print("  重采样中夺冠：%d/%d = %.1f%%" % (first_cnt[champ], valid, 100.0 * first_cnt[champ] / valid))

    top3 = sorted(point, key=point.get, reverse=True)[:3]
    s = sum(first_cnt[n] for n in top3)
    print("  点估计前 3 名合计夺冠 %.1f%%（另 %.1f%% 被第 4 名及以后拿走）"
          % (100.0 * s / valid, 100.0 - 100.0 * s / valid))

    print("\n=== 配对差（对照点估计第 1 名，负=更差）===")
    base = scores_all[champ][:valid]
    spread = max(point.values()) - min(point.values())
    for n in sorted(names, key=lambda x: -point[x])[1:]:
        d = scores_all[n][:valid] - base
        print("  %-24s 均值 %+7.4f  sd %.4f  2sd %.4f  P(反超) %5.1f%%"
              % (n, d.mean(), d.std(ddof=1), 2 * d.std(ddof=1), 100.0 * (d > 0).mean()))

    print("\n候选间点估计极差：%.4f" % spread)
    print("→ 极差 / 配对 2sd ≈ 1/%.1f（比值 < 1 说明排序在噪声内，追最高分无意义）"
          % ((2 * np.mean([(scores_all[n][:valid] - base).std(ddof=1) for n in names if n != champ])) / max(spread, 1e-9)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
