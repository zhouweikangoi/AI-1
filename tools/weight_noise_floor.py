#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""给 sweep_small_weight 的正增益定噪声地板 + 配对 bootstrap 置信区间。

为什么必须做
------------
`120` 里我用「Δ SD≈0.0008、111 次取 max 的噪声期望≈+0.0009」否掉了成员扫描的
+0.0007。`sweep_small_weight.py` 现在报 8/8 学生都有正增益、最大 +0.000512，
如果对它换一把尺子直接当收益，就是双标。本项目 `103` 的结论是
「配对 SE 是谱不是数」，所以必须用**同一批 valid 缓存**实测地板。

两层检验
--------
A. 零假设（残差置换）：r = p_student - p_base，把 r 按 Study 随机整体搬位，
   p_null = p_base + r_perm。它保留残差的幅度/分布/与 base 的相关结构，
   但破坏「该残差与该 Study 标签的对应」→ 不含任何独立信息。
   对 p_null 走同样的 w 网格取 max Δ，重复 N 次 → 得到**选择噪声地板**。
B. 配对 bootstrap：对 Study 级 (ys, ps) 重采样，给实测 Δ(w*) 的 95% CI。
   注意这只量 valid 抽样波动，**不量** valid→test 的域偏移（#18 已证实反向）。

判定
----
实测 max Δ 若落在零分布的高分位之外（p<0.05）且 bootstrap CI 不含 0，
才算「本地结构性正增益」；否则一律记为选择噪声。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "code")
from metrics import aggregate_study, macro_auc

CACHE = Path("runs/.cache_valid_pred")
BASE = ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]
STUDENTS = {
    "v2_b0(#18 弱成员)": "v2_b0_320_reg",
    "v72@448 FixRes": "v72_cnxT_320_ema_auc_s33@448",
    "v104 CLIP-B/16": "v104_clip_b16_laion_20ep_s33",
    "v99 标签平滑": "v99_cnxT_320_ls05_s33",
}
WS = np.arange(0.0, 0.301, 0.005)
N_PERM = 120
N_BOOT = 400
rng = np.random.default_rng(20261107)


def load(name):
    z = np.load(CACHE / (name + "_valid_fp16.npz"))
    return z["p"].astype(np.float64), z["y"].astype(np.float64), z["sid"]


def study_arrays(p, Y, SID):
    ys, ps = aggregate_study(Y, p, list(SID))
    return np.asarray(ys), np.asarray(ps)


def auc(ys, ps):
    return float(macro_auc(ys, ps)[0])


def main():
    ps = [load(n)[0] for n in BASE]
    Y, SID = load(BASE[0])[1], load(BASE[0])[2]
    base = np.mean(ps, 0)
    ys0, ps0 = study_arrays(base, Y, SID)
    b = auc(ys0, ps0)
    print("基线 #17 = %.6f  | w 网格 %d 点 (0~0.30) | 置换 %d 次 | bootstrap %d 次"
          % (b, len(WS), N_PERM, N_BOOT))
    print()

    # Study 分组信息（按 Study 整体搬位残差）。
    # 各 Study 图数不同（1~3 张），所以先在 Study 级取残差均值，再广播回该 Study
    # 的所有行 —— 形状一致，且保留「同一 Study 内共享同一残差」的结构。
    sids = np.asarray(SID)
    uniq = np.unique(sids)
    rows_list = [np.where(sids == s)[0] for s in uniq]
    n_study = len(uniq)

    print("%-22s %9s %9s %11s %11s %9s %s"
          % ("学生", "实测maxΔ", "w*", "零分布均值", "零分布P95", "p值", "bootstrap 95%CI"))
    for label, name in STUDENTS.items():
        p, _, _ = load(name)
        r = p - base                              # (n_img, 10) 残差

        def best_delta(cand):
            out = []
            for w in WS:
                ys, pp = study_arrays((1 - w) * base + w * cand, Y, SID)
                out.append(auc(ys, pp) - b)
            return int(np.argmax(out)), np.asarray(out)

        i_real, deltas = best_delta(p)
        real, wstar = float(deltas[i_real]), WS[i_real]

        # --- A. 残差置换零分布 ---
        rs = np.stack([r[rows].mean(0) for rows in rows_list])   # (n_study, 10)
        nulls = []
        for _ in range(N_PERM):
            order = rng.permutation(n_study)
            rp = np.empty_like(r)
            for dst, src in enumerate(order):
                rp[rows_list[dst]] = rs[src]
            i_n, dn = best_delta(base + rp)
            nulls.append(float(dn[i_n]))
        nulls = np.asarray(nulls)
        pval = float((nulls >= real).mean())
        mean_n, p95_n = float(nulls.mean()), float(np.percentile(nulls, 95))

        # --- B. 配对 bootstrap 于实测 w* ---
        ys_r, ps_r = study_arrays((1 - wstar) * base + wstar * p, Y, SID)
        n = len(ys0)
        boots = []
        for _ in range(N_BOOT):
            ix = rng.integers(0, n, n)
            boots.append(auc(ys_r[ix], ps_r[ix]) - auc(ys0[ix], ps0[ix]))
        lo, hi = np.percentile(boots, [2.5, 97.5])

        print("%-22s %+9.6f %9.3f %+11.6f %+11.6f %9.3f  [%+.6f, %+.6f]"
              % (label, real, wstar, mean_n, p95_n, pval, lo, hi))

    print()
    print("判读：p<0.05 且 CI 不含 0 才算结构性正增益；")
    print("      即便成立，也只说明**本地**有增益，#18 已证实本地≈0 的异构成员在线上 gap 可反向。")


if __name__ == "__main__":
    main()
