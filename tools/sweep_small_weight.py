#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""零成本扫描：给「弱但异构」的第 4 成员一个小权重，能否超过 #17 的等权三成员。

背景
----
`54` / `tools/fuse_search.py` 测过加权融合（步长 0.1）与秩平均，结论「等权最优、
+0.0001 属噪声」，但那是 **v7 / v10 / v31 这类强度相当的成员池内部的权重分配**。
chain43 出现了新形态：`v104`（LAION-2B CLIP B/16）单模 0.7939，比 v72 低 0.0137，
但作为**等权第 4 成员** Δ 仅 −0.0000（几乎中性）。

加权融合的收益/损失阶数不同：多样性收益 ~O(w)，稀释损失 ~O(w²)。
因此等权 w=0.25 处 Δ≈0 **不能推出** w→0 处导数为负。
本脚本扫 w ∈ [0, 0.30]，看是否存在正的局部增益。

口径
----
只用 `runs/.cache_valid_pred/` 里已经存在的唯一通路缓存，不训练、不推理、不改任何产物。
p = (1-w) * mean(base3) + w * p_student，再走 `aggregate_study` + `macro_auc`，
与 `kd_eval.py` / `tools/sweep_members.py` 完全同一口径。

⚠️ 解释边界
在 valid（859 Study）上挑 w 有过拟合风险，且 #18 已标定「本地 Δ≈0 的异构成员
在线上 gap 可能反向」。这里只回答「本地是否存在结构性正增益」，不等于线上会涨。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "code")
from metrics import aggregate_study, macro_auc

CACHE = Path("runs/.cache_valid_pred")
BASE = ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]

STUDENTS = {
    "v104 CLIP-B/16 LAION": "v104_clip_b16_laion_20ep_s33",
    "v105 DINOv2-B/14": "v105_dinov2_b14_lvd_20ep_s33",
    "v103 CLIP-B/32 (WIT)": "v103_clip_b32_clipnorm_20ep_s33",
    "v99 标签平滑": "v99_cnxT_320_ls05_s33",
    "v90 KD@448": "v90_kd448_s44",
    "v34 strong_aug": "v34_strong384",
    "v2_b0 #18 弱成员": "v2_b0_320_reg",
    "v72@448 FixRes": "v72_cnxT_320_ema_auc_s33@448",
}


def load(name):
    f = CACHE / (name + "_valid_fp16.npz")
    if not f.is_file():
        return None
    z = np.load(f)
    return z["p"].astype(np.float64), z["y"].astype(np.float64), z["sid"]


def score(p, Y, SID):
    ys, ps = aggregate_study(Y, p, list(SID))
    return float(macro_auc(ys, ps)[0])


def main():
    ps = []
    for n in BASE:
        r = load(n)
        if r is None:
            raise SystemExit(f"缺基线缓存 {n}")
        ps.append(r[0])
        Y, SID = r[1], r[2]
    base = np.mean(ps, 0)
    b = score(base, Y, SID)
    print("基线 #17 三成员等权 = %.6f" % b)
    print()
    print("%-24s %8s %8s %10s %8s %8s" %
          ("学生", "单模", "w*", "最好Δ", "@w=.10", "@w=.25(等权4)"))

    rows = []
    ws = np.concatenate([np.arange(0.0, 0.301, 0.005)])
    for label, name in STUDENTS.items():
        r = load(name)
        if r is None:
            print("%-24s  (无缓存，跳过)" % label)
            continue
        p, _, _ = r
        solo = score(p, Y, SID)
        deltas = []
        for w in ws:
            deltas.append(score((1 - w) * base + w * p, Y, SID) - b)
        i = int(np.argmax(deltas))
        wstar = ws[i]
        dstar = deltas[i]
        j10 = int(np.argmin(np.abs(ws - 0.10)))
        j25 = int(np.argmin(np.abs(ws - 0.25)))
        rows.append((label, solo, wstar, dstar, deltas[j10], deltas[j25]))
        print("%-24s %8.4f %8.3f %+10.6f %+8.6f %+8.6f" %
              (label, solo, wstar, dstar, deltas[j10], deltas[j25]))

    print()
    print("=== 结论性数字 ===")
    pos = [r for r in rows if r[3] > 0]
    print("  存在正增益的学生数: %d / %d" % (len(pos), len(rows)))
    if pos:
        best = max(pos, key=lambda r: r[3])
        print("  最大 Δ = %+.6f  (%s, w*=%.3f)" % (best[3], best[0], best[2]))
        print("  注意：在 859 Study 的 valid 上挑 w 有过拟合风险；")
        print("        且 #18 已标定「本地 Δ≈0 的异构成员在线上 gap 可能反向」。")
    else:
        print("  全部 ≤ 0 → 小权重不产生结构性增益，成员轴再无未测角落。")

    # 相关性与逐类互补（只对新两个强预训练 run）
    print()
    print("=== 相关性（与 base3 平均概率 / 与 v72）===")
    v72 = ps[1]
    for label in ["v104 CLIP-B/16 LAION", "v105 DINOv2-B/14", "v2_b0 #18 弱成员"]:
        name = STUDENTS[label]
        r = load(name)
        if r is None:
            continue
        p = r[0]
        c = lambda x, y: float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
        print("  %-24s  vs base3 %.4f   vs v72 %.4f" %
              (label, c(p, base), c(p, v72)))


if __name__ == "__main__":
    main()
