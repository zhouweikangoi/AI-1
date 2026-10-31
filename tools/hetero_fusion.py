#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""异构融合检验：融合饱和到底是因为"同族"，还是因为"融合本身没用"？

背景
----
`06-实验台账` §42 用 4 个成员 × 10 组合证伪了"扩大融合"：最优 0.8108，只比双模
0.8102 高 0.0006，两两相关 0.888–0.954。但那 4 个成员**全是 convnext_tiny + IN-1K**，
是同一模型的四种抖动。

`23` 号 §（第 561 行）因此留了一个口子：
    「'融合饱和'只证明了同族饱和。真正异构（不同预训练数据）的成员我们没测过，
      因为手上没有。」

其实手上有 —— `v13` 是 convnext_tiny + **ImageNet-12K**，`v6` 是 **resnet50**，
`v2`/`v1` 是 **efficientnet_b0**。它们的 valid 预测全都缓存在
`runs/.cache_valid_pred/`，**零 GPU** 就能算。

本脚本回答三个问题：
  1. 异构成员与 v7 的相关性，是不是真的比同族低？
  2. 异构融合的溢价，是不是真的比同族高？
  3. 如果是 —— 那 BiT-M（IN-21K）作为更强的异构成员，即使单模更差，也可能有融合价值。

用法
----
    python tools/hetero_fusion.py
    python tools/hetero_fusion.py --boot 800     # 加患者级 bootstrap

口径
----
与 code/predict.py 一致：Study 内均值聚合 → 逐类 AUC → macro。
相关性报两个：全类展平的 Pearson，和**逐类 AUC 的秩相关**（后者更贴近评分，但
10 个点太少；所以主看 Pearson，秩相关仅作旁证）。
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"

# 成员的"预训练数据 + 架构"标签 —— 判断同族/异构的唯一依据
FAMILY = {
    "v7_cnxT_320_light":        ("convnext_tiny", "IN-1K",  "同族基准"),
    "v10_cnxT_384_ema":         ("convnext_tiny", "IN-1K",  "同族"),
    "v25b_320_ema":             ("convnext_tiny", "IN-1K",  "同族"),
    "v26b_cap12":               ("convnext_tiny", "IN-1K",  "同族"),
    "v24_cnxT_384":             ("convnext_tiny", "IN-1K",  "同族"),
    "v3_cnxT_320":              ("convnext_tiny", "IN-1K",  "同族"),
    "v5_cnxT_320_ap":           ("convnext_tiny", "IN-1K",  "同族"),
    "v19_cnxT_320_viewcond":    ("convnext_tiny", "IN-1K",  "同族"),
    "v17_cnxT_320_focal":       ("convnext_tiny", "IN-1K",  "同族"),
    "v18_cnxT_320_aucmargin":   ("convnext_tiny", "IN-1K",  "同族"),
    "v20_cnxT_320_mixup":       ("convnext_tiny", "IN-1K",  "同族"),
    "v22_v7seed1":              ("convnext_tiny", "IN-1K",  "同族/异种子"),
    "v22_v7seed2":              ("convnext_tiny", "IN-1K",  "同族/异种子"),
    "v22_v7seed3":              ("convnext_tiny", "IN-1K",  "同族/异种子"),
    "FIX_v7_384":               ("convnext_tiny", "IN-1K",  "同族/变分辨率"),
    "v13_cnxT_320_in12k":       ("convnext_tiny", "IN-12K", "★异构：预训练数据"),
    "v6_r50_320_view":          ("resnet50",      "IN-1K",  "★异构：架构"),
    "v2_b0_320_reg":            ("efficientnet_b0", "IN-1K", "★异构：架构"),
    "v1_b0_320_pre":            ("efficientnet_b0", "IN-1K", "★异构：架构"),
    "v21_cnxB_320":             ("convnext_base", "IN-1K",  "★异构：架构/容量"),
}


def load(name):
    f = CACHE / f"{name}_valid_fp16.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return dict(p=z["p"], y=z["y"], sid=z["sid"])


def study_level(d):
    """图级 → Study 级（与 predict.py 同口径）。返回 (y_stu, p_stu, sid_stu)"""
    sid_u, inv = np.unique(d["sid"], return_inverse=True)
    y_stu, p_stu = aggregate_study(d["y"], d["p"], d["sid"])
    return y_stu, p_stu, sid_u, inv


def score(d):
    y, p, _, _ = study_level(d)
    a, _ = macro_auc(y, p)
    return a, y, p


def corr(p1, p2):
    """展平后的 Pearson。逐类算再平均，避免高阳性率类主导"""
    rs = []
    for k in range(p1.shape[1]):
        a, b = p1[:, k], p2[:, k]
        if a.std() < 1e-9 or b.std() < 1e-9:
            continue
        rs.append(np.corrcoef(a, b)[0, 1])
    return float(np.mean(rs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=0, help="患者级 bootstrap 次数（0=不算）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    data, table = {}, []
    for name in FAMILY:
        d = load(name)
        if d is None:
            continue
        a, y, p = score(d)
        data[name] = dict(d=d, auc=a, y=y, p=p)
        arch, pret, note = FAMILY[name]
        table.append((name, arch, pret, note, a))

    table.sort(key=lambda r: -r[4])
    print("=" * 78)
    print("单模 valid Study macro-AUC（缓存预测，零 GPU）")
    print("=" * 78)
    print(f"{'成员':28s} {'架构':16s} {'预训练':8s} {'AUC':>7s}  备注")
    for n, arch, pret, note, a in table:
        print(f"{n:28s} {arch:16s} {pret:8s} {a:7.4f}  {note}")

    # ---------- 两两融合（等权） ----------
    print()
    print("=" * 78)
    print("两两融合（等权）—— 溢价 = 融合 − 较强单模")
    print("=" * 78)
    base = "v7_cnxT_320_light"
    rows = []
    for other in data:
        if other == base:
            continue
        yb, pb = data[base]["y"], data[base]["p"]
        yo, po = data[other]["y"], data[other]["p"]
        assert (yb == yo).all(), "两个缓存的 Study 顺序不一致"
        a_f, _ = macro_auc(yb, 0.5 * (pb + po))
        a_b = data[base]["auc"]
        a_o = data[other]["auc"]
        r = corr(pb, po)
        rows.append((other, a_o, a_f, a_f - max(a_b, a_o), r, FAMILY[other][2]))
    rows.sort(key=lambda r: -r[3])
    print(f"{'与 v7 配对':28s} {'该模单模':>8s} {'融合':>8s} {'溢价':>8s} {'相关':>7s}  类型")
    for n, a_o, a_f, dlt, r, pret in rows:
        flag = "  ←异构" if pret != "IN-1K" else ""
        print(f"{n:28s} {a_o:8.4f} {a_f:8.4f} {dlt:+8.4f} {r:7.3f}  {pret}{flag}")

    # ---------- 分组汇总 ----------
    print()
    print("=" * 78)
    print("分组：同族 vs 异构")
    print("=" * 78)
    for tag, cond in [("同族（cnxT + IN-1K）", lambda p: p == "IN-1K"),
                      ("异构（换预训练数据）", lambda p: p == "IN-12K"),
                      ("异构（换架构）", lambda p: p not in ("IN-1K", "IN-12K"))]:
        sub = [r for r in rows if cond(FAMILY[r[0]][1])]
        if not sub:
            continue
        print(f"{tag:24s} n={len(sub):2d}  平均溢价 {np.mean([r[3] for r in sub]):+.4f}"
              f"  平均相关 {np.mean([r[4] for r in sub]):.3f}"
              f"  最好 {max(r[3] for r in sub):+.4f}（{max(sub, key=lambda r: r[3])[0]}）")

    # ---------- 三方组合 ----------
    print()
    print("=" * 78)
    print("v7 + 同族 + 异构 三方组合（等权）")
    print("=" * 78)
    others = [n for n in data if n != base]
    tri = []
    for a, b in itertools.combinations(others, 2):
        ya = data[a]["y"]
        if not (ya == data[base]["y"]).all():
            continue
        p = (data[base]["p"] + data[a]["p"] + data[b]["p"]) / 3.0
        s, _ = macro_auc(ya, p)
        tri.append((a, b, s))
    tri.sort(key=lambda r: -r[2])
    for a, b, s in tri[:10]:
        print(f"  v7 + {a:26s} + {b:26s} = {s:.4f}  ({s - max(data[base]['auc'], data[a]['auc'], data[b]['auc']):+.4f})")

    if args.boot:
        print()
        print("=" * 78)
        print(f"患者级 bootstrap（B={args.boot}）：v7 vs v7+异构 的配对差值")
        print("=" * 78)
        # 患者级重采样：从 sid 前缀推 patient（subject_xxx）
        sid = data[base]["d"]["sid"]
        pat = np.array([s.split("/")[0] if "/" in s else s for s in sid])
        upat = np.unique(pat)
        idx_of = {p: np.where(pat == p)[0] for p in upat}
        for other in ["v13_cnxT_320_in12k", "v6_r50_320_view", "v10_cnxT_384_ema"]:
            if other not in data:
                continue
            y = data[base]["y"]
            pb, po = data[base]["p"], data[other]["p"]
            diffs = []
            for _ in range(args.boot):
                pick = rng.choice(len(upat), len(upat), replace=True)
                rows_i = np.concatenate([idx_of[upat[i]] for i in pick])
                # 图级重采样后要重新聚合到 Study
                sids = sid[rows_i]
                yy, pp = pd.DataFrame(y[rows_i]), None
                dfb = pd.DataFrame(pb[rows_i]); dfo = pd.DataFrame(po[rows_i])
                dfb["sid"] = sids; dfo["sid"] = sids
                dfb["y"] = [tuple(map(int, r)) for r in y[rows_i]]
                g = dfb.groupby("sid", sort=False)
                a_s, _ = macro_auc(np.array(g["y"].first().tolist(), dtype=np.float32),
                                   g[[c for c in dfb.columns if isinstance(c, int)]].mean().to_numpy())
                g2 = dfo.assign(sid=sids).groupby("sid", sort=False)
                p2 = 0.5 * (dfb.groupby("sid", sort=False)[list(range(10))].mean().to_numpy()
                            + dfo.groupby("sid", sort=False)[list(range(10))].mean().to_numpy())
                b_s, _ = macro_auc(np.array(g["y"].first().tolist(), dtype=np.float32), p2)
                diffs.append(b_s - a_s)
            diffs = np.array(diffs)
            print(f"  v7 → v7+{other:24s} Δ={np.nanmean(diffs):+.4f} "
                  f"[{np.nanpercentile(diffs,2.5):+.4f}, {np.nanpercentile(diffs,97.5):+.4f}] "
                  f"P(>0)={np.nanmean(diffs > 0)*100:.1f}%")


if __name__ == "__main__":
    main()
