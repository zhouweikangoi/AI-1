#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""体位 × 类别 交叉分析 —— 定位"同一标签打到不同体位"造成的结构性噪声。

回答三个问题：
 1. 各类病变在不同体位上的正例率差多少（AP 心影放大效应是否可见）
 2. 同 Study 内 AP+LAT 共享标签时，有多少"图级"标签是可疑的
 3. train→test 的体位构成漂移会让各类别有效正例率变化多少
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "cxr_first"
OUT = ROOT / "runs" / "audit"
OUT.mkdir(parents=True, exist_ok=True)

NAMES = {
    1: "纵隔心影增大", 2: "气胸", 3: "肺部实变", 4: "肺炎", 5: "肺水肿",
    6: "心影扩大", 7: "肺不张", 8: "肺部阴影", 9: "胸腔积液", 10: "无异常",
}


def load(split):
    df = pd.read_csv(RAW / f"{split}.csv", dtype=str)
    df["ViewPosition"] = df["ViewPosition"].fillna("nan")
    if "Predict_class" in df.columns:
        df["labels"] = df["Predict_class"].apply(
            lambda s: {int(x) for x in str(s).replace(" ", "").split(";") if x})
    return df


def sec(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def main():
    tr, va, te = load("train"), load("valid"), load("test")

    sec("[1] train 中各体位 × 各类别正例率")
    vps = ["PA", "AP", "LATERAL", "LL", "nan"]
    tab = {}
    for vp in vps:
        sub = tr[tr.ViewPosition == vp]
        if len(sub) == 0:
            continue
        tab[vp] = {NAMES[c]: (sub.labels.apply(lambda s: c in s).mean(), len(sub))
                   for c in range(1, 11)}
    hdr = f"{'类别':<14}{'n':>7}"
    for vp in tab:
        hdr += f"{vp:>10}"
    print(hdr)
    print("-" * len(hdr))
    print(f"{'图像数':<14}{len(tr):>7}" + "".join(f"{tab[vp][NAMES[1]][1]:>10}" for vp in tab))
    for c in range(1, 11):
        row = f"{NAMES[c]:<14}{'':>7}"
        for vp in tab:
            row += f"{tab[vp][NAMES[c]][0]:>10.4f}"
        print(row)

    sec("[2] 体位间正例率极差（结构性噪声强度的直接量）")
    print(f"{'类别':<14}{'PA':>9}{'AP':>9}{'LAT':>9}{'AP−PA':>10}{'相对差':>10}")
    rows = []
    for c in range(1, 11):
        pa = tab.get("PA", {}).get(NAMES[c], (np.nan,))[0]
        ap = tab.get("AP", {}).get(NAMES[c], (np.nan,))[0]
        la = tab.get("LATERAL", {}).get(NAMES[c], (np.nan,))[0]
        d = ap - pa
        rel = d / pa if pa and not np.isnan(pa) else np.nan
        print(f"{NAMES[c]:<14}{pa:>9.4f}{ap:>9.4f}{la:>9.4f}{d:>10.4f}{rel:>9.1%}")
        rows.append({"class": c, "name": NAMES[c], "pa": pa, "ap": ap,
                     "lateral": la, "ap_minus_pa": d, "rel": rel})
    pd.DataFrame(rows).to_csv(OUT / "view_class_rate.csv", index=False)

    sec("[3] 同 Study 多体位共享标签 → 图级可疑标签规模")
    g = tr.groupby("Study_id")
    multi_view = 0
    lateral_in_mixed = 0
    total_lateral = 0
    # 只在正位可见、侧位难判的类别（气胸/实变/肺炎/肺不张/肺部阴影/胸腔积液）
    hard_on_lat = {2, 3, 4, 7, 8, 9}
    sus = 0
    sus_detail = {NAMES[c]: 0 for c in hard_on_lat}
    for sid, sub in g:
        vs = set(sub.ViewPosition)
        if len(vs - {"nan"}) > 1:
            multi_view += 1
        lat = sub[sub.ViewPosition == "LATERAL"]
        if len(lat) and len(sub) > len(lat):
            lateral_in_mixed += len(lat)
            labs = set(lat.iloc[0]["labels"])
            hit = labs & hard_on_lat
            if hit:
                sus += len(lat)
                for c in hit:
                    sus_detail[NAMES[c]] += len(lat)
        total_lateral += len(lat)

    print(f"含 ≥2 种体位的 Study: {multi_view} / {len(g)} ({multi_view/len(g):.1%})")
    print(f"LATERAL 图总数: {total_lateral} ｜ 其中与正位同 Study（共享标签）: {lateral_in_mixed}")
    print(f"这些侧位图中，标签含『主要靠正位判定』的病变: {sus} "
          f"({sus/max(total_lateral,1):.1%} of all LATERAL)")
    print("  细分:", {k: v for k, v in sus_detail.items() if v})

    sec("[4] train→test 体位构成漂移 对『每类有效正例率』的影响")
    print("假设各类别正例率按体位分层保持不变（train 估计），用 test 的体位构成重加权：")
    print(f"{'类别':<14}{'train实测':>11}{'test重加权':>12}{'漂移':>10}")
    test_vp = te.ViewPosition.value_counts(normalize=True)
    rows = []
    for c in range(1, 11):
        obs = tr.labels.apply(lambda s: c in s).mean()
        est = 0.0
        for vp, w in test_vp.items():
            r = tab.get(vp, {}).get(NAMES[c], (0, 0))[0]
            est += (r if not np.isnan(r) else 0) * w
        print(f"{NAMES[c]:<14}{obs:>11.4f}{est:>12.4f}{est-obs:>+10.4f}")
        rows.append({"class": c, "name": NAMES[c], "train_rate": obs,
                     "test_est_rate": est, "shift": est - obs})
    pd.DataFrame(rows).to_csv(OUT / "prevalence_shift.csv", index=False)

    sec("[5] Study 内『正位 vs 侧位』类别数是否互补（检验标签是否真是 Study 级复制）")
    # 若标签是 Study 级复制，则同 Study 各图标签应完全相同 —— 已在 audit_dirty 验证 0 不一致
    # 这里换个角度：多图 Study 的标签数 vs 单图 Study 的标签数
    n_lab = lambda s: len([x for x in s if x != 10])
    single = tr[tr.Study_id.map(g.size()) == 1]
    multi = tr[tr.Study_id.map(g.size()) > 1]
    print(f"单图 Study: {len(single)} 图 ｜ 平均病变数 {single.labels.apply(n_lab).mean():.3f} ｜ "
          f"正常率 {single.labels.apply(lambda s: 10 in s).mean():.3f}")
    print(f"多图 Study: {len(multi)} 图 ｜ 平均病变数 {multi.labels.apply(n_lab).mean():.3f} ｜ "
          f"正常率 {multi.labels.apply(lambda s: 10 in s).mean():.3f}")
    print("→ 若多图 Study 病变更重，说明『做多体位检查』本身就是重症信号，")
    print("  模型可能学到『体位数量 → 患病概率』的捷径。")


if __name__ == "__main__":
    main()
