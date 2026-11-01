"""体位重加权：把 valid 的分数调成"test 的样子"，看它是否比原始 valid 更接近线上。

动机（2026-11-02）：
  `42` §2 量出本地分迁移率只有 32%（gap↔本地 r=−0.77），一直没找到原因。
  刚查完三个 split 的元数据，发现一条此前从未被检查过的系统性差异：

    ViewPosition   train    valid    test
    AP             40.1%    41.1%   49.1%   ← test 高 8.0pp
    PA             25.1%    25.6%   18.1%   ← test 低 7.5pp

  而 `43` §T3 已经测过：AP 子集 macro 比 PA 低约 0.10（0.7543 vs 0.8586）。
  也就是说 **test 里"难的那一类体位"占比更高**，gap 里应当有一个可预测的、
  与候选无关的常量成分。原生分辨率三个 split 完全一致（中位 2544px），
  所以"分辨率偏移"这条解释不成立，体位是唯一剩下的元数据层面解释。

做法：
  对每个 Study 赋权 w_s = 其图片在 test/valid 体位分布下的密度比均值，
  然后算加权 Study 级 macro-AUC（roc_auc_score(sample_weight=...)）。
  与原始 macro 并排，看哪一个能把 5 个已知线上点的排序对得更好。

注意：加权只改"样本构成的代表性"，不改任何模型参数，合规上等价于分析手段。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs" / ".cache_valid_pred"
sys.path.insert(0, str(ROOT / "code"))
from data import VIEW_POSITIONS  # noqa: E402

N_VIEW = len(VIEW_POSITIONS)


def view_weights():
    """返回 (per-view 密度比, test 分布, valid 分布)。"""
    def dist(split):
        df = pd.read_csv(ROOT / f"data/raw/cxr_first/{split}.csv",
                         encoding="utf-8-sig", dtype=str)
        v = df["ViewPosition"].fillna("NA").str.strip().str.upper()
        v = v.where(v.isin(VIEW_POSITIONS), "NA")
        c = v.value_counts().reindex(VIEW_POSITIONS).fillna(0).to_numpy(float)
        return c / c.sum()

    pt, pv = dist("test"), dist("valid")
    w = np.where(pv > 0, pt / np.maximum(pv, 1e-9), 1.0)
    return w, pt, pv


def study_tables(tag):
    z = np.load(CACHE / f"{tag}_valid_fp16.npz", allow_pickle=True)
    p, y, sid, vp = z["p"], z["y"], z["sid"].astype(str), z["vp"].astype(int)
    u, inv = np.unique(sid, return_inverse=True)
    n = len(u)
    P = np.zeros((n, p.shape[1])); Y = np.zeros((n, p.shape[1]))
    VW = np.zeros(n); C = np.zeros(n)
    np.add.at(P, inv, p.astype(np.float64))
    np.add.at(Y, inv, y)
    np.add.at(C, inv, 1.0)
    # Study 的体位权重 = 其各图权重的均值（一个 Study 可能同时有 AP 和 LATERAL）
    wimg = np.array([1.0, 1.0, 1.0, 1.0, 1.0])  # 占位，下面替换
    return dict(P=P / C[:, None], Y=(Y > 0).astype(np.float64), u=u,
                inv=inv, vp=vp, y=y, p=p, sid=sid)


def macro(tag, wview=None):
    z = np.load(CACHE / f"{tag}_valid_fp16.npz", allow_pickle=True)
    p, y, sid, vp = z["p"], z["y"], z["sid"].astype(str), z["vp"].astype(int)
    u, inv = np.unique(sid, return_inverse=True)
    n = len(u)
    P = np.zeros((n, p.shape[1])); Y = np.zeros((n, p.shape[1])); C = np.zeros(n)
    np.add.at(P, inv, p.astype(np.float64))
    np.add.at(Y, inv, y)
    np.add.at(C, inv, 1.0)
    P /= C[:, None]
    Y = (Y > 0).astype(np.float64)
    sw = None
    if wview is not None:
        wimg = wview[vp]
        ws = np.zeros(n)
        np.add.at(ws, inv, wimg)
        sw = ws / C
    vals = []
    for c in range(p.shape[1]):
        if Y[:, c].min() == Y[:, c].max():
            continue
        vals.append(roc_auc_score(Y[:, c], P[:, c], sample_weight=sw))
    return float(np.mean(vals))


ONLINE = [
    # (序号, 成员, 记录本地分, 线上分)
    ("#09", ["v7_cnxT_320_light"], 0.8043, 0.7604),
    ("#10", ["v10_cnxT_384_ema"], 0.8018, 0.7677),
    ("#11", ["v24_cnxT_384"], 0.7913, 0.7620),
    ("#03", ["v10_cnxT_384_ema", "v7_cnxT_320_light"], 0.8102, 0.7722),
    ("#04", ["v13_cnxT_320_in12k", "v1_b0_320_pre", "v7_cnxT_320_light"], 0.8111, 0.7703),
]


def fuse(members):
    acc = None
    for m in members:
        z = np.load(CACHE / f"{m}_valid_fp16.npz", allow_pickle=True)
        acc = z["p"].astype(np.float64) if acc is None else acc + z["p"].astype(np.float64)
    return acc / len(members)


def macro_from_arrays(p, y, sid, vp, wview=None):
    u, inv = np.unique(sid, return_inverse=True)
    n = len(u)
    P = np.zeros((n, p.shape[1])); Y = np.zeros((n, p.shape[1])); C = np.zeros(n)
    np.add.at(P, inv, p.astype(np.float64))
    np.add.at(Y, inv, y)
    np.add.at(C, inv, 1.0)
    P /= C[:, None]
    Y = (Y > 0).astype(np.float64)
    sw = None
    if wview is not None:
        ws = np.zeros(n)
        np.add.at(ws, inv, wview[vp])
        sw = ws / C
    vals = [roc_auc_score(Y[:, c], P[:, c], sample_weight=sw)
            for c in range(p.shape[1]) if Y[:, c].min() != Y[:, c].max()]
    return float(np.mean(vals))


def main():
    w, pt, pv = view_weights()
    print("=== 体位分布 ===")
    print(f"{'view':<10}{'test':>8}{'valid':>8}{'密度比':>10}")
    for i, v in enumerate(VIEW_POSITIONS):
        print(f"{v:<10}{pt[i]*100:7.1f}%{pv[i]*100:7.1f}%{w[i]:10.3f}")
    print(f"（test 里 AP+NA 占比 {100*(pt[0]+pt[1]):.1f}%，valid {100*(pv[0]+pv[1]):.1f}%）\n")

    # 单模：原始 vs 重加权
    tags = ["v7_cnxT_320_light", "v10_cnxT_384_ema", "v24_cnxT_384",
            "v31_384ema_auc", "v25b_320_ema", "v13_cnxT_320_in12k"]
    print("=== 单模：valid 原始 / 体位重加权 ===")
    print(f"{'tag':<24}{'raw':>9}{'reweight':>10}{'Δ':>9}")
    for t in tags:
        if not (CACHE / f"{t}_valid_fp16.npz").exists():
            continue
        a, b = macro(t), macro(t, w)
        print(f"{t:<24}{a:9.4f}{b:10.4f}{b-a:+9.4f}")

    # 已知线上点：看哪种口径排序更接近线上
    print("\n=== 5 个已知线上点 ===")
    print(f"{'#':<5}{'raw':>8}{'reweight':>10}{'记录值':>8}{'线上':>8}")
    rows = []
    for name, mem, rec, onl in ONLINE:
        p = fuse(mem)
        z = np.load(CACHE / f"{mem[0]}_valid_fp16.npz", allow_pickle=True)
        y, sid, vp = z["y"], z["sid"].astype(str), z["vp"].astype(int)
        a = macro_from_arrays(p, y, sid, vp)
        b = macro_from_arrays(p, y, sid, vp, w)
        rows.append((name, a, b, rec, onl))
        print(f"{name:<5}{a:8.4f}{b:10.4f}{rec:8.4f}{onl:8.4f}")

    from scipy.stats import spearmanr, pearsonr
    onl = np.array([r[4] for r in rows])
    for label, idx in (("原始 valid", 1), ("体位重加权", 2)):
        v = np.array([r[idx] for r in rows])
        print(f"\n{label}: 与线上的 Pearson r={pearsonr(v,onl)[0]:+.3f}  "
              f"Spearman ρ={spearmanr(v,onl)[0]:+.3f}  估计斜率 {np.polyfit(v,onl,1)[0]:+.3f}")
    gap_raw = onl - np.array([r[1] for r in rows])
    gap_rw = onl - np.array([r[2] for r in rows])
    print(f"\ngap（原始）   均值 {gap_raw.mean():+.4f}  sd {gap_raw.std(ddof=1):.4f}")
    print(f"gap（重加权） 均值 {gap_rw.mean():+.4f}  sd {gap_rw.std(ddof=1):.4f}")

    out = ROOT / "runs/view_mix.json"
    json.dump(dict(view_weights={v: float(w[i]) for i, v in enumerate(VIEW_POSITIONS)},
                   points=[dict(name=r[0], raw=r[1], reweight=r[2], recorded=r[3], online=r[4])
                           for r in rows]), open(out, "w"), indent=1, ensure_ascii=False)
    print(f"\n写出 {out}")


if __name__ == "__main__":
    main()
