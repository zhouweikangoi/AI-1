"""体位分组归一化：把"组间分数偏移"从排序里去掉，看能否回收 gap 的构造项。

动机（2026-11-02 晚）
--------------------
`51` 把 gap 拆成两块：**−0.0135 体位构造（与候选无关）+ −0.0237 残差（sd 0.0063）**。
构造项的来源是分布差异：

    ViewPosition   train    valid    test
    AP             40.1%    41.1%   49.1%   ← test 高 8.0pp
    PA             25.1%    25.6%   18.1%   ← test 低 7.5pp

而 `43` §T3 实测 AP 子集 macro 比 PA 低约 0.10。也就是说 **test 里"难的那一类"占比更高**，
模型在 AP 上整体偏低这件事，会直接压低 test 的全局排序质量。

**如果模型只是在 AP/PA 两组上有系统性偏移（而非组内排序变差），
那么"组内归一化后再合并"应当能把这部分偏移消掉，且不需要训练、不需要 test 标签。**

⚠️ 合规边界（重要，别踩）
--------------------------
`09` 规则第 5 条原文：
  · **不得**用测试集估计归一化统计量、类别先验、阈值、NMS 参数
  · **不得**用于 checkpoint 选择或任何参数拟合

所以：
  ✅ 本脚本在 **valid** 上做（valid 允许用于训练/分析），参数只从 valid 估计。
  ❌ **绝不能在 test 上重新估计**任何统计量（均值/方差/分位点）。
  ✅ 若本实验成立，上 test 时的正确形态是：**用 valid 估的参数，对 test 做前向应用**。

顺带把这件事和 AdaBN 的关系说清：AdaBN 若用 **test 图像**重估 BN 统计，
字面命中"用测试集估计归一化统计量"，**违规**；用 **valid** 估计再套 test 才合规。
`tools/bn_adapt.py` 因此只做 valid 上的代理实验。

安慰剂对照（防止把噪声当机制）
------------------------------
随机把 Study 分成同等大小的两组，做**完全相同**的组内变换。
若随机分组的"增益"与真实体位分组相当 → 增益来自变换本身（或噪声），不是体位机制。

用法
----
    python tools/view_rank_norm.py                          # 默认跑几个强成员
    python tools/view_rank_norm.py --tags path_B_320_448 v31_384ema_auc
    python tools/view_rank_norm.py --mode zscore --size 320
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from data import CLASS_NAMES, VIEW_POSITIONS, dominant_view  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"


def load_study_level(tag: str, size: int | None):
    """从缓存 npz 取图级概率 → 聚合成 Study 级。
    返回 (sid列表, p[n,10], y[n,10], vp[n], 文件名)
    ⚠️ 体位优先用缓存里的 `vp`（与 p/y 同序同源），避免再去 csv 按 Study_id 反查。"""
    cands = sorted(CACHE.glob(f"{tag}*valid*.npz"))
    if size is not None:
        cands = [c for c in cands if f"_{size}" in c.name] or cands
    if not cands:
        raise SystemExit(f"!!! 没找到 {tag} 的 valid 缓存（{CACHE}）")
    f = cands[0]
    d = np.load(f, allow_pickle=True)
    p, sid, y = d["p"], d["sid"], d["y"]
    vp = d["vp"] if "vp" in d.files else None
    if p.ndim == 1 or p.shape[1] != len(CLASS_NAMES):
        raise SystemExit(f"!!! {f.name} 的概率维度不对: {p.shape}")

    df = pd.DataFrame(p, columns=list(CLASS_NAMES))
    df["_sid"] = np.asarray(sid)
    # Study 级概率 = 该 Study 内各图概率均值（与 metrics.aggregate_study 口径一致）
    g = df.groupby("_sid", sort=True)
    p_stu = g[list(CLASS_NAMES)].mean()

    ydf = pd.DataFrame(np.asarray(y), columns=list(CLASS_NAMES))
    ydf["_sid"] = np.asarray(sid)
    y_stu = ydf.groupby("_sid", sort=True)[list(CLASS_NAMES)].max()

    sids = p_stu.index.to_numpy()
    if vp is not None:
        grp = {}
        for s, v in zip(np.asarray(sid), np.asarray(vp)):
            grp.setdefault(str(s), []).append(str(v).strip().upper())
        gv = np.array([dominant_view(grp.get(str(s), ["NA"])) for s in sids])
    else:
        gv = study_views_from_csv(sids)
    return sids, p_stu.to_numpy(), y_stu.to_numpy(), gv, f.name


def study_views_from_csv(sids) -> np.ndarray:
    """回退路径：从 valid.csv 聚合。缓存缺 `vp` 时才走这里。"""
    df = pd.read_csv(ROOT / "data/raw/cxr_first/valid.csv",
                     encoding="utf-8-sig", dtype=str)
    v = df["ViewPosition"].fillna("NA").str.strip().str.upper()
    v = v.where(v.isin(VIEW_POSITIONS), "NA")
    grp = {}
    for s, vv in zip(df["Study_id"].astype(str), v):
        grp.setdefault(s, []).append(vv)
    return np.array([dominant_view(grp.get(str(s), ["NA"])) for s in sids])


def macro_auc(y, p):
    return float(np.mean([roc_auc_score(y[:, k], p[:, k])
                          for k in range(y.shape[1]) if y[:, k].max() > 0]))


def norm_zscore(p_col, groups):
    """组内 z-score。参数（μ,σ）**只从传入的这一份数据估计** ——
    在 valid 上跑 = 合规；将来上 test 时必须换成 valid 估的 μ/σ，不得重估。"""
    out = np.empty_like(p_col)
    for g in np.unique(groups):
        m = groups == g
        seg = p_col[m]
        sd = seg.std() if seg.std() > 1e-9 else 1.0
        out[m] = (seg - seg.mean()) / sd
    return out


def norm_rank(p_col, groups):
    """组内秩 → [0,1]。无参数，只用组内相对顺序。"""
    out = np.empty_like(p_col)
    for g in np.unique(groups):
        m = groups == g
        n = int(m.sum())
        if n < 2:
            out[m] = 0.5
            continue
        order = np.argsort(np.argsort(p_col[m]))
        out[m] = (order + 0.5) / n
    return out


def apply_all(p, y, groups, mode):
    fn = norm_zscore if mode == "zscore" else norm_rank
    q = np.column_stack([fn(p[:, k], groups) for k in range(p.shape[1])])
    return macro_auc(y, q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*",
                    default=["path_B_320_448", "v7_cnxT_320_light", "v31_384ema_auc"])
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--mode", choices=["zscore", "rank", "both"], default="both")
    ap.add_argument("--placebo", type=int, default=20, help="随机分组安慰剂重复次数")
    a = ap.parse_args()

    modes = ["zscore", "rank"] if a.mode == "both" else [a.mode]
    print(f"{'成员':<26}{'基线':>8}", end="")
    for m in modes:
        print(f"{'+'+m:>10}", end="")
    print(f"{'安慰剂均值':>11}{'安慰剂P95':>11}")

    for tag in a.tags:
        try:
            sids, p, y, gv, fn = load_study_level(tag, a.size)
        except SystemExit as e:
            print(f"{tag:<26} 跳过：{e}")
            continue
        base = macro_auc(y, p)
        print(f"{tag:<26}{base:>8.4f}", end="")
        for m in modes:
            print(f"{apply_all(p, y, gv, m) - base:>+10.4f}", end="")

        # 安慰剂：随机分组做同样变换
        rng = np.random.default_rng(0)
        null = []
        for _ in range(a.placebo):
            g2 = rng.permutation(gv)
            null.append(apply_all(p, y, g2, modes[0]) - base)
        null = np.array(null)
        print(f"{null.mean():>+11.4f}{np.percentile(null, 95):>+11.4f}")

        vc = pd.Series(gv).value_counts()
        if tag == a.tags[0]:
            print(f"  体位构成：" + " ｜ ".join(f"{k} {v} ({v/len(gv):.1%})"
                                              for k, v in vc.items()))

    print("\n读法：")
    print("  · 真增益必须 **明显越过安慰剂 P95** 才算机制，否则只是变换本身带来的排序扰动。")
    print("  · 若成立，上 test 的形态是「用 valid 估的 μ/σ 前向应用」，**不得在 test 上重估**。")
    print("  · 若两列增益都在 ±0.003 内 → 体位不是「组间偏移」型问题，这条关闭。")


if __name__ == "__main__":
    main()
