"""Study 聚合方式扫描：算术均值 vs logit 均值 vs 幂平均。

动机：AUC 只看排序，而「概率算术平均」会把多图 Study 的分数压向 0.5，
系统性损失区分度。logit 空间平均与幂平均是不同的聚合，从未验证过。
零成本：直接用 valid 预测缓存。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

from metrics import aggregate_study, macro_auc        # noqa: E402
from eval_pool import view_dist, stratified          # noqa: E402

TAGS = sys.argv[1].split(",") if len(sys.argv) > 1 else [
    "v2_b0_320_reg", "v7_cnxT_320_light"]
CACHE = ROOT / "runs" / ".cache_valid_pred"

zs = [np.load(CACHE / f"{t}_valid_fp16.npz", allow_pickle=True) for t in TAGS]
p = np.mean([z["p"] for z in zs], axis=0)
y, sid, vp = zs[0]["y"], zs[0]["sid"], zs[0]["vp"]

tgt = view_dist(str(ROOT / "data/raw/cxr_first"), "test", "study")
vp_stu = (pd.DataFrame({"sid": sid, "vp": vp}).groupby("sid", sort=False)
          .vp.agg(lambda x: x.value_counts().idxmax()).to_numpy())

EPS = 1e-6
order = list(dict.fromkeys(sid))
sids = np.asarray(sid)


def to_logit(a):
    a = np.clip(a, EPS, 1 - EPS)
    return np.log(a) - np.log(1 - a)


def agg(fn):
    """按 Study 聚合每类概率，返回 (行与 aggregate_study 一致的 study 概率矩阵)。"""
    out = np.empty((len(order), p.shape[1]))
    for i, s in enumerate(order):
        m = sids == s
        for c in range(p.shape[1]):
            out[i, c] = fn(p[m, c])
    return out


cands = {
    "算术均值（当前）": p,
    "logit 均值": 1.0 / (1.0 + np.exp(-agg(lambda v: to_logit(v).mean()))),
    "幂平均 r=2": agg(lambda v: np.power(np.mean(v ** 2), 0.5)),
    "幂平均 r=0.5": agg(lambda v: np.mean(v ** 0.5) ** 2),
    "中位数": None,      # 上一轮已测，保留对照
    "最大": None,
}

# 统一行序：ys 与 aggregate_study 对齐后的 study 级标签
ys_ref, ps_ref = aggregate_study(y, p, sid)
print(f"融合 {len(TAGS)} 个模型，{p.shape[0]} 图 / {len(order)} Study")
print(f"{'聚合方式':<16s} {'study':>8s} {'study_view':>11s}")
base = None
# agg() 返回的已是 Study 级矩阵（行序 = order），不再二次聚合
study_level = {
    "logit 均值": cands["logit 均值"],
    "幂平均 r=2": cands["幂平均 r=2"],
    "幂平均 r=0.5": cands["幂平均 r=0.5"],
    "中位数": agg(lambda v: np.median(v)),
    "最大": agg(lambda v: v.max()),
}
for name in ["算术均值（当前）"] + list(study_level):
    if name == "算术均值（当前）":
        ys, ps = ys_ref, ps_ref
    else:
        ys, ps = ys_ref, study_level[name]
    s, _ = macro_auc(ys, ps)
    sv = stratified(ys, ps, vp_stu, tgt)
    if base is None:
        base = (s, sv)
        mark = ""
    else:
        mark = f"  ({s - base[0]:+.4f} / {sv - base[1]:+.4f})"
    print(f"{name:<16s} {s:8.4f} {sv:11.4f}{mark}")
