"""体位分布漂移：把 gap 里"我们能归因"的那一块量出来。

测试集的体位构成与 valid 不同（AP 52.4% vs 42.2%），而 AP 是全项目最弱的体位。
这个脚本回答两个问题：

  1. 同一模型，只把体位构成换成 test 的，本地分数会掉多少？（纯分布漂移的代价）
  2. 换成"按 test 体位重加权"的本地指标后，排名是否更贴近线上？

口径说明：官方指标是**逐类 AUC 再平均**，所以这里用"分组 macro 的加权平均"近似，
而不是把不同体位的图混在一起算一个 AUC（混池会虚高，见 `36` §2）。

用法：
    python tools/view_shift.py                    # 全部缓存配置，报原始/重加权两列
    python tools/view_shift.py --tags v7_cnxT_320_light,v10_cnxT_384_ema
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from metrics import macro_auc  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"
# npz 里的 vp 编码（由 valid.csv 逐位核对得出）：0=NA 1=AP 2=PA 3=LATERAL 4=LL
VP_NAME = {0: "NA", 1: "AP", 2: "PA", 3: "LATERAL", 4: "LL"}


def load(tag):
    z = np.load(CACHE / f"{tag}_valid_fp16.npz", allow_pickle=True)
    return z["p"].astype(np.float64), z["y"], z["vp"]


def view_shares(name):
    df = pd.read_csv(ROOT / "data/raw/cxr_first" / f"{name}.csv", encoding="utf-8-sig", dtype=str)
    s = df["ViewPosition"].fillna("NA").value_counts(normalize=True)
    return {k: float(s.get(k, 0.0)) for k in ["AP", "PA", "LATERAL", "LL", "NA"]}


def weighted_macro(y, p, vp, w):
    """按体位权重加权各组 macro（权重里没有的组直接忽略）"""
    num, den = 0.0, 0.0
    for code, wt in w.items():
        if wt <= 0:
            continue
        m = vp == code
        if m.sum() < 20 or y[m].sum() < 2:
            continue
        num += wt * macro_auc(y[m], p[m])[0]
        den += wt
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="")
    args = ap.parse_args()

    sv, st = view_shares("valid"), view_shares("test")
    print("[体位占比]        valid     test    Δ(test-valid)")
    for k in ["AP", "PA", "LATERAL", "LL"]:
        print(f"  {k:<10} {sv[k]:7.1%} {st[k]:7.1%}   {st[k]-sv[k]:+.1%}")

    wv = {c: sv[VP_NAME[c]] for c in VP_NAME}
    wt = {c: st[VP_NAME[c]] for c in VP_NAME}
    tot_v, tot_t = sum(wv.values()), sum(wt.values())
    wv = {k: v / tot_v for k, v in wv.items()}
    wt = {k: v / tot_t for k, v in wt.items()}

    tags = ([t.strip() for t in args.tags.split(",") if t.strip()] if args.tags
            else sorted(p.name.replace("_valid_fp16.npz", "") for p in CACHE.glob("*_valid_fp16.npz")))

    print(f"\n{'配置':<26}{'混池AUC':>9}{'valid权重':>11}{'test权重':>10}{'漂移代价':>10}")
    rows = []
    for t in tags:
        p, y, vp = load(t)
        pooled = macro_auc(y, p)[0]
        a_v = weighted_macro(y, p, vp, wv)
        a_t = weighted_macro(y, p, vp, wt)
        rows.append((t, pooled, a_v, a_t, a_t - a_v))
        print(f"{t:<26}{pooled:>9.4f}{a_v:>11.4f}{a_t:>10.4f}{a_t-a_v:>+10.4f}")

    d = np.array([r[4] for r in rows])
    print(f"\n[汇总] {len(rows)} 个配置，体位漂移代价 均值 {d.mean():+.4f} ｜ "
          f"极差 {d.max()-d.min():.4f}（越小说明该模型对体位越不敏感）")
    print("[读法] 混池AUC 偏高：AP/PA 混在一起算会虚高约 0.02（辛普森效应），"
          "所以判断模型好坏应看右边两列")


if __name__ == "__main__":
    main()
