"""cand_aug.py — 增广/正则家族作为「gap 探针」候选的本地账面

目的不是找更高的本地分，而是给 5 发配额排出「机制多样」的候选：
按 84 号，pad/crop75/mixup/strong 这一族**只按本地分判了死**，而本地只掉 0.001~0.002。
已知线上/本地会反向（384：本地 −0.0130、线上 +0.0016），所以这一族的线上期望值
不能用本地分代替——只能发一发去测 gap。

输出每个候选的：本地融合分、按 gap −0.0371 的线上预测、以及「gap 若改善 0.005」的线上预测。
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"
BASE = {
    "v7": "v7_cnxT_320_light_valid_fp16.npz",
    "v72": "v72_cnxT_320_ema_auc_s33_valid_fp16.npz",
    "v31_512": "fixres_v31_512_valid_fp16.npz",
}
GAP = 0.0371          # 现行尺子残差（#17 实测 gap）
GAP_BETTER = 0.0321   # 假设机制把 gap 压掉 0.005（EMA 的量级 +0.0057）

FAMILY = [
    "v44_crop75_s11", "v44_crop75_s12", "v44_crop75_s21", "v44_crop75_s22",
    "v29_mixup_s1", "v29_mixup_s2", "v29_mixup_s3", "v29_mixup_s42",
    "v20_cnxT_320_mixup", "b39_mixup_s1", "b39_mixup_s2", "b39_mixup_s42",
    "v19_cnxT_320_viewcond", "v2_b0_320_reg", "v13_cnxT_320_in12k",
]


def load(p):
    z = np.load(p)
    return z["p"].astype(np.float32), z["y"].astype(np.float32), z["sid"]


def score(p, y, sid):
    ys, ps = aggregate_study(y, p, list(sid))
    return float(macro_auc(ys, ps)[0])


def main():
    P0, Y, SID = {}, None, None
    for k, f in BASE.items():
        p, y, sid = load(CACHE / f)
        if Y is None:
            Y, SID = y, sid
        P0[k] = p
    base = score(np.mean(list(P0.values()), 0), Y, SID)
    print(f"基线 #17 本地 {base:.6f} → 线上实测 0.7763（gap {GAP}）\n")

    print(f"{'候选':<26}{'本地4成员':>10}{'Δ':>9}{'线上预测':>10}{'gap-0.005':>11}")
    rows = []
    for n in FAMILY:
        f = CACHE / f"{n}_valid_fp16.npz"
        if not f.exists():
            print(f"{n:<26}   [缺缓存]")
            continue
        p, y, sid = load(f)
        if p.shape != Y.shape or not np.array_equal(sid, SID):
            print(f"{n:<26}   [口径不符]")
            continue
        a = score((np.mean(list(P0.values()), 0) * 3 + p) / 4.0, Y, SID)
        rows.append((a, n))
        print(f"{n:<26}{a:>10.6f}{a-base:>+9.6f}{a-GAP:>10.4f}{a-GAP_BETTER:>11.4f}")

    rows.sort(reverse=True)
    print("\n=== 按本地分排序的推荐发序（前 3）===")
    for a, n in rows[:3]:
        print(f"  {a:.6f}  {n}")


if __name__ == "__main__":
    main()
