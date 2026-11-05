"""复算官方 valid（859 Study）的采样地板：配对 vs 非配对 bootstrap SE。

争议：`95` 号给出 macro 配对 SE 0.0009~0.0020；队员B `100 v2` 称"官方 valid 采样地板 0.004，加 run 下不去"。
本脚本在真实模型对上实测，回答三件事：
  1. 单模型绝对 SE（bootstrap 按 Study 重抽）
  2. 两个模型 macro 差的配对 SE（同一批 Study，噪声大部分抵消）
  3. 非配对 SE（两模型各自独立重抽，仅作对照——这是错误口径，看它是否会给出 0.004）
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from metrics import aggregate_study, macro_auc  # noqa: E402

C = ROOT / "runs/.cache_valid_pred"
RNG = np.random.default_rng(20261105)
NREP = 2000


def load(name):
    z = np.load(C / name, allow_pickle=True)
    return z["p"], z["y"], z["sid"]


def study_matrix(p, y, sid):
    """按 Study 聚合，返回 (study_ids, Y, P)。sid 已排序去重。"""
    Y, P = aggregate_study(y, p, sid)
    ids = np.unique(sid)
    return ids, Y, P


def macro_of(Y, P, idx):
    return macro_auc(Y[idx], P[idx])[0]


def boot(Ya, Pa, Yb, Pb, nrep=NREP):
    n = len(Ya)
    d_paired, d_unpaired, a_abs, b_abs = [], [], [], []
    for _ in range(nrep):
        idx = RNG.integers(0, n, n)
        ia, ib = RNG.integers(0, n, n), RNG.integers(0, n, n)
        aa, ba = macro_of(Ya, Pa, idx), macro_of(Yb, Pb, idx)
        d_paired.append(aa - ba)
        d_unpaired.append(macro_of(Ya, Pa, ia) - macro_of(Yb, Pb, ib))
        a_abs.append(aa)
        b_abs.append(ba)
    f = lambda v: float(np.std(v, ddof=1))
    return f(a_abs), f(b_abs), f(d_paired), f(d_unpaired)


pairs = [
    ("v85_repro_a", "v87_base_fold1", "同机 A（Δ=0.0002）"),
    ("v85_base_fold1", "v85_repro_a", "跨机（Δ=0.0057）"),
    ("v7_cnxT_320_light", "v31_384ema_auc@448", "不同模型（Δ 大）"),
    ("t2_auxview_fold0", "t2_auxview_fold1", "同族不同折"),
]

print(f"{'配对':<26} {'Δ实测':>8} {'absSE_A':>8} {'absSE_B':>8} {'配对SE':>8} {'非配对SE':>9}")
print("-" * 78)
for a, b, tag in pairs:
    pa, ya, sa = load(a + "_valid_fp16.npz")
    pb, yb, sb = load(b + "_valid_fp16.npz")
    ia, Ya, Pa = study_matrix(pa, ya, sa)
    ib, Yb, Pb = study_matrix(pb, yb, sb)
    assert (ia == ib).all(), f"{a} vs {b} Study 顺序不一致"
    A, B = macro_auc(Ya, Pa)[0], macro_auc(Yb, Pb)[0]
    sa_, sb_, sp, su = boot(Ya, Pa, Yb, Pb)
    print(f"{tag:<26} {A - B:>+8.4f} {sa_:>8.4f} {sb_:>8.4f} {sp:>8.4f} {su:>9.4f}")

print()
print("阈值参考：配对 SE × 1.96 = 95% 区间半宽")
