"""sweep_members.py — 全池单成员加池扫描（回答"还有没有成员能加进 #17"）

口径：唯一通路缓存 runs/.cache_valid_pred/*_valid_fp16.npz，859 Study macro-AUC。
对每个缓存算两个数：
  solo  = 它单独的分
  d4    = 作为第 4 成员（base3 等权 + 它）/ 4 后，相对 base3 的 Δ
再对 Δ 排名前列的两两组合做一次 5 成员扫描（防止"单加不动、两个一起有用"）。

关于过拟合的自我约束：这是 N 次比较，Δ 的最大值会因选择而虚高。
所以判决不看 max，看「有没有任何 Δ 超过 +0.0037（0.78 缺口）」以及
「Δ 的分布中心是否为负」——分布中心为负说明整个池对这个小融合都是稀释。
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


def load(p):
    z = np.load(p)
    return z["p"].astype(np.float32), z["y"].astype(np.float32), z["sid"]


def score(p, y, sid):
    ys, ps = aggregate_study(y, p, list(sid))
    return float(macro_auc(ys, ps)[0])


def main():
    # 基准三成员
    P0, Y, SID = {}, None, None
    for k, f in BASE.items():
        p, y, sid = load(CACHE / f)
        if Y is None:
            Y, SID = y, sid
        else:
            assert np.array_equal(y, Y) and np.array_equal(sid, SID), f"{k} 口径不一致"
        P0[k] = p
    base_p = np.mean(list(P0.values()), 0)
    base_a = score(base_p, Y, SID)
    print(f"基线 #17 = {base_a:.6f}")
    print(f"0.78 线上需本地 0.8171 → 缺口 {0.8171 - base_a:+.4f}\n")

    rows = []
    for f in sorted(CACHE.glob("*_valid_fp16.npz")):
        if f.name in BASE.values():
            continue
        try:
            p, y, sid = load(f)
        except Exception as e:  # noqa: BLE001
            print(f"  [跳过] {f.name}: {e}")
            continue
        if p.shape != Y.shape or not np.array_equal(y, Y) or not np.array_equal(sid, SID):
            print(f"  [口径不符] {f.name} p={p.shape}")
            continue
        s = score(p, Y, SID)
        d = score((base_p * 3 + p) / 4.0, Y, SID) - base_a
        rows.append((d, s, f.stem.replace("_valid_fp16", "")))

    rows.sort(reverse=True)
    print(f"=== 单成员加池 Δ 排名（共 {len(rows)} 个候选）===")
    print(f"{'Δ':>9}  {'solo':>9}  成员")
    for d, s, n in rows[:12]:
        print(f"{d:+9.6f}  {s:9.6f}  {n}")
    print("  ...")
    for d, s, n in rows[-3:]:
        print(f"{d:+9.6f}  {s:9.6f}  {n}")

    arr = np.array([r[0] for r in rows])
    print(f"\nΔ 分布：mean {arr.mean():+.6f}  median {np.median(arr):+.6f}  "
          f"max {arr.max():+.6f}  min {arr.min():+.6f}  正数 {int((arr > 0).sum())}/{len(arr)}")

    # 两两组合（取 Δ 前 8 名做 C(8,2)=28 组）
    top = [r[2] for r in rows[:8]]
    P1 = {n: load(CACHE / f"{n}_valid_fp16.npz")[0] for n in top}
    best = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            a, b = top[i], top[j]
            d = score((base_p * 3 + P1[a] + P1[b]) / 5.0, Y, SID) - base_a
            best.append((d, f"{a} + {b}"))
    best.sort(reverse=True)
    print("\n=== 两两加池 Δ 排名（前 5）===")
    for d, n in best[:5]:
        print(f"{d:+9.6f}  {n}")

    print("\n=== 判决 ===")
    print(f"  最大单加 Δ {arr.max():+.6f} / 最大双加 Δ {best[0][0]:+.6f}")
    print(f"  缺口 {0.8171 - base_a:.4f} → "
          f"{'有成员够得上' if max(arr.max(), best[0][0]) > 0.8171 - base_a else '★ 全池无成员够得上，成员轴封死'}")


if __name__ == "__main__":
    main()
