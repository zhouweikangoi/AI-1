"""v31 系列融合核算：384+EMA 三个种子 vs v7，以及各种组合的本地分。

用途：决定今晚 #12 交什么。只读 valid 缓存，不碰 test 标签、不拟合参数（规则第 5 条合规）。

跑法：
    python tools/v31_fusion.py
需要先有 runs/.cache_valid_pred/{v7,v31...}_valid_fp16.npz。
"""
import os
import sys
import json
import itertools
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = os.path.join(ROOT, "runs", ".cache_valid_pred")
OUT = os.path.join(ROOT, "runs", "v31_fusion.json")

POOL = [
    "v7_cnxT_320_light",   # 320 无 EMA，8 种子锚点
    "v10_cnxT_384_ema",    # 384+EMA，违规 ep5
    "v31_384ema_auc",      # 384+EMA 合规 ep6（v10 的等价物）
    "v31_384ema_s21",
    "v31_384ema_s22",
    "v13_cnxT_320_in12k",
    "v24_cnxT_384",        # 384 无 EMA
    "v40_384ema_s11",      # 队友 B，合规 ep6（偏弱）
    "v40_384ema_s12",      # 队友 B，合规 ep6（0.8036）
]


def load(tag):
    p = os.path.join(CACHE, f"{tag}_valid_fp16.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    y, prob = aggregate_study(z["y"], z["p"].astype(np.float64), z["sid"])
    return y, prob


def main():
    P, Y = {}, None
    for t in POOL:
        r = load(t)
        if r is None:
            print(f"  [缺缓存] {t}")
            continue
        P[t], Y = r[1], r[0]
    if not P:
        print("没有任何缓存，先跑 tools/cache_valid_pred.py")
        return

    print(f"可用成员 {len(P)} 个\n")
    solo = {t: macro_auc(Y, p)[0] for t, p in P.items()}
    print("单模 Study-AUC:")
    for t, v in sorted(solo.items(), key=lambda x: -x[1]):
        print(f"  {t:24} {v:.4f}")

    res = {"solo": solo, "fuse": {}}
    print("\n组合（概率平均）:")
    keys = list(P)
    for k in (1, 2, 3, 4):
        for combo in itertools.combinations(keys, k):
            if k == 1:
                continue
            v = macro_auc(Y, np.mean([P[c] for c in combo], axis=0))[0]
            res["fuse"]["+".join(combo)] = v
    for c, v in sorted(res["fuse"].items(), key=lambda x: -x[1])[:15]:
        base = max(solo[c] for c in c.split("+"))
        print(f"  {v:.4f}  ({v-base:+.4f} vs 最好成员)  {c}")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
