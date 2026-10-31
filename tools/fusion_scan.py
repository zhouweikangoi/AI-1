"""融合饱和扫描：所有成员组合的 valid macro-AUC。

背景：`23-提升空间与榜单结构分析.md` §4.2 用这张表证伪了「扩大融合」——
4 个成员 10 种组合的最优值 0.8108，只比 2 模的 0.8102 高 0.0006。

用法：
    python tools/fusion_scan.py

只读 runs/.cache_valid_pred/*.npz，不训练、不写文件。
Study 级聚合口径与 code/predict.py 一致（组内 Study 均值）。
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "runs" / ".cache_valid_pred"
N_CLASS = 10

# 类名从 code/data.py 取单一来源（2026-10-31）。原先在这里抄了一份错的
# （十错七，Fracture/LungLesion 赛题里不存在），把 idx1 Pneumothorax 显示成
# Cardiomegaly、idx3 Pneumonia 显示成 Edema。数值不受影响，但会误导读表的人。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from data import CLASS_NAMES as CLASSES  # noqa: E402

MEMBERS = {
    "v7": "v7_cnxT_320_light",     # 320, no EMA
    "v10": "v10_cnxT_384_ema",     # 384, EMA
    "v25b": "v25b_320_ema",        # 320, EMA（真 EMA 权重）
    "cap12": "v26b_cap12",         # 320, pos_weight_cap=12（Edema 专精）
}


def prep(tag):
    d = np.load(CACHE / f"{tag}_valid_fp16.npz", allow_pickle=True)
    sid, y, p = d["sid"], d["y"].astype(float), d["p"].astype(float)

    ys = pd.DataFrame(y)
    ys["sid"] = sid
    ys = ys.groupby("sid").mean()
    idx = pd.Index(ys.index)

    P = np.zeros((len(idx), N_CLASS))
    for c in range(N_CLASS):
        P[:, c] = (pd.DataFrame({"sid": sid, "p": p[:, c]})
                   .groupby("sid")["p"].mean().reindex(idx).to_numpy())
    return idx, ys.to_numpy(), P


def macro(Y, P):
    return float(np.mean([roc_auc_score(Y[:, c], P[:, c]) for c in range(N_CLASS)]))


def per_class(Y, P):
    return np.array([roc_auc_score(Y[:, c], P[:, c]) for c in range(N_CLASS)])


def main():
    avail = {k: v for k, v in MEMBERS.items() if (CACHE / f"{v}_valid_fp16.npz").exists()}
    missing = set(MEMBERS) - set(avail)
    if missing:
        print(f"[跳过] 缓存不存在：{', '.join(sorted(missing))}\n")

    D = {k: prep(v) for k, v in avail.items()}
    ref_idx = D[next(iter(D))][0]
    for k in D:
        assert D[k][0].equals(ref_idx), f"{k} 的 Study 集合不一致"
    Y = D[next(iter(D))][1]

    print(f"[数据] valid Study={len(ref_idx)}  成员 {len(D)} 个\n")

    print("== 单模 ==")
    base = {}
    for k, (_, _, P) in D.items():
        base[k] = macro(Y, P)
        print(f"  {k:6} {base[k]:.4f}")

    print("\n== 全部组合（等权算术平均）==")
    rows = []
    for n in range(2, len(D) + 1):
        for combo in combinations(D, n):
            P = np.mean([D[k][2] for k in combo], axis=0)
            rows.append(("+".join(combo), n, macro(Y, P)))
    rows.sort(key=lambda r: -r[2])
    for name, n, v in rows:
        print(f"  {name:26} {v:.4f}   ({n} 模)")

    if rows:
        best = rows[0]
        print(f"\n[最优] {best[0]} = {best[2]:.4f}")
        if "v7+v10" in dict((r[0], r[2]) for r in rows):
            d = best[2] - dict((r[0], r[2]) for r in rows)["v7+v10"]
            print(f"[对照] 对 v7+v10(当前提交) 的增量 = {d:+.4f} AUC = {d * 100:+.2f} 分")

    print("\n== 成员相关性（逐类平均）==")
    ks = list(D)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            r = np.mean([np.corrcoef(D[ks[i]][2][:, c], D[ks[j]][2][:, c])[0, 1]
                         for c in range(N_CLASS)])
            print(f"  {ks[i]:6} vs {ks[j]:6} {r:.3f}")

    if len(rows) >= 2:
        print("\n== 逐类：最优组合 vs v7+v10（若不同）==")
        if best[0] != "v7+v10" and "v7+v10" in D:
            pass
        name_best = best[0].split("+")
        P_best = np.mean([D[k][2] for k in name_best], axis=0)
        P_cur = (D["v7"][2] + D["v10"][2]) / 2 if {"v7", "v10"} <= set(D) else None
        if P_cur is not None:
            a, b = per_class(Y, P_cur), per_class(Y, P_best)
            for i, c in enumerate(CLASSES):
                print(f"  {c:14} {a[i]:.4f} -> {b[i]:.4f}  {b[i] - a[i]:+.4f}")


if __name__ == "__main__":
    main()
