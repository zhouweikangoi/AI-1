"""成员价值探针：什么样的成员才值得加进融合？

背景：`26` 号 §8.1 测出「异构（换预训练数据）溢价 +0.0039」是「同族 +0.0024」的 1.6 倍，
结论是「决定溢价的是相关性，不是单模强度」。但还有一类成员从没测过：

    同配方、同超参、只换机器/seed 的成员（队友 B 的 calib_v7）

她的 npz 已入库，零 GPU 就能测。这决定了她的机器对我方融合到底有没有价值：
    - 若溢价接近 0 → 多训 seed 当成员这条路无效，她的机器只能用来做配对判据
    - 若溢价可观 → 可以让她批量产出「同配方不同 seed」当融合成员

类名口径以 `00-赛题档案.md` §8.1 为准：idx = 官方 id − 1。
用法：python tools/member_probe.py
"""
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "runs" / ".cache_valid_pred"

# 唯一正确来源：00-赛题档案.md §8.1（idx 顺序，不是官方 id）
CLASSES = ["EnlargedCM", "Pneumothorax", "Consolidation", "Pneumonia", "Edema",
           "Cardiomegaly", "Atelectasis", "LungOpacity", "PleuralEff", "NoFinding"]

MEMBERS = {
    "v7":        "v7_cnxT_320_light",     # 本机 320 IN-1K
    "v10":       "v10_cnxT_384_ema",      # 本机 384 IN-1K + EMA
    "v13":       "v13_cnxT_320_in12k",    # 本机 320 IN-12K（异构：预训练数据）
    "calib_v7":  "calib_v7",              # 队友B机器 320 IN-1K 同配方（异构：机器+seed）
    "calib_c20": "calib_cap20",           # 队友B机器 cap20
}


def load(tag):
    z = np.load(CACHE / f"{tag}_valid_fp16.npz")
    return z["p"].astype(np.float64), z["y"].astype(np.float64), z["sid"]


def to_study(p, y, sid):
    """Study 级聚合：组内均值（与 code/predict.py 一致）"""
    u, inv = np.unique(sid, return_inverse=True)
    P = np.zeros((len(u), p.shape[1]))
    Y = np.zeros((len(u), y.shape[1]))
    cnt = np.zeros(len(u))
    np.add.at(P, inv, p)
    np.add.at(Y, inv, y)
    np.add.at(cnt, inv, 1.0)
    return P / cnt[:, None], (Y > 0).astype(np.float64)


def macro(P, Y):
    return float(np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in range(P.shape[1])]))


def main():
    S = {}
    for name, tag in MEMBERS.items():
        P, Y = to_study(*load(tag))
        S[name] = (P, Y)
        print(f"{name:10s} macro {macro(P, Y):.6f}  nStudy {len(P)}")

    print("\n" + "=" * 72)
    print("两两融合：单模分 / 融合分 / 溢价 / 相关性")
    print("=" * 72)
    print(f"{'组合':26s} {'成员A':>8s} {'成员B':>8s} {'融合':>8s} {'溢价':>8s} {'相关':>7s}")
    base = {k: macro(*v) for k, v in S.items()}
    rows = []
    for a, b in combinations(S, 2):
        Pa, Ya = S[a]
        Pb, _ = S[b]
        Pm = (Pa + Pb) / 2.0
        m = macro(Pm, Ya)
        gain = m - max(base[a], base[b])
        r = pearsonr(Pa.ravel(), Pb.ravel())[0]
        rows.append((a, b, base[a], base[b], m, gain, r))
        print(f"{a+'+'+b:26s} {base[a]:8.4f} {base[b]:8.4f} {m:8.6f} {gain:+8.4f} {r:7.4f}")

    print("\n" + "=" * 72)
    print("分组（溢价 = 融合分 − 组内更强单模）")
    print("=" * 72)
    groups = {
        "同机同族（v7/v10）": [r for r in rows if {r[0], r[1]} == {"v7", "v10"}],
        "跨机同配方（v7/calib_v7）": [r for r in rows if {r[0], r[1]} == {"v7", "calib_v7"}],
        "跨机+改cap（v7/calib_c20）": [r for r in rows if {r[0], r[1]} == {"v7", "calib_c20"}],
        "本机异构预训练（v7/v13）": [r for r in rows if {r[0], r[1]} == {"v7", "v13"}],
    }
    for g, rs in groups.items():
        for r in rs:
            print(f"{g:28s} 溢价 {r[5]:+.4f}  相关 {r[6]:.4f}  →  {r[0]}+{r[1]}")

    print("\n" + "=" * 72)
    print("三方组合：加一个跨机成员 vs 加一个异构成员")
    print("=" * 72)
    tri = [
        ("v7", "v10", "v13",      "加异构IN-12K（26号§8.2 的 0.8111）"),
        ("v7", "v10", "calib_v7", "加跨机同配方"),
        ("v7", "v10", "calib_c20","加跨机+cap20"),
    ]
    best2 = max(rows, key=lambda r: r[4] if {r[0], r[1]} == {"v7", "v10"} else -1)[4]
    for a, b, c, note in tri:
        Pm = (S[a][0] + S[b][0] + S[c][0]) / 3.0
        m = macro(Pm, S[a][1])
        print(f"{a}+{b}+{c:10s} {m:.6f}  比 v7+v10({best2:.6f}) {m-best2:+.4f}   {note}")


if __name__ == "__main__":
    main()
