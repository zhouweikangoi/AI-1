"""cross_class_probe.py — 跨类别结构后处理（前四轮完全没做过的维度）

背景：前四轮 111 个候选 + 全部组合搜索都在「跨成员」维度上，
macro-AUC 却是 10 类**等权**平均 —— 跨类别结构每动一类就影响 1/10。

只用两类**训练集已知、规则允许**的结构（不碰 test 任何信息）：
  A. 互斥：No Finding(类10) 与 1~9 互斥（实测 train 0 次共现）
     → p10' = (1-a)*p10 + a*(1-max(p1..p9))
  B. 共现：CheXpert 标签共现矩阵 M (由 train.csv 按 Study 聚合统计)
     → p' = (1-a)*p + a*(M @ p)，M 行归一化、去掉对角

评估在官方 valid 859 Study（唯一通路缓存），判据：macro-AUC Δ。
注意：α 在 valid 上扫会有选择偏差，所以只报**整条曲线 + 分布**，
不报"最优 α"。有信号 (>0.003) 才值得再做 train 内部折选 α。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"
BASE = ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]


def load_cache(n):
    z = np.load(CACHE / f"{n}_valid_fp16.npz")
    return z["p"].astype(np.float64), z["y"].astype(np.float64), z["sid"]


def study_labels(csv, sids):
    """按 Study 聚合出 10 维 one-hot（1-based class id）"""
    d = pd.read_csv(csv)
    # Predict_class 是分号分隔的多标签串，如 "7;9"，也有单值
    g = d.groupby("Study_id")["Predict_class"].apply(
        lambda s: [int(float(x)) for v in s for x in str(v).split(";") if x.strip()]
    )
    Y = np.zeros((len(sids), 10), dtype=np.float64)
    idx = {str(s): i for i, s in enumerate(sids)}
    for sid, cs in g.items():
        i = idx.get(str(sid))
        if i is None:
            continue
        for c in cs:
            if 1 <= c <= 10:
                Y[i, c - 1] = 1.0
    return Y


def score(ps, ys):
    return float(macro_auc(ys, ps)[0])


def main():
    P = []
    for n in BASE:
        p, y, sid = load_cache(n)
        P.append(p)
    p_img = np.mean(P, 0)
    ys, ps = aggregate_study(y, p_img, list(sid))
    base = score(ps, ys)
    print(f"基线 #17  = {base:.6f}\n")

    # ---- 训练集标签结构 ----
    Ytr = study_labels(ROOT / "data/raw/cxr_first/train.csv",
                       pd.read_csv(ROOT / "data/raw/cxr_first/train.csv")["Study_id"].unique())
    co = Ytr.T @ Ytr
    np.fill_diagonal(co, 0)
    M = co / np.maximum(co.sum(1, keepdims=True), 1.0)
    n_mutual = int(((Ytr[:, 9] == 1) & (Ytr[:, :9].sum(1) > 0)).sum())
    print(f"train 共现矩阵：{Ytr.shape[0]} Study，No Finding 与 1~9 共现 {n_mutual} 次")
    print("共现最强的 5 对：")
    pairs = [(co[i, j], i + 1, j + 1) for i in range(10) for j in range(i + 1, 10)]
    for v, i, j in sorted(pairs, reverse=True)[:5]:
        print(f"  类{i:2d}–类{j:2d}  {int(v):6d}")

    # ---- A. 互斥重打分 ----
    print("\n=== A. No Finding 互斥重打分（α 全曲线，不挑最优）===")
    print(f"{'α':>6} {'macro':>10} {'Δ':>10} {'p10 AUC':>10}")
    excl = 1.0 - ps[:, :9].max(1)
    for a in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
        q = ps.copy()
        q[:, 9] = (1 - a) * ps[:, 9] + a * excl
        auc = score(q, ys)
        a10 = float(macro_auc(ys[:, [9]], q[:, [9]])[0])
        print(f"{a:6.1f} {auc:10.6f} {auc-base:+10.6f} {a10:10.6f}")

    # ---- B. 共现先验传播 ----
    print("\n=== B. 类间共现传播（α 全曲线，不挑最优）===")
    print(f"{'α':>6} {'macro':>10} {'Δ':>10}")
    prop = ps @ M.T
    for a in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]:
        q = (1 - a) * ps + a * prop
        auc = score(q, ys)
        print(f"{a:6.1f} {auc:10.6f} {auc-base:+10.6f}")

    # ---- C. 针对三个最弱类单独看传播有没有用 ----
    print("\n=== C. 只对 3 个弱类(8/1/4)做传播 ===")
    weak = [7, 0, 3]
    for a in [0.0, 0.1, 0.2, 0.3, 0.5]:
        q = ps.copy()
        q[:, weak] = (1 - a) * ps[:, weak] + a * prop[:, weak]
        auc = score(q, ys)
        print(f"  α={a:.1f}  {auc:.6f}  ({auc-base:+.6f})")


if __name__ == "__main__":
    main()
