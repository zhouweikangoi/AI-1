"""13 号候选：0.4*#17 + 0.6*best-auc

为什么权重偏向 best（0.6 而不是 0.5）：
  1. valid 曲线上 0.5/0.5=0.815402、0.4/0.6=0.815472、0.3/0.7=0.815301
     -> 峰值在 w_best=0.6，且 0.5~0.7 是平台（极差 0.00017），不是尖峰
  2. best 包的 honest valid 是 0.813917，本机 #17 是 0.813429，本就更强 0.0005
  3. 不加第三源：v124 的三方等权在 5 折 CV 中只有 3/5 同向（-0.0024 ~ +0.0040），
     均值 +0.0011 不稳健，属噪声，不冒进

预期：与 #27(77.73) 基本持平，不是提分，是「别让更强的那个源权重不足」。
榜单取 max，无下行。
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OURS = ROOT / "submission_D5a512_v7_v72_v31.csv"   # #17 = 0.7763
PEER = ROOT / "runs/peer_1109/best_auc_sub.csv"     # 队友 best-auc 四路
OUT = ROOT / "runs/_sub_28.csv"
W_PEER = 0.6


def load(p: Path):
    d = pd.read_csv(p, dtype={"Study_id": str, "Subject_id": str})
    d["Predict_class"] = d["Predict_class"].astype(int)
    return d.sort_values(["Study_id", "Predict_class"]).reset_index(drop=True)


def main():
    a, b = load(OURS), load(PEER)
    ka = list(zip(a.Study_id, a.Predict_class))
    kb = list(zip(b.Study_id, b.Predict_class))
    if ka != kb:
        raise SystemExit(f"[中止] (Study, 类) 不对齐，差集 {len(set(ka) ^ set(kb))}")

    p = (1 - W_PEER) * a.Probability.values.astype(np.float64) + W_PEER * b.Probability.values.astype(np.float64)
    out = a.copy()
    out["Probability"] = p
    out.to_csv(OUT, index=False, encoding="utf-8")

    ref27 = load(ROOT / "submission_27_cross_blend.csv").Probability.values
    print(f"权重 本机 {1-W_PEER:.1f} / 队友 {W_PEER:.1f}")
    print(f"  概率范围   ({p.min():.6f}, {p.max():.6f})")
    print(f"  与 #27 相关 {np.corrcoef(p, ref27)[0,1]:.5f}")
    print(f"  与 #17 相关 {np.corrcoef(p, a.Probability.values)[0,1]:.5f}")
    print(f"  写入 {OUT}")


if __name__ == "__main__":
    main()
