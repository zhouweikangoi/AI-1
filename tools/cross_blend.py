"""跨团队 0.5/0.5 融合：#17（本机三强等权） + 队友 best-auc 四路包。

为什么这是唯一还有理由试的东西（台账 §98）：
  - 本机池子内部所有轴（训练/融合/读出）已全部判负，8 点本地-线上 rho=-0.659
  - 本次是两个**独立团队、独立机器、独立训练范围**的管线做等权集成
  - 权重先验固定 0.5/0.5，**不是 valid 上选出来的** => 不受 §92 的选择偏差惩罚

不评估 valid：按 §98，valid 对 test 已无预测力，评估它只会再造一个假信号。
只做结构与一致性校验。
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OURS = ROOT / "submission_D5a512_v7_v72_v31.csv"      # #17，线上 0.7763
PEER = ROOT / "runs/peer_1109/best_auc_sub.csv"        # 队友四路包，honest 0.813917
OUT = ROOT / "runs/_sub_cross.csv"


def load(path: Path):
    d = pd.read_csv(path, dtype={"Study_id": str, "Subject_id": str})
    d["Predict_class"] = d["Predict_class"].astype(int)
    # 统一成 (Study, 类) 为索引，避免行序差异
    d = d.sort_values(["Study_id", "Predict_class"]).reset_index(drop=True)
    return d


def main():
    a, b = load(OURS), load(PEER)
    print(f"#17   {len(a)} 行 / {a.Study_id.nunique()} Study")
    print(f"队友  {len(b)} 行 / {b.Study_id.nunique()} Study")

    ka = list(zip(a.Study_id, a.Predict_class))
    kb = list(zip(b.Study_id, b.Predict_class))
    if ka != kb:
        missing = set(ka) ^ set(kb)
        raise SystemExit(f"[中止] (Study, 类) 不对齐，差集 {len(missing)}")

    pa, pb = a.Probability.values.astype(np.float64), b.Probability.values.astype(np.float64)
    p = 0.5 * pa + 0.5 * pb

    out = a.copy()
    out["Probability"] = p
    out.to_csv(OUT, index=False, encoding="utf-8")

    print(f"\n[混合] 0.5*#17 + 0.5*队友")
    print(f"  相关 r      = {np.corrcoef(pa, pb)[0,1]:.5f}")
    print(f"  mean|da|    = {np.abs(pa-pb).mean():.5f}")
    print(f"  输出概率    = ({p.min():.6f}, {p.max():.6f})")
    print(f"  与 #17 相关 = {np.corrcoef(p, pa)[0,1]:.5f}")
    print(f"  与队友相关  = {np.corrcoef(p, pb)[0,1]:.5f}")
    print(f"  写入 {OUT}")


if __name__ == "__main__":
    main()
