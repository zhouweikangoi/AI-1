"""把队友 V72'（s2gap 读出在 train 上重拟合的版本）作为中间成员，替换进 #17 结构。

final = (v7 + v31 + V72') / 3 = (2/3) * mean(v7, v31) + (1/3) * V72'
其中 mean(v7, v31) 由 tools/make_sub.py 产出（submission_25_*.csv）。
"""
import hashlib
import sys

import numpy as np
import pandas as pd

OURS = sys.argv[1] if len(sys.argv) > 1 else "submission_25_v7_v31.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "submission_25_v7_v31_v72up.csv"
NPZ = "runs/peer_1109/best_auc_test.npz"

ours = pd.read_csv(OURS)
d = np.load(NPZ, allow_pickle=True)
sid = list(d["sid"])
v72p = d["V72"].astype(np.float64)

studies = ours.Study_id.drop_duplicates().tolist()
assert studies == sid, f"Study 顺序不一致：{len(studies)} vs {len(sid)}"
assert len(studies) * 10 == len(ours), "行数不是 Study×10"

# 我们的 csv 是 study-major、每 Study 10 行（类 1..10）
p_ours = ours.Probability.values.astype(np.float64).reshape(len(studies), 10)
p_new = (2.0 / 3.0) * p_ours + (1.0 / 3.0) * v72p

out = ours.copy()
out["Probability"] = p_new.reshape(-1)
out["Gate"] = ""  # 项目约定：Gate 整列留空（AUC 纯排序，填了只多一个失配维度）
out["Probability"] = out["Probability"].map(lambda v: f"{v:.6f}")
out.to_csv(OUT, index=False)

raw = open(OUT, "rb").read()
print(f"写出 {OUT}")
print(f"  行数 {len(out)} | Study {out.Study_id.nunique()} | Subject {out.Subject_id.nunique()}")
print(f"  概率 {out.Probability.astype(float).min():.6f} ~ {out.Probability.astype(float).max():.6f}")
print(f"  与两成员均值相关 r = {np.corrcoef(p_ours.ravel(), p_new.ravel())[0,1]:.5f}")
print(f"  平均绝对改动 |Δp| = {np.abs(p_new - p_ours).mean():.5f}")
print(f"  大小 {len(raw)/1048576:.2f} MB | sha256 {hashlib.sha256(raw).hexdigest()}")
