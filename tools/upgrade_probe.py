"""在 valid 上评估「#17 结构 + 队友重拟合读出」的候选（结构不变、成员升级）。"""
import numpy as np
from sklearn.metrics import roc_auc_score

C = "runs/.cache_valid_pred"


def ma(y, p):
    a = [roc_auc_score(y[:, c], p[:, c]) for c in range(y.shape[1]) if y[:, c].min() != y[:, c].max()]
    return float(np.mean(a))


def sm(p, sid):
    us = np.unique(sid)
    return us, np.stack([p[sid == s].mean(0) for s in us])


def ours(f):
    d = np.load(f"{C}/{f}_valid_fp16.npz", allow_pickle=True)
    us, P = sm(d["p"].astype(np.float64), d["sid"])
    _, Y = sm(d["y"].astype(np.float64), d["sid"])
    return us, P, Y


uv, v7, yv = ours("v7_cnxT_320_light")
_, v72, _ = ours("v72_cnxT_320_ema_auc_s33")
_, v31, _ = ours("fixres_v31_512")
_, s22, _ = ours("v31_384ema_s22@512")
_, v124, _ = ours("v124_cnxT_320_lr1e4_ep6")

d = np.load("runs/peer_1109/best_auc_valid.npz", allow_pickle=True)
psid = list(d["sid"])
idx = [list(uv).index(s) for s in psid]
y = d["y"].astype(np.float64)
V72p = d["V72"].astype(np.float64)      # 他们的 V72（s2gap 读出在 train 上重拟合）
As22 = d["A_s22"].astype(np.float64)    # 他们的 A_s22（疑为我们的 v31_384ema_s22 导出）

print("== 单模 ==")
print("  v7            %.6f" % ma(yv, v7))
print("  v72 (ours)    %.6f" % ma(yv, v72))
print("  V72' (theirs) %.6f  (%+.6f vs ours)" % (ma(y, V72p), ma(y, V72p) - ma(yv, v72)))
print("  A_s22         %.6f" % ma(y, As22))
print("  s22@512(ours) %.6f" % ma(yv, s22))
print()
print("== 融合（全部等权三成员）==")
cands = {
    "#17 基准 v7+v72+v31": (v7 + v72 + v31) / 3,
    "v7+V72'+v31": (v7[idx] + V72p + v31[idx]) / 3,
    "v7+V72'+A_s22": (v7[idx] + V72p + As22) / 3,
    "v7+V72'+s22": (v7[idx] + V72p + s22[idx]) / 3,
    "v7+v124+V72'": (v7[idx] + v124[idx] + V72p) / 3,
    "V72'+A_s22+v31": (V72p + As22 + v31[idx]) / 3,
    "#22 基准 v7+v124+s22": (v7 + v124 + s22) / 3,
}
base = ma(yv, (v7 + v72 + v31) / 3)
for k, p in cands.items():
    s = ma(y, p) if "δ" not in k else 0
    print("  %-24s %.6f  (%+.6f vs #17)" % (k, s, s - base))
