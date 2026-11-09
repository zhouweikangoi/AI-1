"""校验队友 11-09 两条分支自报的 valid AUC，并与本机成员/融合对比。"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

CACHE = "runs/.cache_valid_pred"
PEER = "runs/peer_1109"


def macro_auc(y, p):
    aucs = []
    for c in range(y.shape[1]):
        yc = y[:, c]
        if yc.min() == yc.max():
            continue
        aucs.append(roc_auc_score(yc, p[:, c]))
    return float(np.mean(aucs)), aucs


def study_mean(p, sid):
    us = np.unique(sid)
    idx = {s: np.where(sid == s)[0] for s in us}
    return us, np.stack([p[idx[s]].mean(0) for s in us])


def load_member(name):
    d = np.load(f"{CACHE}/{name}_valid_fp16.npz", allow_pickle=True)
    us, P = study_mean(d["p"].astype(np.float64), d["sid"])
    return us, P, d["y"].astype(np.float64), d["sid"]


# 本机成员（study 级）
mem = {}
for tag, f in [("v7", "v7_cnxT_320_light"), ("v72", "v72_cnxT_320_ema_auc_s33"),
               ("v124", "v124_cnxT_320_lr1e4_ep6"), ("s22_512", "v31_384ema_s22@512"),
               ("v31_512", "fixres_v31_512")]:
    us, P, y_img, sid = load_member(f)
    ys, Y = study_mean(y_img, sid)
    # 用缓存自身 sid 排序，与队友 sid 对齐
    mem[tag] = dict(sid=us, P=P, Y=Y)
    a, _ = macro_auc(Y, P)
    print(f"[本机] {tag:8s} study级 macro-AUC = {a:.6f}")

print()
# 队友
for tag in ["best_auc", "eva"]:
    d = np.load(f"{PEER}/{tag}_valid.npz", allow_pickle=True)
    y, p, sid = d["y"].astype(np.float64), d["p"].astype(np.float64), d["sid"]
    a, per = macro_auc(y, p)
    print(f"[队友] {tag:8s} 自报复算 macro-AUC = {a:.9f}  ({len(sid)} Study)")
    for k in ["V72", "A_s22", "small", "T0_late", "EVA"]:
        if k in d:
            ak, _ = macro_auc(y, d[k].astype(np.float64))
            print(f"          分支 {k:8s} = {ak:.6f}")
    print("          最低 3 类:", [f"{v:.4f}" for v in sorted(per)[:3]])

# 交叉：与 #17 / #22 同结构融合对比
print()
ref = mem["v7"]["sid"]
yref = mem["v7"]["Y"]
f17 = (mem["v7"]["P"] + mem["v72"]["P"] + mem["v31_512"]["P"]) / 3
f22 = (mem["v7"]["P"] + mem["v124"]["P"] + mem["s22_512"]["P"]) / 3
print(f"[本机] #17 结构 0.813429 应为 → 实算 {macro_auc(yref, f17)[0]:.6f}")
print(f"[本机] #22 结构 0.815731 应为 → 实算 {macro_auc(yref, f22)[0]:.6f}")

# 相关性（study 级，对齐 sid）
for tag in ["best_auc", "eva"]:
    d = np.load(f"{PEER}/{tag}_valid.npz", allow_pickle=True)
    sids = list(d["sid"])
    order = [list(ref).index(s) for s in sids]
    P = d["p"].astype(np.float64)
    f22a = f22[order]
    r = np.corrcoef(P.ravel(), f22a.ravel())[0, 1]
    y_a = d["y"].astype(np.float64)
    print(f"[相关] {tag} vs 本机 #22 融合: r = {r:.4f}；AUC 差 = {macro_auc(y_a,P)[0] - macro_auc(yref,f22)[0]:+.6f}")

# 融合增益：本机 #22 + 队友 p，权重扫描
d = np.load(f"{PEER}/best_auc_valid.npz", allow_pickle=True)
sids = list(d["sid"])
order = [list(ref).index(s) for s in sids]
Pb = d["p"].astype(np.float64)
yb = d["y"].astype(np.float64)
base = macro_auc(yb, f22[order])[0]
print(f"\n[扫描] 本机#22 + 队友best_auc 等权混合（valid 上，含选择偏差）")
for w in [0.1, 0.2, 0.3, 0.5]:
    m = (1 - w) * f22[order] + w * Pb
    print(f"   w={w:.1f} → {macro_auc(yb, m)[0]:.6f}  (Δ {macro_auc(yb, m)[0]-base:+.6f})")
