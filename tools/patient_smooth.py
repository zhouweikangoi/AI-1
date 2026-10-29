"""患者级平滑实验：把同一 Subject 下多个 Study 的预测互相融合。
动机：test 1414 Study 只有 136 患者（10.4 Study/患者，最高 107），
     train 1.67、valid 3.77 —— test 的患者复用率是 train 的 6 倍。
     若患者级信号可用，后处理能把同患者 Study 的噪声平均掉。
用法：python tools/patient_smooth.py v10_cnxT_384_ema v7_cnxT_320_light
"""
import sys, os, csv, collections
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "runs", ".cache_valid_pred")


def load_pred(name):
    p = os.path.join(CACHE, f"{name}_valid_fp16.npz")
    if not os.path.exists(p):
        p = os.path.join(CACHE, f"{name}.npz")
    d = np.load(p, allow_pickle=True)
    return d["p"], d["y"], d["sid"]


def macro_auc(y, p):
    aucs = []
    for c in range(y.shape[1]):
        if y[:, c].sum() == 0 or y[:, c].sum() == y.shape[0]:
            continue
        aucs.append(roc_auc_score(y[:, c], p[:, c]))
    return float(np.mean(aucs)), len(aucs)


def to_study(p, y, sid):
    """图级 -> Study 级（算术平均）"""
    order = list(dict.fromkeys(sid.tolist()))
    idx = {s: i for i, s in enumerate(order)}
    ps = np.zeros((len(order), p.shape[1]), dtype=np.float64)
    ys = np.zeros((len(order), y.shape[1]), dtype=np.float64)
    cnt = np.zeros(len(order))
    for i, s in enumerate(sid):
        j = idx[s]
        ps[j] += p[i]
        ys[j] += y[i]
        cnt[j] += 1
    ps /= cnt[:, None]
    ys /= cnt[:, None]
    return order, ps, (ys > 0.5).astype(np.float64)


def sub_map():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data/raw/cxr_first/valid.csv"), encoding="utf-8")))
    m = {}
    for r in rows:
        m[r["Study_id"]] = r["Subject_id"]
    return m


def smooth(ps, groups, w):
    """p' = (1-w)*p + w*mean(group)，group 均值含自身"""
    out = np.zeros_like(ps)
    for idxs in groups.values():
        g = ps[idxs].mean(axis=0)
        for i in idxs:
            out[i] = (1 - w) * ps[i] + w * g
    return out


def main():
    names = sys.argv[1:] or ["v10_cnxT_384_ema", "v7_cnxT_320_light"]
    ps_list, base = [], None
    for n in names:
        p, y, sid = load_pred(n)
        order, ps, ys = to_study(p, y, sid)
        if base is None:
            base = (order, ys)
        elif order != base[0]:
            raise SystemExit(f"Study 顺序不一致: {n}")
        ps_list.append(ps)
    order, ys = base
    P = np.mean(ps_list, axis=0)

    m = sub_map()
    subs = np.array([m[s] for s in order])
    cnt = collections.Counter(subs.tolist())
    allg = collections.defaultdict(list)
    for i, s in enumerate(subs):
        allg[s].append(i)

    print(f"组合: {'+'.join(names)}")
    print(f"Study {len(order)} / 患者 {len(allg)} / 平均 {len(order)/len(allg):.2f} Study/患者")
    a0, n0 = macro_auc(ys, P)
    print(f"基线 macro AUC = {a0:.4f} ({n0} 类)\n")

    for tag, minn in [("全部患者", 1), (">=2 Study", 2), (">=3", 3), (">=5", 5)]:
        keep = [s for s in allg if cnt[s] >= minn]
        mask = np.array([subs[i] in set(keep) for i in range(len(order))])
        rows = []
        for w in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
            Pw = smooth(P, allg, w)
            a, k = macro_auc(ys[mask], Pw[mask])
            rows.append((w, a))
        best = max(rows, key=lambda x: x[1])
        line = "  ".join(f"w={w:.1f}:{a:.4f}" for w, a in rows)
        print(f"[{tag}] {int(mask.sum())} Study / {len(keep)} 患者")
        print(f"  {line}")
        print(f"  最优 w={best[0]:.1f} -> {best[1]:.4f}  (Δ {best[1]-rows[0][1]:+.4f} vs w=0)\n")


if __name__ == "__main__":
    main()
