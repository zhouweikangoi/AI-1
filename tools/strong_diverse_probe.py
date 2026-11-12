"""在「强度下限」约束下找最异构的成员。

逻辑：
  集成的方差收益 ∝ (1-r)，但偏差代价 ∝ (主模型 - 成员) 的强度差。
  所以先卡 AUC 下限（排除明显弱的），再在剩下的里挑 r 最低的。
  这不是 argmax 选优 —— 下限是质量控制，选择准则是**相关性**（无标签）。
"""
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

C = Path("runs/.cache_valid_pred")
BASE = ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]


def study_pool(d):
    sid, p = d["sid"], d["p"].astype(np.float64)
    us, inv = np.unique(sid, return_inverse=True)
    acc = np.zeros((len(us), p.shape[1]))
    np.add.at(acc, inv, p)
    acc /= np.bincount(inv)[:, None]
    y = np.zeros((len(us), p.shape[1]))
    seen = np.zeros(len(us), bool)
    for i, s in enumerate(inv):
        if not seen[s]:
            y[s] = d["y"][i]
            seen[s] = True
    return us, acc, y


def ma(y, p):
    cols = [c for c in range(y.shape[1]) if y[:, c].min() != y[:, c].max()]
    return float(np.mean([roc_auc_score(y[:, c], p[:, c]) for c in cols]))


def main():
    got = {}
    for t in BASE:
        d = np.load(C / f"{t}_valid_fp16.npz", allow_pickle=True)
        got[t] = study_pool(d)
    us = got[BASE[0]][0]
    Y = got[BASE[0]][2]
    ref = sum(got[t][1] for t in BASE) / 3.0
    print(f"#17 组合 valid macro-AUC = {ma(Y, ref):.6f}   ({len(us)} Study)\n")

    rows = []
    for f in sorted(C.glob("*_valid_fp16.npz")):
        tag = f.name.replace("_valid_fp16.npz", "")
        if tag in BASE:
            continue
        try:
            d = np.load(f, allow_pickle=True)
            usx, p, y = study_pool(d)
        except Exception:
            continue
        if not np.array_equal(usx, us) or not np.isfinite(p).all():
            continue
        rows.append((tag, ma(y, p), np.corrcoef(ref.ravel(), p.ravel())[0, 1]))

    print(f"扫描 {len(rows)} 个成员\n")
    for lo in (0.800, 0.805, 0.808, 0.810):
        sub = sorted([r for r in rows if r[1] >= lo], key=lambda x: x[2])
        print(f"=== AUC >= {lo}  共 {len(sub)} 个 → 取最异构的 6 个 ===")
        for tag, a, r in sub[:6]:
            print(f"   r={r:.5f}  AUC={a:.6f}  {tag}")
        print()

    print("=== 参照 ===")
    print("   队友 best-auc 四路包：honest 0.813917，test 面 r(#17)=0.97713 → #27=77.73")


if __name__ == "__main__":
    main()
