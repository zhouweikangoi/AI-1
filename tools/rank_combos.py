"""统一加载 valid 预测（支持图级 npz 与 predict.py 直接输出的 study 级 csv），
按 Study 级宏平均 AUC 对单模型 / 二模型 / 三模型组合排序。

用法：
  python tools/rank_combos.py            # 全部组合 Top-N
  python tools/rank_combos.py v21_cnxB_320   # 只看含指定模型的组合
"""
import sys, os, glob, csv, itertools
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "runs", ".cache_valid_pred")
REF = "v7_cnxT_320_light"          # 用它的 Study 顺序做基准


def study_macro_auc(y, p):
    v = [roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1])
         if 0 < y[:, k].sum() < y.shape[0]]
    return float(np.mean(v))


def load_all():
    """返回 (order, Y, {name: study级概率})"""
    ref = np.load(os.path.join(CACHE, f"{REF}_valid_fp16.npz"), allow_pickle=True)
    sid, y = ref["sid"], ref["y"]
    order = list(dict.fromkeys(sid.tolist()))
    idx = {s: i for i, s in enumerate(order)}
    ys = np.zeros((len(order), y.shape[1]))
    cnt = np.zeros(len(order))
    for i, s in enumerate(sid):
        j = idx[s]; ys[j] += y[i]; cnt[j] += 1
    Y = (ys / cnt[:, None]) > 0.5

    P = {}
    for f in sorted(glob.glob(os.path.join(CACHE, "*.npz"))):
        name = os.path.basename(f).replace("_valid_fp16.npz", "")
        try:
            d = np.load(f, allow_pickle=True)
            if not hasattr(d, "files"):
                raise ValueError
            if set(["p", "y", "sid"]) <= set(d.files):
                ps = np.zeros((len(order), y.shape[1]))
                c = np.zeros(len(order))
                for i, s in enumerate(d["sid"]):
                    j = idx[s]; ps[j] += d["p"][i]; c[j] += 1
                P[name] = ps / c[:, None]
            else:
                raise ValueError(f"未知字段 {d.files}")
        except Exception as e:
            # 不是真 npz（predict.py --out 直接写成 csv 的情况）
            try:
                rows = list(csv.DictReader(open(f, encoding="utf-8")))
                if not rows or "Probability" not in rows[0]:
                    print(f"[跳过] {name}: {e}")
                    continue
                ps = np.zeros((len(order), 10))
                for r in rows:
                    s = r["Study_id"]
                    if s in idx:
                        ps[idx[s], int(r["Predict_class"]) - 1] = float(r["Probability"])
                P[name] = ps
            except Exception as e2:
                print(f"[跳过] {name}: {e2}")
    return order, Y, P


def short(name):
    return (name.replace("_cnxT_", "@").replace("_cnxB_", "B@")
                .replace("_r50_", "R50@").replace("_b0_", "B0@")
                .replace("_cnxS_", "S@").replace("soup_", "soup:"))


def main():
    order, Y, P = load_all()
    print(f"模型 {len(P)} 个 / {len(order)} Study\n")
    singles = sorted(((study_macro_auc(Y, P[n]), n) for n in P), reverse=True)
    print("=== 单模型排名 ===")
    for a, n in singles:
        print(f"  {a:.4f}  {n}")

    res = []
    for k in (2, 3):
        for combo in itertools.combinations(sorted(P), k):
            pm = np.mean([P[c] for c in combo], axis=0)
            res.append((study_macro_auc(Y, pm), combo))
    res.sort(reverse=True)
    print(f"\n=== 组合 Top15（共 {len(res)} 组）===")
    for a, c in res[:15]:
        print(f"  {a:.4f}  {' + '.join(short(x) for x in c)}")

    if len(sys.argv) > 1:
        target = sys.argv[1]
        print(f"\n=== 含 {target} 的组合 Top8 ===")
        n = 0
        for a, c in res:
            if target in c:
                print(f"  {a:.4f}  {' + '.join(short(x) for x in c)}")
                n += 1
                if n >= 8:
                    break


if __name__ == "__main__":
    main()
