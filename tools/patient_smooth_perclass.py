"""逐类患者内平滑：因为 AUC 是逐类算的，w 也应该逐类给。

依据：官方补充说明第七条（一）明确允许"对同一患者的多个测试图像做确定性聚合，
不拟合参数、不用测试集统计量/标签"。逐类 w 在 valid 上固定，推理时不变 → 合规。

思路：同患者多 Study 的标签逐类一致率是 81%~96%（`44` §5），
    一致率高的类应该能用更大的 w，一致率低的类只能用很小甚至 0 的 w。
    全局单一 w 是在"高一致类欠平滑 / 低一致类过平滑"之间折中。

输出：
  1. 逐类一致率（train/valid）
  2. 逐类 w 扫描曲线 → 最优 w 与增益
  3. 用"逐类最优 w"重算 macro，给上界（含选择偏差）
  4. 用留一患者交叉验证（LOPO）给一个无偏估计
"""
import os, csv, collections, json
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "runs", ".cache_valid_pred")
CLASSES = ["EnlargedCM", "Pneumothorax", "Consolidation", "Pneumonia", "Edema",
           "Cardiomegaly", "Atelectasis", "LungOpacity", "PleuralEff", "NoFinding"]


def load_pred(name):
    p = os.path.join(CACHE, f"{name}_valid_fp16.npz")
    if not os.path.exists(p):
        p = os.path.join(CACHE, f"{name}.npz")
    d = np.load(p, allow_pickle=True)
    return d["p"], d["y"], d["sid"]


def to_study(p, y, sid):
    order = list(dict.fromkeys(sid.tolist()))
    idx = {s: i for i, s in enumerate(order)}
    ps = np.zeros((len(order), p.shape[1]))
    ys = np.zeros((len(order), y.shape[1]))
    cnt = np.zeros(len(order))
    for i, s in enumerate(sid):
        j = idx[s]
        ps[j] += p[i]; ys[j] += y[i]; cnt[j] += 1
    return order, ps / cnt[:, None], (ys / cnt[:, None] > 0.5).astype(float)


def sub_map():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data/raw/cxr_first/valid.csv"),
                                   encoding="utf-8")))
    return {r["Study_id"]: r["Subject_id"] for r in rows}


def perclass_auc(y, p):
    out = []
    for c in range(y.shape[1]):
        out.append(roc_auc_score(y[:, c], p[:, c]) if 0 < y[:, c].sum() < len(y) else np.nan)
    return np.array(out)


def main():
    names = ["v10_cnxT_384_ema", "v7_cnxT_320_light"]
    ps = []
    for n in names:
        p, y, sid = load_pred(n)
        order, ps_c, ys = to_study(p, y, sid)
        ps.append(ps_c)
    P = np.mean(ps, axis=0)
    m = sub_map()
    subs = np.array([m[s] for s in order])
    groups = collections.defaultdict(list)
    for i, s in enumerate(subs):
        groups[s].append(i)

    print(f"Study {len(order)} / 患者 {len(groups)} / {len(order)/len(groups):.2f} Study/患者\n")

    # 1) 逐类患者内一致率
    print("=== 逐类患者内标签一致率（同患者 Study 对中标签相同的比例）===")
    print(f"{'类':<15}{'患者数(>=2)':>12}{'对数':>8}{'一致率':>10}")
    for c in range(10):
        same, tot = 0, 0
        for s, idxs in groups.items():
            if len(idxs) < 2:
                continue
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    tot += 1
                    if ys[idxs[a], c] == ys[idxs[b], c]:
                        same += 1
        print(f"{CLASSES[c]:<15}{sum(1 for v in groups.values() if len(v)>=2):>12}"
              f"{tot:>8}{same/max(tot,1):>10.3f}")

    # 2) 逐类 w 扫描
    ws = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    print("\n=== 逐类 w 扫描（macro 用的该类 AUC 单独算）===")
    print(f"{'类':<15}" + "".join(f"{w:>8.1f}" for w in ws) + f"{'最优w':>8}{'Δ':>9}")
    best_w = np.zeros(10)
    for c in range(10):
        row = []
        for w in ws:
            Pw = P.copy()
            for idxs in groups.values():
                g = P[idxs, c].mean()
                for i in idxs:
                    Pw[i, c] = (1 - w) * P[i, c] + w * g
            row.append(roc_auc_score(ys[:, c], Pw[:, c]))
        k = int(np.argmax(row))
        best_w[c] = ws[k]
        print(f"{CLASSES[c]:<15}" + "".join(f"{v:>8.4f}" for v in row)
              + f"{ws[k]:>8.1f}{row[k]-row[0]:>+9.4f}")

    base = perclass_auc(ys, P)
    print(f"\n基线 macro = {np.nanmean(base):.4f}")
    print(f"最优 w = {best_w.tolist()}")

    # 3) 应用逐类 w
    Pw = P.copy()
    for c in range(10):
        w = best_w[c]
        for idxs in groups.values():
            g = P[idxs, c].mean()
            for i in idxs:
                Pw[i, c] = (1 - w) * P[i, c] + w * g
    print(f"逐类最优 w 的 macro = {np.nanmean(perclass_auc(ys, Pw)):.4f}  "
          f"(含选择偏差，是上界)")

    # 4) LOPO 无偏估计：留出一个患者，其余患者上选 w，再评这个患者
    print("\n=== 留一患者交叉验证（无偏）===")
    pats = list(groups.keys())
    pred = np.zeros_like(P)
    for hold in pats:
        tr_idx = [i for s in pats if s != hold for i in groups[s]]
        w_sel = np.zeros(10)
        for c in range(10):
            best, bv = 0.0, -1
            for w in ws:
                col = P[tr_idx, c].copy()
                # 在训练患者上做同样的平滑，再评
                tmp = {}
                for s in pats:
                    if s == hold:
                        continue
                    idxs = groups[s]
                    g = P[idxs, c].mean()
                    tmp[s] = [(1 - w) * P[i, c] + w * g for i in idxs]
                flat = [v for s in pats if s != hold for v in tmp[s]]
                ytr = ys[tr_idx, c]
                if 0 < ytr.sum() < len(ytr):
                    a = roc_auc_score(ytr, flat)
                    if a > bv:
                        bv, best = a, w
            w_sel[c] = best
        for c in range(10):
            idxs = groups[hold]
            g = P[idxs, c].mean()
            for i in idxs:
                pred[i, c] = (1 - w_sel[c]) * P[i, c] + w_sel[c] * g
    a_lopo = np.nanmean(perclass_auc(ys, pred))
    print(f"LOPO macro = {a_lopo:.4f}   （基线 {np.nanmean(base):.4f}，Δ {a_lopo-np.nanmean(base):+.4f}）")

    json.dump({"base": float(np.nanmean(base)), "best_w": best_w.tolist(),
               "insample": float(np.nanmean(perclass_auc(ys, Pw))),
               "lopo": float(a_lopo)},
              open(os.path.join(ROOT, "runs", "patient_smooth_perclass.json"), "w"), indent=1)
    print("\n→ runs/patient_smooth_perclass.json")


if __name__ == "__main__":
    main()
