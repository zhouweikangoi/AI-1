"""患者级成对 bootstrap：估计「两个模型在 test 规模样本上谁高」的噪声。

背景：test 有 1414 Study 但只有 136 个患者（10.4 Study/患者），
train 只有 1.7 Study/患者。Study 级独立假设会严重低估噪声，
必须按患者聚类重采样。

用法：
    python tools/paired_boot.py                 # 成对比较（§6.1 三行）
    python tools/paired_boot.py --single        # 单模型绝对分的 sd（§2.3，0.0160）
    python tools/paired_boot.py --B 2000        # 更大 B

输出仅依赖 runs/.cache_valid_pred/*.npz 与 data/raw/cxr_first/valid.csv，
不训练、不改任何文件。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "runs" / ".cache_valid_pred"
N_CLASS = 10

MODELS = {
    "v7": "v7_cnxT_320_light",
    "v10": "v10_cnxT_384_ema",
    "cap12": "v26b_cap12",
    "v25b": "v25b_320_ema",
}


def prep(tag):
    """载入 valid 缓存 → Study 级 y 与 p（与 predict.py 的聚合口径一致：study 均值）。"""
    d = np.load(CACHE / f"{tag}_valid_fp16.npz", allow_pickle=True)
    sid, y, p = d["sid"], d["y"].astype(float), d["p"].astype(float)

    ys = pd.DataFrame(y)
    ys["sid"] = sid
    ys = ys.groupby("sid").mean()
    idx = pd.Index(ys.index)

    P = np.zeros((len(idx), N_CLASS))
    for c in range(N_CLASS):
        P[:, c] = (
            pd.DataFrame({"sid": sid, "p": p[:, c]})
            .groupby("sid")["p"]
            .mean()
            .reindex(idx)
            .to_numpy()
        )
    return idx, ys.to_numpy(), P


def macro(Y, P, rows):
    out = []
    for c in range(N_CLASS):
        yy = Y[rows, c]
        if yy.min() == yy.max():      # 该次重采样里没有正例或没有负例
            return None
        out.append(roc_auc_score(yy, P[rows, c]))
    return float(np.mean(out))


def subject_index(sid_index):
    v = pd.read_csv(ROOT / "data" / "raw" / "cxr_first" / "valid.csv")
    m = v.drop_duplicates("Study_id").set_index("Study_id")["Subject_id"]
    subj = np.array([m.get(s, s) for s in sid_index])
    return subj, np.unique(subj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=800)
    ap.add_argument("--n-pat", type=int, default=136,
                    help="每次重采样抽多少患者（136 = test 规模；228 = valid 全量）")
    ap.add_argument("--single", action="store_true",
                    help="只算单模型绝对分的 sd（共模偏移，不产生名次差异）")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    D = {k: prep(v) for k, v in MODELS.items() if (CACHE / f"{v}_valid_fp16.npz").exists()}
    idx0, Y, _ = D["v7"]
    for k in D:
        assert D[k][0].equals(idx0), f"{k} 的 Study 集合与 v7 不一致"

    subj, ups = subject_index(idx0)
    print(f"[数据] valid Study={len(idx0)}  患者={len(ups)}  "
          f"重采样 n_pat={args.n_pat}  B={args.B}")

    rng = np.random.default_rng(args.seed)
    all_rows = np.arange(len(idx0))

    full = {k: macro(Y, P, all_rows) for k, (_, _, P) in D.items()}
    print("\n[全量 valid 点估计]")
    for k, v in full.items():
        print(f"  {k:6} {v:.4f}")

    if args.single:
        print(f"\n[单模型绝对分的 sd]（共模偏移，不产生名次差异）")
        for k, (_, P) in [(k, (None, D[k][2])) for k in D]:
            vals = []
            for _ in range(args.B):
                u = rng.choice(ups, size=args.n_pat, replace=True)
                rows = np.concatenate([np.where(subj == x)[0] for x in u])
                v = macro(Y, P, rows)
                if v is not None:
                    vals.append(v)
            vals = np.array(vals)
            print(f"  {k:6} sd={vals.std():.4f}  "
                  f"95%区间宽={np.percentile(vals,97.5) - np.percentile(vals,2.5):.4f}  "
                  f"均值={vals.mean():.4f}")
        return

    # 成对：同一批患者上比较，差异的 sd 才是「谁高」的噪声
    pairs = [("v10", "v7"), ("v25b", "v7"), ("cap12", "v7")]
    diff = {p: [] for p in pairs}
    diff["fusion(v7+v10)"] = []

    for _ in range(args.B):
        u = rng.choice(ups, size=args.n_pat, replace=True)
        rows = np.concatenate([np.where(subj == x)[0] for x in u])
        cached = {k: macro(Y, D[k][2], rows) for k in D}
        if any(v is None for v in cached.values()):
            continue
        for a, b in pairs:
            if a in cached:
                diff[(a, b)].append(cached[a] - cached[b])
        P_f = (D["v7"][2] + D["v10"][2]) / 2
        f = macro(Y, P_f, rows)
        if f is not None:
            diff["fusion(v7+v10)"].append(f - cached["v7"])

    print(f"\n[成对 bootstrap] n_pat={args.n_pat}")
    print(f"  {'对比':22}{'均值':>9}{'sd':>8}{'95%CI':>22}{'P(>0)':>8}")
    for k, arr in diff.items():
        if not arr:
            continue
        arr = np.array(arr)
        name = f"{k[0]} − {k[1]}" if isinstance(k, tuple) else f"{k} − v7"
        print(f"  {name:22}{arr.mean():+9.4f}{arr.std():8.4f}"
              f"   [{np.percentile(arr, 2.5):+.4f},{np.percentile(arr, 97.5):+.4f}]"
              f"{100 * np.mean(arr > 0):7.0f}%")


if __name__ == "__main__":
    main()
