"""生成患者级 k-fold 划分，供 code/train.py --fold 使用。

为什么必须按患者划分：
    test 1414 Study 只来自 136 个患者，同一患者的多张片子高度相关
    （train 实测患者内 ICC=0.154，折算后有效样本量 15351 而非 18513）。
    若按图随机分，同一患者的片子会跨 fold，OOF 分数被泄漏抬高，
    这把"尺子"就自己骗自己了。

为什么用 LPT 而不是随机切：
    患者规模极不均（train 最大 21 个 Study，多数 1 个）。随机切会让各折
    Study 数波动 ±5%，而罕见类的正例数本来就少，波动会被放大。
    LPT（大患者先分配到当前最空的折）能把各折 Study 数控制在 ±0.5% 内。

输出：
    runs/cv/fold{k}.npz   train_rows / valid_rows（train.npy 的行号）
    runs/cv/meta.json     seed / k / 每折统计 / 各折行号校验码

两台机器必须使用同一份 npz；校验码不一致说明划分不同，结果不可合并。
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

NUM_CLASSES = 10


def sha8(a) -> str:
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="data/pack320")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="runs/cv")
    args = ap.parse_args()

    root = Path(args.pack)
    idx = pd.read_csv(root / "train_index.csv", encoding="utf-8-sig",
                      keep_default_na=False,
                      dtype={"Subject_id": str, "Study_id": str,
                             "Predict_class": str})
    subj = idx.Subject_id.values
    study = idx.Study_id.values
    print(f"[数据] {len(idx)} 图 / {len(set(study))} Study / {len(set(subj))} 患者")

    # 患者的 Study 权重：评分单位是 Study，不是图
    pats = list(pd.unique(subj))
    study_of_pat = {p: set(study[subj == p]) for p in pats}
    n_study = {p: len(s) for p, s in study_of_pat.items()}

    rng = np.random.default_rng(args.seed)
    # 大患者优先 + 同规模内随机（LPT 贪心）
    order = sorted(pats, key=lambda p: (-n_study[p], rng.random()))
    load = np.zeros(args.k)
    fold_of = {}
    for p in order:
        f = int(np.argmin(load))
        fold_of[p] = f
        load[f] += n_study[p]

    fold_row = np.array([fold_of[s] for s in subj], dtype=np.int64)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # Study 级标签（同一 Study 内标签已验证 100% 一致，取首行即可）
    lab_of_study = {}
    for s, pc in zip(study, idx.Predict_class):
        if s not in lab_of_study:
            lab_of_study[s] = {int(c) for c in str(pc).split(";") if c}

    stats = []
    print(f"\n{'折':>2} {'图':>6} {'Study':>6} {'患者':>5} "
          f"{'每类正例 Study 数（1..10）':>0}")
    for k in range(args.k):
        va = np.where(fold_row == k)[0]
        tr = np.where(fold_row != k)[0]
        np.savez_compressed(outdir / f"fold{k}.npz",
                            train_rows=tr, valid_rows=va)
        vs = {study[i] for i in va}
        pos = [sum(1 for s in vs if c in lab_of_study[s])
               for c in range(1, NUM_CLASSES + 1)]
        npat = len({subj[i] for i in va})
        print(f"{k:>2} {len(va):>6} {len(vs):>6} {npat:>5}  "
              + " ".join(f"{p:>3}" for p in pos)
              + f"   sha={sha8(va)}")
        stats.append({"fold": k, "rows": int(len(va)),
                      "studies": int(len(vs)), "patients": int(npat),
                      "pos_per_class": pos,
                      "valid_sha8": sha8(va),
                      "train_sha8": sha8(tr)})

    meta = {"seed": args.seed, "k": args.k, "pack": str(root),
            "rows_total": int(len(idx)),
            "studies_total": int(len(set(study))),
            "patients_total": int(len(set(subj))),
            "rule": "LPT 贪心，按患者分组，权重=该患者 Study 数",
            "folds": stats}
    (outdir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    tot = [sum(s["studies"] for s in stats)]
    print(f"\n各折 Study 数极差 {max(s['studies'] for s in stats) - min(s['studies'] for s in stats)}"
          f"（总 {tot[0]}，目标 {tot[0]/args.k:.0f}）")
    print(f"已写入 {outdir}/  —— 两台机器必须 sha 一致才能合并结果")


if __name__ == "__main__":
    main()
