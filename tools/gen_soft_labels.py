"""gen_soft_labels.py — 教师（现行三成员融合）在 train 集上生成软标签

为什么值得做（`109` 之后唯一还没试的提分路线）
----------------------------------------------
已知：三成员等权融合独模 A 0.8043 / B 0.8075 / C 0.7999 → 融合 0.8134，融合红利 +0.006。
蒸馏让学生**单模**学到「三成员平均后」的决策面，理论上能把一部分融合红利压进单模。
若学生单模接近 0.810，则可作为第 4 个信息源成员（或替代其中一员），
并且推理成本从 3 次前向降到 1 次。

关键约束（沿用提交口径，不改）
------------------------------
教师推理**必须**走 `predict_file_ens` —— 与 `predict.py` / `cost.py` 同一函数、
同一原图解码、同一 fp16。换成 PackDataset 软标签会与提交通路的像素分布不一致
（实测：同一权重两条通路 Study-AUC 差 0.008，见 predict.py 注释），
那学生学到的是另一个教师的决策面，白做。

产物
----
runs/soft_labels_train.npz
    probs   (N, 10) float32  —— N 与 data/raw/cxr_first/train.csv 的**有效图行数**一致
    sids    (N,)    <U      —— 每行对应的 Study_id，用来断言与 pack 索引同序
    n_skip  int             —— 因找不到 jpg 被跳过的 csv 行数

与 PackDataset 的对齐
---------------------
PackDataset.rows[i] = (原始数组下标 ii, study_id, label)，ii 就是 train.csv 的有效行号，
_train_index.csv 与 train.csv 同序（tools/pack_npy.py 按 csv 原序写盘）。
所以 probs[ii] 直接可用；脚本末尾会断言 sids 与 train_index.csv 的 Study_id 逐行相同。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from data import NUM_CLASSES, XrayDataset          # noqa: E402
from predict import load_models, predict_file_ens  # noqa: E402

TEACHER = (
    "runs/v7_cnxT_320_light/best.pt,"
    "runs/v72_cnxT_320_ema_auc_s33/best.pt,"
    "runs/v31_384ema_auc/best.pt"
)
TEACHER_SIZES = "320,320,512"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/raw/cxr_first")
    ap.add_argument("--ckpt", default=TEACHER)
    ap.add_argument("--sizes", default=TEACHER_SIZES)
    ap.add_argument("--split", default="train")
    ap.add_argument("--pack", default="data/pack320", help="只用于对齐断言，不读像素")
    ap.add_argument("--out", default="runs/soft_labels_train.npz")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, sizes, _metas, device = load_models(args.ckpt, device, amp=True)
    want = [int(x) for x in args.sizes.replace(",", " ").split()]
    if len(want) != len(models):
        raise SystemExit(f"--sizes {len(want)} 个 vs 模型 {len(models)} 个")
    sizes = want
    print(f"[教师] {len(models)} 成员，推理尺寸 {sizes}，fp16", flush=True)

    ds = XrayDataset(args.data_root, split=args.split, train=False)
    items = [(ds.img_root / rel, sid) for rel, sid, _ in ds.rows]
    if args.limit:
        items = items[: args.limit]
    n = len(items)
    print(f"[输入] {args.split}: {n} 张 / {len({s for _, s in items})} Study", flush=True)

    probs = np.zeros((n, NUM_CLASSES), np.float32)
    sids = []
    t0 = time.perf_counter()
    for i, (path, sid) in enumerate(items):
        probs[i] = predict_file_ens(models, device, path, sizes, amp=True)
        sids.append(sid)
        if (i + 1) % 500 == 0 or i + 1 == n:
            el = time.perf_counter() - t0
            eta = el / (i + 1) * (n - i - 1) / 60
            print(f"  {i+1}/{n}  {el:.0f}s  ({(i+1)/el:.1f} 张/s)  ETA {eta:.0f} min",
                  flush=True)

    # ---- 与 pack 索引同序断言（不同序就直接失败，别产出静默错配的软标签）----
    idxf = Path(args.pack) / f"{args.split}_index.csv"
    if idxf.exists() and args.limit is None:
        pack_sid = pd.read_csv(idxf, encoding="utf-8-sig", dtype=str,
                               keep_default_na=False)["Study_id"].tolist()
        if len(pack_sid) != n:
            raise SystemExit(f"!!! pack 索引 {len(pack_sid)} 行 vs 软标签 {n} 行，"
                             "train.csv 与 pack 不同步，先重跑 tools/pack_npy.py")
        bad = [i for i, (a, b) in enumerate(zip(pack_sid, sids)) if a != b]
        if bad:
            raise SystemExit(f"!!! 第 {bad[0]} 行 Study_id 不一致（共 {len(bad)} 处），"
                             "软标签无法按行下标索引")
        print(f"[对齐] 与 {idxf} 逐行相同 ✓", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, probs=probs, sids=np.array(sids), n_skip=0)
    print(f"[保存] {out}  shape={probs.shape}  "
          f"均值={probs.mean():.4f}  范围[{probs.min():.4f}, {probs.max():.4f}]", flush=True)
    print(f"[耗时] {(time.perf_counter()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
