"""输入尺寸扫描（FixRes 检验）：训练尺寸固定，只换推理尺寸。

动机：肺部阴影/肺炎/肺实变是弥漫性纹理类，valid AUC 只有 0.73~0.78，
     很可能是下采样把纹理磨平了。若模型在更大尺寸上推理更好，说明
     "信息被裁掉了"，值得为此改训练分辨率；若更差，说明就是标签噪声。

用法：
    python tools/eval_size.py --ckpt runs/v7_cnxT_320_light/best.pt --sizes 320 384 448
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from metrics import aggregate_study, macro_auc  # noqa: E402
from predict import load_model, predict_file  # noqa: E402
from data import XrayDataset  # noqa: E402


def view_of_study(data_root, split):
    df = pd.read_csv(f"{data_root}/{split}.csv", encoding="utf-8-sig", dtype=str)
    return (df.assign(ViewPosition=df.ViewPosition.fillna("NA"))
              .groupby("Study_id").ViewPosition
              .agg(lambda x: x.value_counts().idxmax()).to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", default="data/raw/cxr_first")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--sizes", type=int, nargs="+", default=[320, 384, 448])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    model, device, margs, _ = load_model(args.ckpt, None)
    train_size = margs.get("img_size", 320)
    print(f"checkpoint 训练尺寸 = {train_size}  模型 = {margs.get('model')}")

    ds = XrayDataset(args.data_root, split=args.split, size=train_size, train=False)
    rows = ds.rows
    if args.limit:
        rows = rows[: args.limit]
    paths = [ds.img_root / r[0] for r in rows]
    y = np.stack([r[2] for r in rows])
    sid = [r[1] for r in rows]

    # 目标体位权重取 test 的 Study 级构成
    tgt_df = pd.read_csv(f"{args.data_root}/test.csv", encoding="utf-8-sig", dtype=str)
    vp_mode = (tgt_df.assign(ViewPosition=tgt_df.ViewPosition.fillna("NA"))
                     .groupby("Study_id").ViewPosition
                     .agg(lambda x: x.value_counts().idxmax()))
    tgt = (vp_mode.value_counts(normalize=True)).to_dict()
    vp_valid = view_of_study(args.data_root, args.split)
    vp_stu = np.array([vp_valid.get(s, "NA") for s in dict.fromkeys(sid)])

    base = None
    for size in args.sizes:
        t0 = time.time()
        probs = []
        for p in paths:
            probs.append(predict_file(model, device, p, size, amp=True))
        dt = (time.time() - t0) / len(paths) * 1000
        P = np.stack(probs)
        ys, ps = aggregate_study(y, P, sid)
        auc, per = macro_auc(ys, ps)
        # 按 test 体位构成加权（用于选优的同一口径）
        tot, wsum = 0.0, 0.0
        for v, w in tgt.items():
            m = vp_stu == v
            if m.sum() < 10:
                continue
            a, _ = macro_auc(ys[m], ps[m])
            tot += a * w
            wsum += w
        auc_view = tot / wsum if wsum else float("nan")
        if base is None:
            base = auc
        print(f"size={size:4d}  {dt:5.1f}ms/张  Study AUC={auc:.4f} ({auc-base:+.4f})  "
              f"view加权={auc_view:.4f}")
        print("     逐类: " + " ".join(f"{i+1}:{v:.3f}" for i, v in enumerate(per)))


if __name__ == "__main__":
    main()
