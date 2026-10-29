#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按 fold 的 valid_rows 推理，产出 OOF（out-of-fold）预测。

为什么用 XrayDataset 而不是 PackDataset
---------------------------------------
OOF 的用途是"用 train 的 15351 个有效观测评估配置"，评估口径必须与线上提交一致：
线上走 read_image_sized 读原图（唯一通路），所以 OOF 也读原图。
若用 320 预缩放缓存推理，同权重 Study-AUC 会偏 0.008（见 code/predict.py 注释），
15 倍样本量带来的分辨率提升会被 0.008 的口径差直接吃掉。

产物格式与 runs/.cache_valid_pred/*.npz 保持一致：
    sid[N] str, y[N,10] float32, p[N,10] float32   （图级）
供 tools/rank_combos.py 直接读取。

用法：
    python tools/predict_oof.py --fold runs/cv/fold0.npz \
        --ckpt runs/cv_v7_fold0/best.pt --out runs/cv/oof_fold0.npz
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from data import XrayDataset, NUM_CLASSES          # noqa: E402
from predict import load_models, predict_file_ens, aggregate_study, macro_auc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, help="runs/cv/foldN.npz")
    ap.add_argument("--ckpt", required=True, help="该 fold 训练出的 best.pt")
    ap.add_argument("--data-root", default="data/raw/cxr_first")
    ap.add_argument("--out", required=True)
    ap.add_argument("--amp", action="store_true", default=True)
    args = ap.parse_args()

    z = np.load(args.fold)
    rows = z["valid_rows"]                       # 属于本折"验证"侧的行号
    print(f"[OOF] {Path(args.fold).name}: {len(rows)} 张图待推理")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, sizes, metas, device = load_models(args.ckpt, device, amp=args.amp)
    size = max(sizes)
    use_amp = args.amp and device.type == "cuda"

    root = Path(args.data_root)
    ds = XrayDataset(root, split="train", size=size, train=False)
    if len(ds.rows) != 30344:
        # 行号来自 csv，必须先保证索引没被缺图过滤打乱
        raise RuntimeError(f"XrayDataset 行数 {len(ds.rows)} != 30344，行号会错位")

    n = len(rows)
    p = np.zeros((n, NUM_CLASSES), np.float32)
    y = np.zeros((n, NUM_CLASSES), np.float32)
    sid = []
    t0 = time.perf_counter()
    for k, r in enumerate(rows):
        rel, s, lab = ds.rows[r]
        p[k] = predict_file_ens(models, device, ds.img_root / rel, sizes, amp=use_amp)
        y[k] = lab
        sid.append(s)
        if (k + 1) % 1000 == 0 or k + 1 == n:
            el = time.perf_counter() - t0
            print(f"  {k+1}/{n}  {el:.0f}s  ({(k+1)/el:.0f} 张/s)", flush=True)

    sid = np.array(sid)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, sid=sid, y=y, p=p, rows=rows)

    ys, ps = aggregate_study(y, p, sid)
    auc, _ = macro_auc(ys, ps)
    print(f"[OOF] Study 级 Macro-AUC = {auc:.4f}（{len(ys)} Study）→ {out}")


if __name__ == "__main__":
    main()
