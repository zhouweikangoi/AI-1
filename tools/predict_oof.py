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

    # 带 hflip TTA（原图与水平翻转各前向一次，概率取平均）
    python tools/predict_oof.py --fold runs/cv/fold0.npz \
        --ckpt runs/cv_v7_fold0/best.pt --tta hflip --out runs/cv/oof_tta_fold0.npz

    # 自检：同一张图，TTA 通路在 tta=none 时须与 predict_file_ens 逐位一致
    python tools/predict_oof.py --fold runs/cv/fold0.npz \
        --ckpt runs/cv_v7_fold0/best.pt --self-test

为什么 TTA 不复用 code/predict.py
---------------------------------
`predict_file_ens` 是 predict.py 与 cost.py 共用的**唯一推理函数**（规则第 7 条，
逐张比对必须 0 张不一致）。往里面加 TTA 分支等于改动提交推理通路，
风险远大于收益。所以 TTA 只在 OOF 实验里另写一份，**不进提交包**。
代价是代码重复；为此提供 `--self-test`，用 tta=none 与 predict_file_ens 对拍，
把"重复代码走偏"这件事变成可自动检查的。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from data import XrayDataset, NUM_CLASSES                        # noqa: E402
from predict import (load_models, predict_file_ens, aggregate_study,  # noqa: E402
                     macro_auc, get_val_fast)


@torch.inference_mode()
def predict_file_tta(models, device, path, size, amp=True, tta="none", vps=None):
    """predict_file_ens 的 TTA 版：**解码仍只做一次**，翻转作用在同一个张量上。

    与 predict_file_ens 的唯一差别是前向次数（tta=hflip 时每个模型 2 次）。
    解码占总耗时约 25ms/张，若翻转时重新读图，TTA 的代价会翻倍且失去可比性。
    """
    from xray_io import read_image_sized
    import cv2

    sizes = list(size) if isinstance(size, (list, tuple)) else [size] * len(models)
    if len(sizes) != len(models):
        raise ValueError(f"size 个数 {len(sizes)} 与模型数 {len(models)} 不匹配")
    if vps is None:
        vps = [None] * len(models)

    smax = max(sizes)
    img = read_image_sized(Path(path), target=smax)
    if img is None:
        raise RuntimeError(f"读不到 {path}（中文路径必须走 xray_io）")
    use_amp = amp and device.type == "cuda"

    views = [False] if tta == "none" else [False, True]
    acc = None
    with torch.amp.autocast("cuda", enabled=use_amp):
        for m, s, v in zip(models, sizes, vps):
            im2 = img if s == smax else cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
            x = get_val_fast(s)(im2).unsqueeze(0).to(device, non_blocking=True)
            sub = None
            for flip in views:
                xx = torch.flip(x, [-1]) if flip else x
                if getattr(m, "view_film", None) is not None:
                    if v is None:
                        raise ValueError("条件化模型需要 vp，但调用方没给")
                    p = torch.sigmoid(m(xx, torch.tensor([int(v)], device=device)).float())
                else:
                    p = torch.sigmoid(m(xx).float())
                sub = p if sub is None else sub + p
            sub = sub / len(views)
            acc = sub if acc is None else acc + sub
    return (acc / len(models))[0].cpu().numpy()


def self_test(rows, ds, models, sizes, device, use_amp):
    """TTA 通路（tta=none）必须与 predict_file_ens 逐位一致。"""
    worst = 0.0
    for r in rows[:5]:
        rel, _, _ = ds.rows[r]
        path = ds.img_root / rel
        a = predict_file_ens(models, device, path, sizes, amp=use_amp)
        b = predict_file_tta(models, device, path, sizes, amp=use_amp, tta="none")
        worst = max(worst, float(np.abs(a - b).max()))
    ok = worst < 1e-5
    print(f"[自检] tta=none vs predict_file_ens  max|Δ| = {worst:.2e}  → {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("TTA 通路与提交通路不一致，先别跑大规模推理")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, help="runs/cv/foldN.npz")
    ap.add_argument("--ckpt", required=True, help="该 fold 训练出的 best.pt")
    ap.add_argument("--data-root", default="data/raw/cxr_first")
    ap.add_argument("--out", default=None)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--tta", default="none", choices=["none", "hflip"])
    ap.add_argument("--self-test", action="store_true", help="只对拍 5 张图，不写输出")
    args = ap.parse_args()

    z = np.load(args.fold)
    rows = z["valid_rows"]                       # 属于本折"验证"侧的行号
    print(f"[OOF] {Path(args.fold).name}: {len(rows)} 张图待推理  tta={args.tta}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, sizes, metas, device = load_models(args.ckpt, device, amp=args.amp)
    size = max(sizes)
    use_amp = args.amp and device.type == "cuda"

    root = Path(args.data_root)
    ds = XrayDataset(root, split="train", size=size, train=False)
    if len(ds.rows) != 30344:
        # 行号来自 csv，必须先保证索引没被缺图过滤打乱
        raise RuntimeError(f"XrayDataset 行数 {len(ds.rows)} != 30344，行号会错位")

    if args.self_test:
        self_test(rows, ds, models, sizes, device, use_amp)
        return
    if not args.out:
        raise SystemExit("--out 必填（除非 --self-test）")

    n = len(rows)
    p = np.zeros((n, NUM_CLASSES), np.float32)
    y = np.zeros((n, NUM_CLASSES), np.float32)
    sid = []
    t0 = time.perf_counter()
    for k, r in enumerate(rows):
        rel, s, lab = ds.rows[r]
        p[k] = predict_file_tta(models, device, ds.img_root / rel, sizes,
                                amp=use_amp, tta=args.tta)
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
