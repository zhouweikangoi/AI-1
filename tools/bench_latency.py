#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""推理延迟基准：按官方口径（batch=1、端到端、3 轮取均值）测不同输入尺寸。

为什么需要
----------
规则第九条（二）：耗时**在主办方指定硬件（T4）上复测**，100 张 × batch=1 ×
连续 3 轮，每张先取 3 轮均值再对 100 张求平均；≤100ms 正常认定，
100~150ms 暂不认定（限一次整改），>150ms 直接不予认定。

本机是 4060 Laptop（Ada），T4 是 Turing：算力约 0.5~0.6 倍，显存带宽反而
略高（320 vs 256 GB/s），而 CPU 解码通常更慢。所以本机数字必须留出余量，
不能把 41ms 当成"还有 59ms 可用"。

用法
----
  python tools/bench_latency.py --ckpt runs/v0_b0_224_pre/best.pt \
      --data-root data/raw/cxr_first --sizes 224 256 320 384
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from data import XrayDataset                              # noqa: E402
from predict import load_model, predict_file              # noqa: E402
from xray_io import read_image_sized                      # noqa: E402


def bench(paths, model, device, size, rounds=3, warmup=3):
    # 预热（不计入）
    for p in paths[:warmup]:
        predict_file(model, device, p, size, amp=True)
    torch.cuda.synchronize()

    per_img = []
    for _ in range(rounds):
        batch = []
        for p in paths:
            t0 = time.perf_counter()
            predict_file(model, device, p, size, amp=True)
            batch.append((time.perf_counter() - t0) * 1000)
        per_img.append(batch)
    m = np.array(per_img)                     # (rounds, n)
    return m.mean(axis=0)                     # 每张 3 轮均值


def bench_decode(paths, size):
    for p in paths[:3]:
        read_image_sized(Path(p), target=size * 2)
    ts = []
    for _ in range(3):
        for p in paths:
            t0 = time.perf_counter()
            read_image_sized(Path(p), target=size * 2)
            ts.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--sizes", type=int, nargs="+", default=[224, 256, 320, 384])
    ap.add_argument("--n", type=int, default=30, help="样本数（官方是 100）")
    ap.add_argument("--t4-factor", type=float, default=1.7,
                    help="本机→T4 保守放大系数")
    args = ap.parse_args()

    model, device, ma, _ = load_model(Path(args.ckpt))
    ds = XrayDataset(args.data_root, split=args.split, size=224, train=False)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ds), min(args.n, len(ds)), replace=False)
    paths = [ds.img_root / ds.rows[i][0] for i in idx]

    print(f"[基准] {len(paths)} 张，batch=1，3 轮取均值；"
          f"GPU={torch.cuda.get_device_name()}")
    print(f"\n{'尺寸':>6} {'解码ms':>8} {'端到端ms':>10} {'P95ms':>7} "
          f"{'推算T4@%.1fx' % args.t4_factor:>12}")
    print("-" * 50)
    rows = []
    for s in args.sizes:
        dec = bench_decode(paths, s)
        lat = bench(paths, model, device, s)
        mean, p95 = float(lat.mean()), float(np.percentile(lat, 95))
        proj = mean * args.t4_factor
        rows.append((s, dec, mean, p95, proj))
        flag = "" if proj <= 75 else ("  ⚠️贴线" if proj <= 100 else "  ❌预计超限")
        print(f"{s:>6} {dec:>8.1f} {mean:>10.1f} {p95:>7.1f} "
              f"{proj:>12.1f}{flag}")
    print("-" * 50)
    print("解读：本机→T4 系数取 %.1f 是保守值。推算 ≤75ms 视为安全"
          "（留 25%% 余量），75~100 贴线，>100 不可接受。" % args.t4_factor)


if __name__ == "__main__":
    main()
