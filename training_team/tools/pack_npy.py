#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 cache 里的零散 jpg 打包成单个 uint8 .npy，用 memmap 读。

为什么必须打包（2026-10-27 实测，本机环境）：
    Windows Defender 实时扫描对"文件打开"做了全局限流 —— 实测约 100 次/秒，
    且被**所有进程共享**。于是 DataLoader 的 num_workers 越多越慢：

        num_workers=0 -> 776 图/s      num_workers=1 -> 102 图/s
        num_workers=4 ->  30 图/s      num_workers=8 ->  15 图/s

    吞吐 × 进程数 恒等于 ≈100，说明瓶颈不在 CPU 也不在磁盘，而在每次 open 的系统调用。
    打包成一个 .npy 后，每个 worker 只 open 一次（memmap），
    之后全是内存映射读，彻底绕开这个限流。

产物：
    <out>/train.npy         uint8 [N, S, S, 3]（RGB，已 resize 成方形）
    <out>/train_index.csv   Subject_id, Study_id, Predict_class（与 .npy 行号一一对应）
    valid/test 同理

用法：
    python tools/pack_npy.py --cache data/cache320 --raw data/raw/cxr_first --out data/pack320
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from xray_io import read_image_sized  # noqa: E402


def pack_split(raw_root: Path, cache_root: Path, split: str, out: Path, size: int):
    df = pd.read_csv(raw_root / f"{split}.csv", encoding="utf-8-sig",
                     dtype={"Dicom_id": str, "Subject_id": str, "Study_id": str})
    has_label = "Predict_class" in df.columns
    n = len(df)
    arr = np.lib.format.open_memmap(out / f"{split}.npy", mode="w+",
                                    dtype=np.uint8, shape=(n, size, size, 3))
    keep = []
    for i, r in enumerate(df.itertuples(index=False)):
        rel = Path(r.Subject_id) / r.Study_id / f"{r.Dicom_id}.jpg"
        src = cache_root / split / rel
        if not src.exists():
            src = raw_root / split / rel
        # 用降采样解码：原图中位 2544px，全解码 32.5ms/张（实测 6.3 张/s，
        # 30344 张要 80 分钟）；按目标边长选档位解码约 20ms，快 3 倍以上。
        # 与推理通路 read_image_sized 同一套语义，pack 内容与线上一致。
        img = read_image_sized(src, size)
        if img is None:
            raise RuntimeError(f"读不到 {src}")
        if img.shape[0] != size or img.shape[1] != size:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        arr[i] = img[:, :, ::-1]                   # BGR→RGB
        pos = r.Predict_class if has_label else ""
        keep.append((r.Subject_id, r.Study_id, pos))
        if (i + 1) % 5000 == 0 or i + 1 == n:
            print(f"  {split}: {i+1}/{n}", flush=True)
    arr.flush()
    del arr
    idx = pd.DataFrame(keep, columns=["Subject_id", "Study_id", "Predict_class"])
    idx.to_csv(out / f"{split}_index.csv", index=False, encoding="utf-8")
    print(f"[{split}] {n} 张 → {out/f'{split}.npy'} "
          f"({(out/f'{split}.npy').stat().st_size/2**30:.2f} GB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="tools/make_cache.py 产出的 jpg 缓存")
    ap.add_argument("--raw", required=True, help="原始数据根（取 csv）")
    ap.add_argument("--out", required=True, help="打包输出根")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    args = ap.parse_args()

    cache, raw, out = Path(args.cache), Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for sp in args.splits:
        pack_split(raw, cache, sp, out, args.size)
    print(f"[完成] 打包目录：{out}（训练时加 --pack {out}）")


if __name__ == "__main__":
    main()
