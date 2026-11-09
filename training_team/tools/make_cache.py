#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""预缩放缓存：把原图（1409-4280px）统一缩到 S×S 存盘，训练时直接读小图。

为什么必须做：
    官方原图平均约 2000×2500 像素，单张 JPEG 解码 + resize 约 25-30ms。
    30344 张训练图 × 30ms ÷ 8 进程 ≈ 2 分钟/轮，看似能忍，但实际磁盘是
    机械/半速 SSD，随机读 55GB 时 IO 才是瓶颈（实测远慢于此）。
    缩到 320px 后总量约 850MB，可整份进系统文件缓存 → 每轮 < 1 分钟。

做法：
    遍历 {root}/{split}/{subject}/{study}/{pic}.jpg
    → cv2 解码 → INTER_AREA 缩到 (S,S) → 存到 {out}/{split}/{subject}/{study}/{pic}.jpg
    跳过已存在（可中断续跑）；多进程并行。

⚠️ 缩放方式与 data.py 的 transforms.Resize((S,S)) 完全一致（强制方形），
   所以缓存不会改变模型看到的像素分布，只是把「读取时的缩放」提前到「准备时」。
   缓存尺寸应 ≥ 实际训练尺寸：S=320 可支持 224/256/288/320 训练。

用法：
    python tools/make_cache.py --root data/raw/cxr_first --out data/cache320 --size 320
    python tools/make_cache.py --root data/raw/cxr_first --out data/cache320 --splits test
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from xray_io import read_image, write_image  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_SIZE = 320  # 由主进程设置，子进程继承（fork）/ 通过 initializer 传（spawn）


def _init(size):
    global _SIZE
    _SIZE = size


def _one(job):
    src, dst, size = job
    if dst.exists() and dst.stat().st_size > 0:
        return 0
    img = read_image(src)
    if img is None:
        return -1
    # 与训练期 Resize((S,S)) 一致：直接拉伸到方形，不做 letterbox
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    write_image(dst, small, quality=92)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="数据集根（含 {split}/ 与 {split}.csv）")
    ap.add_argument("--out", required=True, help="缓存输出根")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    jobs = []
    for sp in args.splits:
        d = root / sp
        if not d.is_dir():
            print(f"[跳过] 无目录 {d}")
            continue
        files = [p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT]
        jobs += [(p, out / p.relative_to(root), args.size) for p in files]
        print(f"[{sp}] {len(files)} 张")
    if not jobs:
        raise SystemExit("没有可处理的图像")

    print(f"[总计] {len(jobs)} 张 → {out} ｜ 目标 {args.size}×{args.size} ｜ {args.workers} 进程")
    t0 = time.time()
    done = skip = fail = 0
    with Pool(args.workers, initializer=_init, initargs=(args.size,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, jobs, chunksize=64), 1):
            if r > 0:
                done += 1
            elif r == 0:
                skip += 1
            else:
                fail += 1
            if i % 2000 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"  {i}/{len(jobs)} ｜ 新增 {done} 跳过 {skip} 失败 {fail} ｜ "
                      f"{i/max(el,1e-6):.0f} 张/s ｜ 已用 {el/60:.1f} min", flush=True)
    print(f"[完成] 新增 {done} ｜ 跳过 {skip} ｜ 失败 {fail} ｜ 耗时 {(time.time()-t0)/60:.1f} min")
    print(f"下一步：python code/train.py --data-root {root} --cache {out} ...")


if __name__ == "__main__":
    main()
