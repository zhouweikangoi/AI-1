#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真实数据落地后的第一步：数据体检（D1 任务"确认本地可读、类别映射无误"）

用法：
    python code/inspect_data.py --root <官方数据集解压目录>

做四件事：目录结构概览、图像尺寸/通道抽样统计、Study 聚合方式推断、
标注文件的类别分布与共现。输出结论决定 data.py 适配层怎么写——
先跑这个，再动代码。
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from xray_io import read_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--sample", type=int, default=300, help="尺寸统计抽样数")
    args = ap.parse_args()
    root = Path(args.root)

    print("=" * 60)
    print(f"[结构] {root}")
    for p in sorted(root.iterdir())[:30]:
        kind = "DIR " if p.is_dir() else "FILE"
        size = f"{p.stat().st_size/1e6:.1f}MB" if p.is_file() else ""
        print(f"  {kind} {p.name} {size}")
    imgs = list(root.rglob("*.jpg")) + list(root.rglob("*.jpeg")) + \
        list(root.rglob("*.png")) + list(root.rglob("*.JPG"))
    csvs = list(root.rglob("*.csv"))
    print(f"[总量] 图像 {len(imgs)} | csv {len(csvs)}: "
          f"{[c.name for c in csvs][:10]}")

    if imgs:
        sizes, exts = Counter(), Counter()
        step = max(1, len(imgs) // args.sample)
        for p in imgs[::step]:
            img = read_image(p)
            if img is not None:
                sizes[(img.shape[0], img.shape[1])] += 1
                exts[p.suffix] += 1
        print(f"[抽样尺寸] {len(sizes)} 种，Top5: {sizes.most_common(5)}")
        print(f"[扩展名] {dict(exts)}")
        names = [p.name for p in imgs[:5]]
        print(f"[命名样例] {names}")

    if csvs:
        for c in csvs[:3]:
            df = pd.read_csv(c, nrows=5)
            print(f"\n[{c.name}] 列: {list(df.columns)}")
            print(df.head(3).to_string())
        lab = next((c for c in csvs
                    if pd.read_csv(c, nrows=1).shape[1] >= 10), None)
        if lab is not None:
            df = pd.read_csv(lab)
            num = df.select_dtypes("number")
            if num.shape[1] >= 10:
                y = (num.iloc[:, -10:] > 0).to_numpy()
                print(f"\n[{lab.name}] {len(df)} 行")
                print(f"[类别正类率] {np.round(y.mean(0), 4).tolist()}")
                print(f"[每行正类数] 均值 {y.sum(1).mean():.2f} | "
                      f"全阴行占比 {(y.sum(1)==0).mean():.3f}")
                co = (y.T @ y)
                np.fill_diagonal(co, 0)
                i, j = np.unravel_index(co.argmax(), co.shape)
                print(f"[最强共现] 类{i}+类{j} 共 {co[i,j]} 次")


if __name__ == "__main__":
    main()
