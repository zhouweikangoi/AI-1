#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合成"胸片"数据集：在真实数据下载前端到端验证训练管线。

设计：10 个类别的"病灶"= 固定纵轴位置的高斯亮斑（x 钉在中轴上，
水平翻转后位置不变，标签仍成立），标签按 Dirichlet 制造类别不均衡，
同 Study 1-2 张图共享标签、各自独立加噪/抖动。目标是让模型**能学到东西**
（验证 AUC 应显著 >0.5）——AUC 上不去说明管线有 bug，这正是冒烟测试的意义。

布局与 data.py 约定一致：images/<study_id>_<n>.jpg + labels.csv。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from xray_io import write_image

SIZE = 256
POS_Y = [34 + 21 * k for k in range(10)]  # 10 类病灶的纵轴位置


def render_image(y: np.ndarray, rng) -> np.ndarray:
    img = np.full((SIZE, SIZE), 42.0, np.float32)
    img += rng.normal(0, 12, img.shape)                    # 胶片噪声
    img += rng.uniform(-8, 8)                              # 全局曝光抖动
    for _ in range(3):                                     # 无标签干扰斑（非病灶阴影）
        cx, cy = rng.uniform(20, SIZE - 20, 2)
        sigma = rng.uniform(4, 10)
        amp = rng.uniform(12, 28)
        yy, xx = np.mgrid[0:SIZE, 0:SIZE]
        img += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    for k in np.flatnonzero(y):                            # 病灶亮斑：位置→类别的映射
        cy = POS_Y[k] + rng.uniform(-4, 4)
        sigma = rng.uniform(5.5, 8.5)
        amp = rng.uniform(55, 80)
        img += amp * np.exp(-((xx - SIZE / 2 + rng.uniform(-6, 6)) ** 2
                              + (yy - cy) ** 2) / (2 * sigma ** 2))
    return np.clip(img, 0, 255).astype(np.uint8)


def make_split(out: Path, n_studies: int, probs: np.ndarray, rng, prefix: str):
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n_studies):
        sid = f"{prefix}{i:04d}"
        y = (rng.uniform(0, 1, 10) < probs).astype(np.int64)
        if y.sum() == 0:                                   # 保证每行至少 1 个正类，纯全阴 Study 让 AUC 无从学起
            y[int(rng.integers(0, 10))] = 1
        for n in range(int(rng.integers(1, 3))):
            write_image(out / "images" / f"{sid}_{n}.jpg",
                        render_image(y, rng), quality=92)
        rows.append([sid] + y.tolist())
    pd.DataFrame(rows, columns=["Study_id"] + [f"c{k}" for k in range(10)]) \
        .to_csv(out / "labels.csv", index=False, encoding="utf-8")
    pos = np.array([r[1:] for r in rows])
    print(f"[{out.name}] {n_studies} Studies, 正类率/类: "
          f"{np.round(pos.mean(0), 3).tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mock")
    ap.add_argument("--train-studies", type=int, default=400)
    ap.add_argument("--val-studies", type=int, default=100)
    args = ap.parse_args()
    root = Path(args.out)
    # 类别不均衡：最常见类 ~45% 正类率，最罕见 ~4%
    probs = np.sort(np.random.default_rng(7).dirichlet([3] * 10))[::-1]
    probs = 0.04 + 0.41 * (probs - probs.min()) / (probs.max() - probs.min())
    rng = np.random.default_rng(42)
    make_split(root / "train", args.train_studies, probs, rng, "study")
    make_split(root / "val", args.val_studies, probs, rng, "study")


if __name__ == "__main__":
    main()
