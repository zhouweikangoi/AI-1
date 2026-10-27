#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""造官方耗时/一致性核验的本地替身样本：pictures_100 + pictures_5

官方会给我们两个目录（图片及文件结构与测试集一致）：
    pictures_100/   100 张计时与一致性核验样本
    pictures_5/     5 张预热图，不计成绩

本工具从我们的 test 集里切出等价样本，用于**本地提前复现**官方核验。

关键约束（否则本地自测会假失败）：
  - 必须**整 Study 取图**。submission.csv 是 Study 级（同 Study 多图取均值），
    若某个 Study 只被抽走一部分图，均值口径天然对不上，会被误判"不一致"。
  - 100 张要**刚好 100 张**，且覆盖尽量多的 Study（真实感）。
  - 预热 5 张与 100 张**不重叠**。

用法：
    python tools/make_cost_samples.py --test-root data/raw/cxr_first/test \
        --out data/cost_samples --seed 0
"""
import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def scan(test_root: Path):
    """→ {study_dir: [img, ...]}  保持 subject_XXX/study_XXX/pic_XXX 相对结构"""
    by_study = defaultdict(list)
    for p in sorted(test_root.rglob("*")):
        if p.suffix.lower() in IMG_EXT and p.is_file():
            by_study[p.parent].append(p)
    if not by_study:
        raise FileNotFoundError(f"{test_root} 下没有图像")
    return by_study


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-root", default="data/raw/cxr_first/test")
    ap.add_argument("--out", default="data/cost_samples")
    ap.add_argument("--n-timed", type=int, default=100)
    ap.add_argument("--n-warm", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.test_root)
    by_study = scan(root)
    studies = sorted(by_study)
    rng = random.Random(args.seed)
    rng.shuffle(studies)

    # 先挑几个多图 Study（让测试集里"同 Study 多图"的情况被覆盖到），
    # 再用单图 Study 填满——保证整 Study 取图且总数刚好 n_timed。
    multi = [s for s in studies if len(by_study[s]) >= 3]
    single = [s for s in studies if len(by_study[s]) == 1]
    picked, used = [], 0
    for s in multi[:5]:
        if used + len(by_study[s]) <= args.n_timed:
            picked.append(s)
            used += len(by_study[s])
    for s in single:
        if used + 1 > args.n_timed:
            break
        picked.append(s)
        used += 1
    if used != args.n_timed:
        raise SystemExit(f"整 Study 取图凑不出刚好 {args.n_timed} 张（当前 {used}），"
                         f"把 --n-timed 调大或换 --seed")

    # 预热图从不含在 picked 里的 Study 中取单图
    warm_pool = [s for s in single if s not in set(picked)]
    picked_set = set(picked)
    warm_pool = [s for s in studies if s not in picked_set and len(by_study[s]) == 1]
    warm = warm_pool[:args.n_warm]
    if len(warm) < args.n_warm:
        raise SystemExit("可用的预热图不足")

    out = Path(args.out)
    for sub, dirs in (("pictures_100", picked), ("pictures_5", warm)):
        dst_root = out / sub
        if dst_root.exists():
            shutil.rmtree(dst_root)
        n = 0
        for s in dirs:
            rel = s.relative_to(root)          # subject_XXX/study_XXX
            (dst_root / rel).mkdir(parents=True, exist_ok=True)
            for img in by_study[s]:
                shutil.copy2(img, dst_root / rel / img.name)
                n += 1
        print(f"[输出] {dst_root}：{len(dirs)} 个 Study / {n} 张图")

    print(f"\n[用法] python code/cost.py submission.csv "
          f"{out/'pictures_100'} {out/'pictures_5'} "
          f"--ckpt runs/v0_b0_224_pre/best.pt --precision fp16 "
          f"--full-root {root}")


if __name__ == "__main__":
    main()
