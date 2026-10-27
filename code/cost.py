#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""官方口径推理耗时测试（规则第7条）—— 与 predict.py 共用推理逻辑

官方命令格式：
    python cost.py <submission.csv路径> pictures_100 pictures_5

官方口径（第7条，逐条落实）：
  - 样本：主办方固定 100 张测试图（本地自测用任意图片目录代替）
  - batch=1 串行；连续 3 轮；先每张取 3 轮均值，再对 100 张平均
  - 计时范围："从读取图片文件到写出最终预测结果"，含预处理与后处理
  - 预热：5 张图，不计入成绩
  - 精度：允许 FP16/INT8，须申报（本脚本默认 fp16，--precision fp32 可切）
  - 结果一致性：聚合到 Study 后与 submission.csv 逐行比对（容差 1e-3）

日志输出格式对齐官方示例的 [CONCLUSION] 行，便于提交时直接贴。
"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from data import ID_OFFSET, NUM_CLASSES, study_of
from predict import load_model, predict_file

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def find_images(root: Path):
    imgs = sorted(p for p in root.rglob("*")
                  if p.suffix.lower() in IMG_EXT and p.is_file())
    if not imgs:
        raise FileNotFoundError(f"{root} 下没有任何图像")
    return imgs


def load_submission(path: Path):
    """submission.csv → {study_id: np.array[10]}（Predict_class 为官方 id 1..10）"""
    table = {}
    with Path(path).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["Study_id"].strip()
            k = int(row["Predict_class"]) - ID_OFFSET   # 1..10 → 0..9 索引
            table.setdefault(sid, np.zeros(NUM_CLASSES, np.float32))[k] = \
                float(row["Probability"])
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", help="submission.csv 路径")
    ap.add_argument("pictures_100", help="100 张计时样本目录")
    ap.add_argument("pictures_5", help="5 张预热图目录")
    ap.add_argument("--ckpt", default="runs/best/best.pt",
                    help="权重路径（同目录需有 meta.json）")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16",
                    help="申报用 A6 精度字段")
    args = ap.parse_args()

    device = __import__("torch").device(
        "cuda" if __import__("torch").cuda.is_available() else "cpu")
    amp = args.precision == "fp16" and device.type == "cuda"
    model, device, ma, meta = load_model(args.ckpt, device)
    size = ma["img_size"]
    print(f"[配置] ckpt={args.ckpt} size={size} precision={args.precision} "
          f"device={device} rounds={args.rounds}")

    warm = find_images(Path(args.pictures_5))
    timed = find_images(Path(args.pictures_100))
    print(f"[样本] 预热 {len(warm)} 张 ｜ 计时 {len(timed)} 张")

    # ---- 预热（不计成绩）----
    for p in warm:
        predict_file(model, device, p, size, amp=amp)
    print("[预热] 完成")

    # ---- 计时：batch=1 串行 × rounds 轮，端到端含读文件与后处理（逐张计时）----
    per_img_ms_all = []      # rounds × n_images
    probs_last = None
    for r in range(args.rounds):
        row_ms, probs = [], {}
        for p in timed:
            t0 = time.perf_counter()
            probs[str(p)] = predict_file(model, device, p, size, amp=amp)
            row_ms.append((time.perf_counter() - t0) * 1000)
        per_img_ms_all.append(row_ms)
        probs_last = probs
        print(f"[轮 {r+1}/{args.rounds}] 总耗时 {sum(row_ms)/1000:.2f}s "
              f"({np.mean(row_ms):.1f} ms/张)")

    # 每张取 3 轮均值 → 再对 100 张平均
    per_img_ms = np.mean(np.array(per_img_ms_all), axis=0)
    avg_ms = float(np.mean(per_img_ms))
    keys = [str(p) for p in timed]

    # ---- 一致性校验：逐图概率 → Study 聚合 → 与 submission.csv 比对 ----
    sub = load_submission(args.submission)
    agg, cnt = defaultdict(lambda: np.zeros(NUM_CLASSES, np.float32)), defaultdict(int)
    for key, p in probs_last.items():
        # 必须用完整路径推 Study_id：官方结构是 .../study_XXXXX/pic_XXXXX.jpg，
        # 只传文件名会退化成 pic 主干，导致永远比对到 0 个 Study。
        sid = study_of(key)
        agg[sid] += p
        cnt[sid] += 1
    mismatch = 0
    checked = 0
    for sid, prob in agg.items():
        if sid not in sub:
            continue
        checked += 1
        if not np.allclose(prob / cnt[sid], sub[sid], atol=1e-3):
            mismatch += 1
    print(f"[一致性] 与 submission.csv 比对 {checked} 个 Study，不一致 {mismatch} 个"
          f"（容差 1e-3）")

    verdict = "未超过上限" if avg_ms <= 100 else "⚠️ 超过上限"
    print(f"\n[CONCLUSION] 结论：{len(timed)} 张样本、batch=1 串行、连续 "
          f"{args.rounds} 轮；单张端到端墙钟时间先按每张 {args.rounds} 轮取均值，"
          f"再对 {len(timed)} 张取平均，最终平均耗时 {avg_ms:.0f} ms，{verdict}；"
          f"预测结果与 submission.csv 比对 {checked} 张，不一致 {mismatch} 张；"
          f"推理精度 {args.precision}。")


if __name__ == "__main__":
    main()
