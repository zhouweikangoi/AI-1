#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练环境冒烟测试（复用 走进照片 项目的 .venv，为人工智能挑战赛 D2-D3 铺路）

用 zhoujingzhaopian/.venv 的 python 运行：
    E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe tools/env_smoke_test.py

测三件事：
  1. EfficientNet-B0 @224 batch32 AMP 训练吞吐 + 显存峰值 → 估算一个 epoch 耗时
  2. 单图推理延迟（batch1, fp16）→ 对 100ms 红线做本地 sanity check（官方在 T4 上测）
  3. 中文路径图像读写：np.fromfile/imdecode 可行，cv2.imread/imwrite 静默失败（复刻
     走进照片 restore_photo.py 已踩过的坑，本赛工作区路径同为中文）
"""
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0

DEV = torch.device("cuda")


def bench_train() -> None:
    model = efficientnet_b0(weights=None).to(DEV).train()
    model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 10)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.BCEWithLogitsLoss()
    x = torch.randn(32, 3, 224, 224, device=DEV)
    y = torch.rand(32, 10, device=DEV)

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            loss = crit(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 30
    for _ in range(n):
        step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n
    img_s = 32 / dt
    print(f"[训练] {dt*1000:.1f} ms/iter（B0@224, batch32, AMP）"
          f" -> {img_s:.0f} img/s")
    print(f"[显存] 峰值 {torch.cuda.max_memory_allocated()/2**30:.2f} GiB / 8 GiB")
    print(f"[估算] 18513 张图 1 epoch ≈ {18513/img_s/60:.1f} min（10 epoch ≈ {18513/img_s/60*10:.0f} min）")


def bench_infer() -> None:
    model = efficientnet_b0(weights=None).to(DEV).eval()
    x = torch.randn(1, 3, 224, 224, device=DEV)
    with torch.inference_mode(), torch.amp.autocast("cuda"):
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            model(x)
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 50 * 1000
    print(f"[推理] {ms:.1f} ms/图（B0@224, batch1, fp16, 4060 Laptop）"
          f" —— 100ms 红线本地 sanity 通过" if ms < 100 else
          f"[推理] {ms:.1f} ms/图 —— 超红线，需排查")


def bench_chinese_path() -> None:
    d = Path(__file__).resolve().parent
    img = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    p = d / "临时_测试图.jpg"
    ok, buf = cv2.imencode(".jpg", img)
    buf.tofile(str(p))
    back = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    print(f"[中文路径] imencode+tofile / fromfile+imdecode 往返: "
          f"{'成功 ' + str(back.shape) if back is not None else '失败'}")
    r = cv2.imread(str(p))
    print(f"[中文路径] cv2.imread 直接读: "
          f"{'None —— 静默失败（坑确认）' if r is None else '意外成功'}")
    p.unlink()


if __name__ == "__main__":
    print(f"环境: torch {torch.__version__} | torchvision "
          f"{__import__('torchvision').__version__} | {torch.cuda.get_device_name(0)}")
    bench_train()
    bench_infer()
    bench_chinese_path()
