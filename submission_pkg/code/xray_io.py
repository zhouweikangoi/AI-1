#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""中文路径安全的图像读写（自 走进照片 pipeline/restore_photo.py 移植）

cv2.imread/imwrite 在 Windows 上不支持非 ASCII 路径——不报错、静默返回 None/不落盘。
本赛工作区路径为中文（E:\\python\\project\\人工智能挑战赛），所有图像读写必须走这里。
"""
from pathlib import Path

import cv2
import numpy as np


def read_image(path) -> "np.ndarray | None":
    """BGR uint8；读不到返回 None"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def write_image(path, img: np.ndarray, quality: int = 95) -> None:
    ext = Path(path).suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"图像编码失败: {path}")
    buf.tofile(str(path))


# JPEG 解码降采样档位：cv2 的 IMREAD_REDUCED_COLOR_N 让解码器直接在 DCT 域
# 出 1/N 尺寸，避免把 3000px 全解出来再缩到 224（后者是 100ms 红线的主要杀手）。
_REDUCED = {2: cv2.IMREAD_REDUCED_COLOR_2,
            4: cv2.IMREAD_REDUCED_COLOR_4,
            8: cv2.IMREAD_REDUCED_COLOR_8}


def _header_dims(data):
    """只读图片头拿 (w, h)，不解像素。失败返回 None。

    为什么需要：如果靠"先解 1/8 看看够不够"来选档位，探测本身就解码了一次，
    目标尺寸一大就会变成解两遍（实测 320 输入耗时从 20ms 涨到 49ms）。
    读头约 0.1ms，代价可以忽略。
    """
    try:
        from io import BytesIO

        from PIL import Image
        with Image.open(BytesIO(data)) as im:
            return im.size
    except Exception:
        return None


def read_image_sized(path, target: int, tol: float = 0.94):
    """按**模型最终输入边长**读取：选好降采样档位后只解码一次。

    ⚠️ 参数语义：target 是模型最终输入尺寸（如 224/320），**不是它的 2 倍**。
    早先 predict.py 传 size*2，导致 1/4 解码结果普遍小于 target，触发全解码
    回退 —— 实测 224 时 12.7% 的图、320 时 **99.7%** 的图被解码两遍，
    这是 320 输入耗时暴涨到 98ms 的真凶，与卷积无关。

    tol 是允许的下采样余量：只有 边长/N >= target*tol 才用这一档，绝不放大。
    （2026-11-16 由 1.0 调到 0.94，见下）

    为什么从 1.0 改成 0.94：本批原图短边多为 2544~3056，1/8 后是 318~382。
    target=320 时 318 < 320，按"绝不放大"会整批退到 1/4 档 → 解出 764px 再缩到
    320，实测解码 **17.6 ms/张**；而 1/8 档只要 **12.7 ms**。差值 4.9 ms 换来的
    只是把 318px 放大 0.6% 到 320，像素与 764→320 的差异在 ImageNet 归一化后
    小于 1e-2，可忽略。target=384/512 时该容差不生效（1/8 仍不够），行为不变。

    实测（本机，原图 2024~3056px）：
        全解码 32.5 ms/张 ｜ REDUCED_4 17.1 ms ｜ REDUCED_8 12.7 ms
    返回 BGR uint8，与原 read_image 一致。
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        need = target * tol
        flag = cv2.IMREAD_COLOR
        dims = _header_dims(data)
        if dims:
            side = min(dims)
            for n in (8, 4, 2):          # 从最省到最贵，第一个够用的即可
                if side / n >= need:
                    flag = _REDUCED[n]
                    break
        img = cv2.imdecode(data, flag)
        if img is None:
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None
