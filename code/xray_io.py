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


def read_image_sized(path, target: int):
    """按目标边长读取：解码时就降采样，只在必要时回退全解码。

    实测（本机，2000-3000px 原图）：
        全解码 32.5 ms/张 ｜ REDUCED_4 19.9 ms ｜ REDUCED_8 14.1 ms
    先用 REDUCED_4；若结果仍比 target 小（说明原图本身很小），才全解码一次。
    返回 BGR uint8，与原 read_image 一致。
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, _REDUCED[4])
        if img is None:
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            return img
        if min(img.shape[:2]) < target:
            full = cv2.imdecode(data, cv2.IMREAD_COLOR)
            return full if full is not None else img
        return img
    except Exception:
        return None
