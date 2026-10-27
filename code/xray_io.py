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
