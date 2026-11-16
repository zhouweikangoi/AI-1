# -*- coding: utf-8 -*-
"""解码路径对比：现有 read_image_sized vs PIL draft vs cv2 各档位。"""
import statistics as st
import sys
import time
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

pkg = Path("打包/周伟康_最终提交材料").resolve()
sys.path.insert(0, str(pkg / "code"))
from xray_io import read_image_sized  # noqa: E402

imgs = sorted(p for p in Path("data/cost_samples/pictures_100").rglob("*")
              if p.suffix.lower() in {".jpg", ".jpeg"})[:30]
print("样本", len(imgs))

def timeit(fn, n=3):
    ts = []
    for _ in range(n):
        for p in imgs:
            a = time.perf_counter(); fn(p); ts.append((time.perf_counter() - a) * 1000)
    return st.mean(ts), np.percentile(ts, 95)

def f_fromfile(p):
    return np.fromfile(str(p), dtype=np.uint8)

def f_hdr(p):
    d = np.fromfile(str(p), dtype=np.uint8)
    with Image.open(BytesIO(d)) as im:
        return im.size

def f_cv8(p):
    d = np.fromfile(str(p), dtype=np.uint8)
    return cv2.imdecode(d, cv2.IMREAD_REDUCED_COLOR_8)

def f_cv4(p):
    d = np.fromfile(str(p), dtype=np.uint8)
    return cv2.imdecode(d, cv2.IMREAD_REDUCED_COLOR_4)

def f_pil(p):
    d = np.fromfile(str(p), dtype=np.uint8)
    im = Image.open(BytesIO(d)); im.draft("RGB", (320, 320))
    im = im.resize((320, 320), Image.BILINEAR)
    return np.asarray(im)

def f_pil_noresize(p):
    d = np.fromfile(str(p), dtype=np.uint8)
    im = Image.open(BytesIO(d)); im.draft("RGB", (320, 320))
    return np.asarray(im)

def f_hdr_cv8(p):
    # 现有实现的关键路径
    d = np.fromfile(str(p), dtype=np.uint8)
    with Image.open(BytesIO(d)) as im:
        side = min(im.size)
    n = 8 if side / 8 >= 320 else (4 if side / 4 >= 320 else 2)
    return cv2.imdecode(d, {8: cv2.IMREAD_REDUCED_COLOR_8, 4: cv2.IMREAD_REDUCED_COLOR_4,
                            2: cv2.IMREAD_REDUCED_COLOR_2}[n])

for name, fn in [("fromfile only", f_fromfile), ("fromfile+header", f_hdr),
                 ("cv2 REDUCED_8", f_cv8), ("cv2 REDUCED_4", f_cv4),
                 ("PIL draft(no resize)", f_pil_noresize), ("PIL draft+resize320", f_pil),
                 ("header+cv8 (现实现核心)", f_hdr_cv8)]:
    mu, p95 = timeit(fn)
    print(f"{name:26s} {mu:6.2f} ms (p95 {p95:6.2f})")

mu, p95 = timeit(lambda p: read_image_sized(p, target=320))
print(f"{'read_image_sized(320)':26s} {mu:6.2f} ms (p95 {p95:6.2f})")
mu, p95 = timeit(lambda p: read_image_sized(p, target=384))
print(f"{'read_image_sized(384)':26s} {mu:6.2f} ms (p95 {p95:6.2f})")

# 输出形状与像素差异（判断能否替换）
p0 = imgs[0]
a = read_image_sized(p0, target=320)
b = f_cv8(p0)
print("\n现实现 shape", a.shape, "| cv8 shape", b.shape)
if a.shape == b.shape:
    print("两者逐像素最大差:", int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max()))
