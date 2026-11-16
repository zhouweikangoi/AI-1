# -*- coding: utf-8 -*-
"""端到端耗时拆解：解码 / 预处理 / 各模型前向 / 后处理，定位 100ms 红线里的真实成本。

用法：
    python perf_breakdown.py --pkg 打包/周伟康_最终提交材料 --n 30 --sizes 320,320,512
"""
import argparse
import statistics as st
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--pkg", default="打包/周伟康_最终提交材料")
ap.add_argument("--imgs", default="data/cost_samples/pictures_100")
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--sizes", default="320,320,512")
ap.add_argument("--models", default="", help="逗号分隔的模型目录名，空=全部（按字母序）")
ap.add_argument("--rounds", type=int, default=3)
args = ap.parse_args()

pkg = Path(args.pkg).resolve()
sys.path.insert(0, str(pkg / "code"))

from predict import load_models, get_val_fast          # noqa: E402
from xray_io import read_image_sized                    # noqa: E402

sizes = [int(x) for x in args.sizes.replace(",", " ").split()]
device = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(), "| torch", torch.__version__)
print("cudnn.benchmark =", torch.backends.cudnn.benchmark)

models, msizes, metas, device = load_models(str(pkg / "model"), device, amp=True)
if len(sizes) == 1:
    sizes = sizes * len(models)
assert len(sizes) == len(models), (sizes, len(models))
print("模型:", [c.parent.name for c in sorted((pkg / "model").glob("*/best.pt"))], "尺寸", sizes)

imgs = sorted(p for p in Path(args.imgs).rglob("*")
              if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[: args.n]
print("样本", len(imgs), "张")

smax = max(sizes)
torch.set_grad_enabled(False)
# ---- 预热 ----
for p in imgs[:5]:
    img = read_image_sized(p, target=smax)
    for m, s in zip(models, sizes):
        x = get_val_fast(s)(img).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", enabled=True):
            p2 = torch.sigmoid(m(x).float())
        _ = p2.cpu().numpy()
torch.cuda.synchronize()

rows = []
for r in range(args.rounds):
    for p in imgs:
        t0 = time.perf_counter()
        img = read_image_sized(p, target=smax)
        t1 = time.perf_counter()
        xs = []
        for m, s in zip(models, sizes):
            im2 = img if s == smax else cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
            xs.append(get_val_fast(s)(im2).unsqueeze(0).to(device, non_blocking=True))
        t2 = time.perf_counter()
        fw = []
        for m, x in zip(models, xs):
            torch.cuda.synchronize()
            a = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=True):
                p2 = torch.sigmoid(m(x).float())
            torch.cuda.synchronize()
            fw.append((time.perf_counter() - a) * 1000)
        t3 = time.perf_counter()
        rows.append(dict(dec=(t1 - t0) * 1000, pre=(t2 - t1) * 1000,
                         fw=fw, post=(t3 - t2) * 1000, tot=(t3 - t0) * 1000))

def s(k):
    v = [x[k] for x in rows]
    return f"{st.mean(v):6.2f} (p95 {np.percentile(v,95):6.2f})"

print("\n=== 单图端到端拆解（均值 ms，p95）===")
print("解码 read_image_sized :", s("dec"))
print("预处理+上传 tensor    :", s("pre"))
for i, sz in enumerate(sizes):
    v = [x["fw"][i] for x in rows]
    print(f"前向 model{i} @{sz:<4}  : {st.mean(v):6.2f} (p95 {np.percentile(v,95):6.2f})")
print("后处理/取回           :", s("post"))
print("合计                  :", s("tot"))
print("\n前向占比: %.1f%%  解码占比: %.1f%%" % (
    100 * st.mean([sum(x["fw"]) for x in rows]) / st.mean([x["tot"] for x in rows]),
    100 * st.mean([x["dec"] for x in rows]) / st.mean([x["tot"] for x in rows])))

# 原图尺寸分布
sizes_src = []
for p in imgs[:30]:
    im = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if im is not None:
        sizes_src.append(max(im.shape) * 8)
print("\n原图长边（约）: 中位 %d, 范围 %d~%d" % (st.median(sizes_src), min(sizes_src), max(sizes_src)))
