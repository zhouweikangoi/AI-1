# -*- coding: utf-8 -*-
"""前向微基准：cudnn.benchmark / channels_last / fp16 对单模型延迟的影响。"""
import statistics as st
import sys
import time
from pathlib import Path

import torch

pkg = Path("打包/周伟康_最终提交材料").resolve()
sys.path.insert(0, str(pkg / "code"))
from predict import load_model  # noqa: E402

dev = torch.device("cuda")
ck = pkg / "model/v72_cnxT_320_ema_auc_s33/best.pt"

def bench(m, x, n=50):
    with torch.amp.autocast("cuda", enabled=True):
        for _ in range(10):
            m(x)
    torch.cuda.synchronize()
    ts = []
    with torch.amp.autocast("cuda", enabled=True):
        for _ in range(n):
            torch.cuda.synchronize()
            a = time.perf_counter()
            m(x)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - a) * 1000)
    return st.mean(ts), ts[int(n * 0.95)]

x = torch.randn(1, 3, 320, 320, device=dev)
xc = x.to(memory_format=torch.channels_last)

print("=== 基准（benchmark=False, NCHW）===")

torch.backends.cudnn.benchmark = False
m, _, _, _ = load_model(ck, dev, amp=True)
mu, p95 = bench(m, x)
print(f"  NCHW           {mu:5.2f} ms (p95 {p95:5.2f})")

print("=== benchmark=True ===")
torch.backends.cudnn.benchmark = True
m, _, _, _ = load_model(ck, dev, amp=True)
mu, p95 = bench(m, x)
print(f"  NCHW           {mu:5.2f} ms (p95 {p95:5.2f})")

print("=== channels_last ===")
m, _, _, _ = load_model(ck, dev, amp=True)
m = m.to(memory_format=torch.channels_last)
mu, p95 = bench(m, xc)
print(f"  channels_last  {mu:5.2f} ms (p95 {p95:5.2f})")

print("=== 纯 fp16 权重（half + channels_last）===")
m16 = m.half()
mu, p95 = bench(m16, xc.half())
print(f"  half+CL        {mu:5.2f} ms (p95 {p95:5.2f})")
