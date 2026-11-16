# -*- coding: utf-8 -*-
"""在 torch 2.10.0 + torchvision 0.25.0 环境下验证包内权重可加载、数值一致。"""
import sys
from pathlib import Path

PKG = Path(r"E:/python/project/人工智能挑战赛/打包/周伟康_最终提交材料")
sys.path.insert(0, str(PKG / "code"))

import numpy as np
import pandas as pd
import torch
import torchvision
from predict import load_models, predict_file_ens

print("[ENV] torch %s | torchvision %s | cuda %s"
      % (torch.__version__, torchvision.__version__, torch.cuda.is_available()))

device = torch.device("cpu")
models, sizes, metas, dev = load_models(str(PKG / "model"), device, amp=False)
print("[LOAD] %d models, sizes %s -- weights loaded OK" % (len(models), sizes))

sub = pd.read_csv(PKG / "submission.csv")
base = Path(r"E:/python/project/人工智能挑战赛/data/cost_samples/pictures_100")
studies = sorted(base.glob("subject_*/study_*"))[:8]

worst = 0.0
for sp in studies:
    sid = sp.name
    ref = sub[sub.Study_id == sid].sort_values("Predict_class")["Probability"].values
    if len(ref) != 10:
        print("  study %s skipped (%d rows)" % (sid, len(ref)))
        continue
    pics = sorted(sp.glob("*.jpg"))
    probs = []
    for pic in pics:
        out = predict_file_ens(models, device, str(pic), sizes[0], amp=False)
        out = out.detach().cpu().numpy() if isinstance(out, torch.Tensor) else np.asarray(out)
        probs.append(np.reshape(out, -1)[:10])
    v = np.mean(probs, axis=0)
    d = float(np.abs(v - ref).max())
    worst = max(worst, d)
    print("  study %s pics=%d max|dp|=%.3e %s" % (sid, len(pics), d, "OK" if d < 1e-4 else "OVER"))

print("\n[RESULT] worst %.3e (thr 1e-4) -> %s" % (
    worst, "torch 2.10 / tv 0.25 CAN load and reproduce" if worst < 1e-4 else "INCOMPATIBLE"))
