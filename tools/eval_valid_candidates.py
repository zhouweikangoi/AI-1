# -*- coding: utf-8 -*-
"""在 valid 上按**部署通路**（read_image_sized + predict_file_ens）算各候选成员/组合的 macro-AUC。

输出：单模 + 所有两两组合 + 三模，用于在"降耗时"与"掉分"之间做定量取舍。
"""
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

pkg = Path("打包/周伟康_最终提交材料").resolve()
sys.path.insert(0, str(pkg / "code"))
from data import XrayDataset                      # noqa: E402
from metrics import macro_auc                     # noqa: E402
from predict import load_models, predict_file_ens  # noqa: E402

SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 320
dev = torch.device("cuda")
models, sizes, metas, dev = load_models(str(pkg / "model"), dev, amp=True)
names = ["v31_auc_512", "v72_cnxT_320_ema_auc_s33", "v7_320"]   # 字母序，与 load_models 一致
print("尺寸统一到", SIZE, "| 模型", names)

ds = XrayDataset("data/raw/cxr_first", split="valid", size=SIZE, train=False)
rows = ds.rows
print("valid 图", len(rows), "| Study", len({r[1] for r in rows}))

per_model = [defaultdict(lambda: np.zeros(10, np.float32)) for _ in models]
cnt = defaultdict(int)
y = {}
for i, (rel, sid, label) in enumerate(rows):
    p = ds.img_root / rel
    for k in range(len(models)):
        pr = predict_file_ens([models[k]], dev, p, SIZE, amp=True)
        per_model[k][sid] += pr
    cnt[sid] += 1
    y[sid] = label
    if (i + 1) % 300 == 0:
        print("  ...", i + 1, flush=True)

sids = sorted(y)
Y = np.stack([y[s] for s in sids])
P = [np.stack([m[s] / cnt[s] for s in sids]) for m in per_model]
np.savez("runs/_valid_cand_probs.npz", sids=np.array(sids), Y=Y,
         **{f"p{i}": P[i] for i in range(3)})
print("已存 runs/_valid_cand_probs.npz")
print("\n=== 单模 ===")
for k, n in enumerate(names):
    print(f"  {n:28s} {macro_auc(Y, P[k])[0]:.6f}")

print("=== 两两 ===")
best = None
for a, b in itertools.combinations(range(3), 2):
    p = (P[a] + P[b]) / 2
    sc = macro_auc(Y, p)[0]
    print(f"  {names[a][:12]:12s} + {names[b][:12]:12s} {sc:.6f}")
    if best is None or sc > best[0]:
        best = (sc, (a, b))
print("=== 三模 ===")
print(f"  all                          {macro_auc(Y, sum(P) / 3)[0]:.6f}")
print("\n最佳两两:", best)
np.savez("runs/_valid_cand_probs.npz", sids=np.array(sids),
         Y=Y, **{f"p{i}": P[i] for i in range(3)})
print("已存 runs/_valid_cand_probs.npz")
