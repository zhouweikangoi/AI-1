#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""判定 best-auc 分支 npz 里的 'V72' 究竟是训练头还是 s2gap 探针。

两条线索互相矛盾：
  - 该分支 pipeline.json 给 V72 配了 readout: model/v72_s2gap.npz（探针）
  - 但 npz 的 V72 取值域是 0.0003~0.9978（概率），且与本机训练头 r=0.99868

本脚本用**他们的权重 + 他们的解码路径**跑训练头，逐位比对 npz：
  若 max|Δp| ~ 1e-3  → 就是训练头（探针假设不成立，+0.0029 另有来源）
  若明显不同        → 是探针输出（则需再查它的拟合集）
同时给出「同权重、不同解码路径」的 AUC，用来分离「权重差异」与「预处理差异」。
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path("E:/python/project/ai_peer_eva/code")))
from peer_models import load_peer, decode_gray, MEAN, STD  # noqa: E402

DATA = Path("E:/python/project/人工智能挑战赛/data/raw/cxr_first")


def ma(y, p):
    return float(np.mean([roc_auc_score(y[:, c], p[:, c]) for c in range(10)
                          if y[:, c].min() != y[:, c].max()]))


def run(ckpt, split="valid", size=320, batch=48):
    model = load_peer(Path(ckpt))
    rows = list(pd.read_csv(DATA / f"{split}.csv", encoding="utf-8-sig").to_dict("records"))

    def dec(r):
        p = DATA / split / r["Subject_id"] / r["Study_id"] / (r["Dicom_id"] + ".jpg")
        g = decode_gray(p, size)
        return cv2.resize(g, (size, size), interpolation=cv2.INTER_LINEAR)

    out = np.zeros((len(rows), 10), np.float32)
    with ThreadPoolExecutor(max_workers=6) as ex, torch.inference_mode():
        for s in range(0, len(rows), batch):
            chunk = rows[s:s + batch]
            b = np.stack(list(ex.map(dec, chunk)))
            x = torch.from_numpy(b).unsqueeze(1).repeat(1, 3, 1, 1).float().div_(255)
            x = x.sub_(MEAN[None]).div_(STD[None]).cuda().half()
            x = x.to(memory_format=torch.channels_last)
            out[s:s + len(chunk)] = model(x).float().sigmoid().cpu().numpy()
    sid = np.array([r["Study_id"] for r in rows])
    y = np.zeros((len(rows), 10), np.float32)
    for i, r in enumerate(rows):
        for c in str(r.get("Predict_class", "")).split(";"):
            if c.strip():
                y[i, int(c) - 1] = 1
    us, inv = np.unique(sid, return_inverse=True)
    P = np.zeros((len(us), 10)); np.add.at(P, inv, out); P /= np.bincount(inv)[:, None]
    Y = np.zeros((len(us), 10), np.float32)
    for i, s in enumerate(inv):
        if not Y[s].any():
            Y[s] = y[i]
    return us, Y, P


def main():
    for ckpt in ["E:/python/project/ai_peer_eva/model/V72_fp16.pt",
                 "runs/v72_cnxT_320_ema_auc_s33/best.pt"]:
        us, Y, P = run(ckpt)
        tag = Path(ckpt).name
        print(f"{tag:<18} 训练头 @320(其解码路径) valid {ma(Y, P):.6f}")
        if "V72_fp16" in tag:
            d = np.load("runs/peer_1109/best_auc_valid.npz", allow_pickle=True)
            idx = [list(us).index(s) for s in d["sid"]]
            V = d["V72"].astype(np.float64)
            print(f"  与其 npz['V72']  max|Δp| = {np.abs(V - P[idx]).max():.3e}  "
                  f"r = {np.corrcoef(V.ravel(), P[idx].ravel())[0, 1]:.5f}")
            np.savez_compressed("runs/.feat/theirV72_headhead_valid.npz",
                                sid=us, y=Y, p=P)


if __name__ == "__main__":
    main()
