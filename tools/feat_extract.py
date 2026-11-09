#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""冻结骨干特征提取 —— 为「读出重拟合」准备可复用特征。

起因（2026-11-10）：
    队友 A 的 best-auc 包里，V72 的成绩来自 **s2gap 读出**：不用训练出来的分类头，
    而是取 convnext 的 stage-3 输出做 GAP → Study 均值池化 → 标准化 →
    每类一个 balanced LogisticRegression(C=0.01)。单模 0.8075 → 0.8105（+0.0029），
    是本项目至今唯一一个**非选择偏差**的正增益。

为什么值得移植：
    我们的分类头是 BCE + pos_weight 训出来的 768 维池化特征 + Linear，
    在 18513 Study 上已经拟合较满；而 stage-3 只有 384 维、位置更靠中间，
    配强正则线性探针往往在 AUC 上泛化更好。这是**换读出**，不是换训练，
    与「训练侧所有轴已判负」不冲突。

本文件只做一件事：把一个 ckpt 的冻结特征抽出来存成 npz。
    为什么单独抽：一张图的前向只跑一次，之后调 C、换 tap、换池化、换校准，
    全在这份特征上迭代（每个 ckpt 约 130MB），不用反复跑 GPU。

tap 定义（torchvision convnext 的 features 是 Sequential）：
    idx2 → 192ch（stage-2 输出）
    idx5 → 384ch（stage-3 输出）★ 队友用的就是这个
    idx7 → 768ch（stage-4 输出）
    glob → 768ch（avgpool 之后，即训练头吃的那个表示）

用法：
    python tools/feat_extract.py --ckpt runs/v72_cnxT_320_ema_auc_s33/best.pt \
        --tag v72 --size 320 --splits train valid --out-dir runs/.feat
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

TAPS = {2: "s2", 5: "s3", 7: "s4"}


def load_pack(pack: Path, split: str, size: int):
    """memmap 读打包好的 uint8 [N,S,S,3]。size 不符时返回 None 由调用方回退。"""
    npy, idx = pack / f"{split}.npy", pack / f"{split}_index.csv"
    if not npy.exists():
        return None, None
    arr = np.load(npy, mmap_mode="r")
    if arr.shape[1] != size or arr.shape[2] != size:
        return None, None
    return arr, pd.read_csv(idx, dtype={"Subject_id": str, "Study_id": str})


class RawSplit:
    """没有对应分辨率的 pack 时，直接从原图解码（512 等尺寸走这条路）。

    解码方式与队友 decode_gray 一致：按短边/缩减因子选 IMREAD_REDUCED_*，
    再 INTER_LINEAR 拉到目标尺寸，灰度复制成 3 通道（本项目全是灰度胸片）。
    为什么不在 320 也用它：pack320 是训练时的真实数据源（INTER_AREA），
    用 pack 才能保证特征分布与训练一致。
    """

    def __init__(self, root: Path, split: str, size: int, workers: int = 6):
        self.size = size
        self.rows = pd.read_csv(root / f"{split}.csv", encoding="utf-8-sig",
                                dtype={"Dicom_id": str, "Subject_id": str,
                                       "Study_id": str}).to_dict("records")
        self.root, self.split = root, split
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def __len__(self):
        return len(self.rows)

    def _one(self, r):
        p = self.root / self.split / r["Subject_id"] / r["Study_id"] / (r["Dicom_id"] + ".jpg")
        from PIL import Image
        with Image.open(p) as im:
            side = min(im.size)
        flag = cv2.IMREAD_GRAYSCALE
        for factor, cand in ((8, cv2.IMREAD_REDUCED_GRAYSCALE_8),
                             (4, cv2.IMREAD_REDUCED_GRAYSCALE_4),
                             (2, cv2.IMREAD_REDUCED_GRAYSCALE_2)):
            if side / factor >= self.size:
                flag = cand
                break
        a = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), flag)
        if a is None:
            raise RuntimeError(f"无法解码 {p}")
        a = cv2.resize(a, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        return np.repeat(a[:, :, None], 3, axis=2)

    def batch(self, s, n):
        return np.stack(list(self.pool.map(self._one, self.rows[s:s + n])))

    def close(self):
        self.pool.shutdown()

    def index(self):
        cols = [c for c in ("Subject_id", "Study_id", "Predict_class")
                if c in self.rows[0]]
        return pd.DataFrame(self.rows)[cols]



def decode_labels(cell) -> np.ndarray:
    """Predict_class 可能是 "1;5;10" 这种多标签串。"""
    v = np.zeros(10, np.float32)
    if isinstance(cell, str) and cell.strip():
        for c in cell.split(";"):
            c = c.strip()
            if c:
                v[int(c) - 1] = 1.0
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--splits", nargs="+", default=["train", "valid"])
    ap.add_argument("--pack", default="data/pack320")
    ap.add_argument("--out-dir", default="runs/.feat")
    ap.add_argument("--batch", type=int, default=48)
    a = ap.parse_args()

    sys.path.insert(0, str(Path("code").resolve()))
    from predict import load_model

    model, device, ma, meta = load_model(Path(a.ckpt))
    model = model.half().to(memory_format=torch.channels_last)
    feats = model.features
    # 记录 tap 的通道数，供拟合侧校验
    tap_idx = sorted(TAPS)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pack = Path(a.pack)

    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1).cuda().half()
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1).cuda().half()

    for split in a.splits:
        arr, idx = load_pack(pack, split, a.size)
        raw = None
        if arr is None:
            raw = RawSplit(Path("data/raw/cxr_first"), split, a.size)
            idx = raw.index()
            n = len(raw)
            getter = raw.batch
            print(f"[来源] {split}: 原图解码 @{a.size}（非 pack）")
        else:
            n = arr.shape[0]
            getter = lambda s, k: arr[s:s + k]  # noqa: E731
            print(f"[来源] {split}: pack {pack.name}")
        buffers = {TAPS[i]: np.zeros((n, 0), np.float16) for i in tap_idx}
        glob_buf = None
        tap_out = {}
        handles = [feats[i].register_forward_hook(
            (lambda name: lambda _m, _i, o: tap_out.__setitem__(name, o))(TAPS[i]))
            for i in tap_idx]
        per = {TAPS[i]: [] for i in tap_idx}
        glob_list = []
        head_list = []
        t0 = time.time()
        try:
            with torch.inference_mode():
                for s in range(0, n, a.batch):
                    x = torch.from_numpy(np.ascontiguousarray(getter(s, a.batch)))
                    x = x.permute(0, 3, 1, 2).cuda().half().div_(255.0)
                    x = ((x - mean) / std).to(memory_format=torch.channels_last)
                    tap_out.clear()
                    h = feats(x)
                    for i in tap_idx:
                        t = tap_out[TAPS[i]]
                        per[TAPS[i]].append(t.float().mean((2, 3)).half().cpu().numpy())
                    pooled = model.avgpool(h)          # (B, C, 1, 1)
                    glob_list.append(pooled.flatten(1).float().half().cpu().numpy())
                    # 训练头概率：与 predict.py 完全同一路径（avgpool → classifier），
                    # 同一次前向取出来，避免另跑一遍时分辨率/预处理口径漂移。
                    head_list.append(
                        model.classifier(pooled).float().sigmoid().cpu().numpy().astype(np.float16))
                    if s % (a.batch * 40) == 0:
                        el = time.time() - t0
                        print(f"  {split} {s + len(x)}/{n}  {el:.0f}s "
                              f"({(s + len(x)) / max(el, 1e-9):.0f} 图/s)", flush=True)
        finally:
            for hd in handles:
                hd.remove()
            if raw is not None:
                raw.close()

        for i in tap_idx:
            buffers[TAPS[i]] = np.concatenate(per[TAPS[i]], 0)
        glob_buf = np.concatenate(glob_list, 0)
        sid = idx["Study_id"].values.astype(str)
        y = np.stack([decode_labels(c) for c in idx["Predict_class"]]) \
            if "Predict_class" in idx.columns else np.zeros((n, 10), np.float32)

        out = out_dir / f"{a.tag}_{split}@feat.npz"
        np.savez_compressed(out, sid=sid, y=y.astype(np.float16), glob=glob_buf,
                            head=np.concatenate(head_list, 0).astype(np.float16),
                            **{k: v for k, v in buffers.items()},
                            size=np.int32(a.size), model=ma["model"])
        print(f"[{split}] {n} 图 → {out}  等待 {time.time() - t0:.0f}s "
              f"| taps " + " ".join(f"{k}:{buffers[k].shape[1]}" for k in buffers)
              + f" glob:{glob_buf.shape[1]}")

    # 记录 ckpt 的 meta 关键项，便于回溯
    (out_dir / f"{a.tag}_meta.json").write_text(json.dumps(
        {"ckpt": str(a.ckpt), "size": a.size,
         "model": ma["model"], "tag": meta.get("tag", "")}, ensure_ascii=False, indent=2),
        "utf-8")


if __name__ == "__main__":
    main()
