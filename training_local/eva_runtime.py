"""Single inference implementation for the EVA-02 branch.

The point of this module is that training-time evaluation, the off-line valid
reproduction and the shipped package all call *these* functions, so a reported
score and a submission can never disagree because one path resized with a
different filter or normalised with a different mean.

Contracts:
    decode_eva(path, 336)   adaptive reduced-scale decode + bicubic resize
                            (same reduction rule as prepare_cache.py)
    to_input_eva(gray)      3x336x336 float32, CLIP mean/std
    load_eva(ckpt, fp16)    timm EVA-02 Small, no pretrained download
    infer_one_eva(...)      one image -> (10,) float32

Everything is deterministic; no test-time augmentation is used anywhere.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from predict import pick_flag  # noqa: E402  (one reduction rule for both branches)

cv2.setNumThreads(1)

NAME = "eva02_small_patch14_336.mim_in22k_ft_in1k"
SIZE = 336
MEAN = np.float32([0.48145466, 0.4578275, 0.40821073]).reshape(3, 1, 1)
STD = np.float32([0.26862954, 0.26130258, 0.27577711]).reshape(3, 1, 1)


def decode_eva(path: str | Path, size: int = SIZE) -> np.ndarray:
    """Reduced-scale decode, then bicubic to `size`.

    Bicubic matches the 336 training cache; `predict.decode` uses INTER_AREA for
    the ConvNeXt branch, and mixing the two silently shifts the input spectrum.
    """
    a = cv2.imread(str(path), pick_flag(path, size))
    if a is None:
        raise RuntimeError(f"decode failed: {path}")
    if a.shape[0] != size or a.shape[1] != size:
        a = cv2.resize(a, (size, size), interpolation=cv2.INTER_CUBIC)
    return a


def to_input_eva(gray: np.ndarray, device: str = "cuda") -> torch.Tensor:
    x = gray.astype(np.float32) / 255.0
    x = np.ascontiguousarray(np.repeat(x[None], 3, axis=0))
    x = (x - MEAN) / STD
    return torch.from_numpy(x)[None].to(device, non_blocking=False)


def load_eva(ckpt: str | Path, device: str = "cuda", fp16: bool = False,
             nhwc: bool = False):
    ck = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    arch = ck.get("arch", "")
    if not str(arch).startswith("eva"):
        raise ValueError(f"{ckpt} is not an EVA checkpoint (arch={arch})")
    model = timm.create_model(NAME, pretrained=False, num_classes=C.NUM_CLASSES,
                              drop_rate=0.1, drop_path_rate=0.0)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    if nhwc:
        model = model.to(memory_format=torch.channels_last)
    if fp16:
        model = model.half()
    return model, ck


@torch.inference_mode()
def infer_one_eva(model, path: str | Path, device: str = "cuda",
                  size: int = SIZE) -> np.ndarray:
    x = to_input_eva(decode_eva(path, size), device)
    dtype = next(model.parameters()).dtype
    if dtype == torch.float16:
        x = x.half()
    if next(model.parameters()).is_contiguous(memory_format=torch.channels_last):
        x = x.to(memory_format=torch.channels_last)
    if dtype == torch.float16:
        logits = model(x)
    else:
        with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.bfloat16):
            logits = model(x)
    return torch.sigmoid(logits.float()).cpu().numpy()[0]


def predict_split_eva(split: str, ckpt: str | Path, out_npz: str | Path,
                      device: str = "cuda", fp16: bool = False,
                      nhwc: bool = False, size: int = SIZE,
                      limit: int | None = None) -> dict:
    """Per-image, batch=1, original-JPEG inference over one split.

    Writes per-image probabilities plus the study mapping, so a later blend can
    re-aggregate without a second forward pass.
    """
    import csv

    model, ck = load_eva(ckpt, device, fp16=fp16, nhwc=nhwc)
    rows = list(csv.DictReader(open(C.csv_path(split), newline="", encoding="utf-8")))
    if limit:
        rows = rows[:limit]
    probs = np.zeros((len(rows), C.NUM_CLASSES), dtype=np.float32)
    for i, r in enumerate(rows):
        p = C.image_path(split, r["Subject_id"], r["Study_id"], r["Dicom_id"])
        probs[i] = infer_one_eva(model, p, device, size)
        if (i + 1) % 200 == 0:
            print(f"  {split} {i+1}/{len(rows)}", flush=True)

    studies = [r["Study_id"] for r in rows]
    views = [r.get("ViewPosition", "") for r in rows]
    subjects = [r["Subject_id"] for r in rows]
    labels = [r.get("Predict_class", "") for r in rows]
    out = Path(out_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, prob=probs, studies=np.asarray(studies, dtype=str),
                        views=np.asarray(views, dtype=str),
                        subjects=np.asarray(subjects, dtype=str),
                        labels=np.asarray(labels, dtype=str),
                        ckpt=str(ckpt), weights=str(ck.get("weights")),
                        epoch=int(ck.get("epoch", -1)),
                        macro_auc=float(ck.get("macro_auc", float("nan"))))
    return {"n": len(rows), "out": str(out)}
