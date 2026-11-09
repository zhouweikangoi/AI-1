"""Dataset / sampling utilities.

Reads the uint8 memmap cache built by prepare_cache.py.  All heavy work happens
on the CPU in workers (cv2 releases the GIL), so the GPU stays fed.

Two details specific to this competition:
  * labels are study-level -- every image of a study carries the same label
    vector (verified: 0 studies with inconsistent labels);
  * view position / patient orientation are available as metadata and are fed
    to the model as embeddings, because AP vs PA systematically changes the
    apparent mediastinal width (the confound behind class 1).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import config as C

# One OpenCV thread per worker: otherwise each of the N workers spawns its own
# 20-thread pool and the machine thrashes (observed as <1 it/s instead of ~3).
cv2.setNumThreads(1)

MEAN = np.float32([0.485, 0.456, 0.406])
STD = np.float32([0.229, 0.224, 0.225])

_MM: dict[str, np.ndarray] = {}


def get_mm(path: Path) -> np.ndarray:
    key = str(path)
    if key not in _MM:
        _MM[key] = np.load(path, mmap_mode="r")
    return _MM[key]


def load_meta(split: str, size: int = C.CACHE_SIZE) -> dict:
    return json.loads((C.cache_dir(split, size) / "meta.json").read_text(encoding="utf-8"))


def parse_labels(strings) -> np.ndarray:
    y = np.zeros((len(strings), C.NUM_CLASSES), dtype=np.float32)
    for i, s in enumerate(strings):
        if not s:
            continue
        for t in s.split(";"):
            t = t.strip()
            if t:
                y[i, int(t) - 1] = 1.0
    return y


def view_index(v: str) -> int:
    v = (v or "").strip()
    return C.VIEW_POSITIONS.index(v) if v in C.VIEW_POSITIONS else C.VIEW_POSITIONS.index("UNKNOWN")


def orient_index(o: str) -> int:
    o = (o or "").strip()
    return C.ORIENTATIONS.index(o) if o in C.ORIENTATIONS else C.ORIENTATIONS.index("UNKNOWN")


def make_folds(subject_ids: list[str], n_folds: int = 3, seed: int = 42) -> np.ndarray:
    """Patient-level fold assignment (GroupKFold by Subject_id)."""
    uniq = sorted(set(subject_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    assign = {s: i % n_folds for i, s in enumerate(uniq)}
    return np.array([assign[s] for s in subject_ids], dtype=np.int64)


def study_groups(study_ids: list[str]) -> tuple[list[str], list[np.ndarray]]:
    d: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(study_ids):
        d[s].append(i)
    keys = list(d.keys())
    return keys, [np.asarray(d[k], dtype=np.int64) for k in keys]


class CXRDataset(Dataset):
    """Image-level dataset over the cache.

    Returns (x, y, view, orient, index) where x is 3xSxS float32.
    """

    def __init__(
        self,
        split: str,
        size: int = 512,
        train: bool = False,
        folds: np.ndarray | None = None,
        fold: int | None = None,
        indices: np.ndarray | None = None,
        cache_size: int = C.CACHE_SIZE,
        seed: int = 0,
    ) -> None:
        self.split = split
        self.size = size
        self.train = train
        self.cache_size = cache_size
        self.meta = load_meta(split, cache_size)
        self.mm_path = C.cache_dir(split, cache_size) / "images.npy"
        self.labels = parse_labels(self.meta["labels"])
        self.view = np.array([view_index(v) for v in self.meta["view_positions"]], dtype=np.int64)
        self.orient = np.array([orient_index(o) for o in self.meta["orientations"]], dtype=np.int64)
        self.rng = np.random.default_rng(seed + (0 if train else 99991))

        idx = np.arange(self.meta["n"], dtype=np.int64)
        if folds is not None and fold is not None:
            idx = idx[folds == fold]
        if indices is not None:
            idx = np.intersect1d(idx, np.asarray(indices, dtype=np.int64), assume_unique=False)
        self.idx = idx

    def __len__(self) -> int:
        return len(self.idx)

    # -------------------------------------------------- augmentation
    def _geom(self, img: np.ndarray) -> np.ndarray:
        r = self.rng
        h, w = img.shape
        scale = 1.0 + r.uniform(-0.06, 0.06)
        ang = r.uniform(-7.0, 7.0)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, scale)
        M[0, 2] += r.uniform(-0.03, 0.03) * w
        M[1, 2] += r.uniform(-0.03, 0.03) * h
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        if r.random() < 0.5:
            img = img[:, ::-1]
        if r.random() < 0.7:
            alpha = 1.0 + r.uniform(-0.15, 0.15)
            beta = r.uniform(-0.08, 0.08) * 255.0
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        if r.random() < 0.25:  # cutout
            ch = int(self.size * r.uniform(0.06, 0.16))
            cw = int(self.size * r.uniform(0.06, 0.16))
            y0 = r.integers(0, self.size - ch)
            x0 = r.integers(0, self.size - cw)
            img = img.copy()
            img[y0:y0 + ch, x0:x0 + cw] = 0
        return img

    def _plain(self, img: np.ndarray) -> np.ndarray:
        if img.shape[0] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return img

    def __getitem__(self, i: int):
        j = int(self.idx[i])
        img = np.asarray(get_mm(self.mm_path)[j])
        img = self._geom(img) if self.train else self._plain(img)
        x = img.astype(np.float32) / 255.0
        x = (x - MEAN[0]) / STD[0]
        x = np.repeat(x[None, :, :], 3, axis=0)
        return (
            torch.from_numpy(x),
            torch.from_numpy(self.labels[j]),
            int(self.view[j]),
            int(self.orient[j]),
            j,
        )


def make_balanced_sampler(labels: np.ndarray, strength: float = 1.0, seed: int = 0) -> torch.utils.data.WeightedRandomSampler:
    """Up-weight images of studies carrying rare findings.

    Weight per image = (1/freq of the rarest label it has) ** strength, then
    normalised.  strength=0 is plain uniform sampling.
    """
    freq = labels.mean(axis=0)
    freq = np.clip(freq, 1e-4, None)
    inv = 1.0 / freq
    w = np.zeros(len(labels), dtype=np.float64)
    for c in range(labels.shape[1]):
        m = labels[:, c] > 0.5
        if m.any():
            w[m] = np.maximum(w[m], inv[c])
    w = np.power(w, strength)
    w = w / w.sum() * len(w)
    return torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(w, dtype=torch.double), num_samples=len(w), replacement=True
    )
