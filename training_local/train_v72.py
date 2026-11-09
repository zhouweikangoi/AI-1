"""Transfer the AI-1 V72 recipe to torchvision ConvNeXt Tiny / Small.

Why a separate entry point instead of `train.py`
------------------------------------------------
The V72 weights that currently give the best single backbone were trained with a
recipe that differs from this project's CXRNet on four axes at once:

    head          GAP -> LayerNorm -> Dropout -> Linear   vs  ML-Decoder + meta bias
    normalisation per-channel ImageNet mean/std            vs  grey /0.229 replicated
    loss          BCE with pos_weight capped at 5          vs  Asymmetric Loss
    schedule      lr 2e-4, wd 1e-3, 12 ep, full backbone   vs  progressive 448/512/640

Re-using `train.py` would confound all four, so this file reproduces the V72
protocol (including its preprocessing) and only varies the backbone.

Two deliberate additions, both off by default:
    --aux-stage2 W   adds  W * BCE(stage-2 GAP head, y)  as an auxiliary target
                     (Deeply-Supervised-Nets style).  Stage-2 is features[5] of
                     torchvision ConvNeXt: 384 channels at stride 16, the same
                     tensor the frozen middle-layer readout already uses.
    --fold -1        trains on all of train.csv and monitors the official valid
                     split (final full-train run only; never for model selection
                     during method screening).

Protocol fixed by docs/09:
    per-image BCE, pos_weight_c = min(neg_c/pos_c, 5)
    3-channel ImageNet normalisation, light augmentation (crop / flip / jitter)
    dropout 0.15, AdamW lr 2e-4, wd 1e-3, 1-epoch warmup, cosine, 12 epochs
    EMA 0.999, checkpoint chosen by study-level macro-AUC on EMA weights

Usage
-----
    python src/train_v72.py --arch tiny  --fold 0 --tag t0_tiny320
    python src/train_v72.py --arch small --fold 0 --tag s0_small320
    python src/train_v72.py --arch tiny  --fold 0 --aux-stage2 0.1 --tag t1_tiny320_aux
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import (
    ConvNeXt_Small_Weights, ConvNeXt_Tiny_Weights, convnext_small, convnext_tiny,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import data as D  # noqa: E402
import metrics as M  # noqa: E402

cv2.setNumThreads(1)
torch.backends.cudnn.benchmark = True

MEAN = np.float32([0.485, 0.456, 0.406]).reshape(3, 1, 1)
STD = np.float32([0.229, 0.224, 0.225]).reshape(3, 1, 1)

_ARCH = {
    "tiny": (convnext_tiny, ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
    "small": (convnext_small, ConvNeXt_Small_Weights.IMAGENET1K_V1),
}


# --------------------------------------------------------------------------- data
_MM: dict[str, np.ndarray] = {}


def open_mm(path: Path) -> np.ndarray:
    """Open the cache memmap inside each worker.

    Storing the memmap itself on the Dataset makes every DataLoader worker pickle
    the whole 2.9 GB array (MemoryError on Windows).  Workers inherit the path and
    map the same file, so the OS page cache is still shared.
    """
    key = str(path)
    if key not in _MM:
        _MM[key] = np.load(path, mmap_mode="r")
    return _MM[key]


class Cache320(Dataset):
    """uint8 square cache -> per-channel ImageNet-normalised 3xSxS float."""

    def __init__(self, split: str, size: int, train: bool,
                 indices: np.ndarray | None = None, cache_size: int | None = None,
                 seed: int = 0, aug: str = "light") -> None:
        self.size = size
        self.train = train
        self.aug = aug
        cs = cache_size or size
        self.meta = json.loads((C.cache_dir(split, cs) / "meta.json").read_text(encoding="utf-8"))
        self.mm_path = C.cache_dir(split, cs) / "images.npy"
        self.labels = D.parse_labels(self.meta["labels"])
        self.study_ids = np.array(self.meta["study_ids"])
        self.subject_ids = np.array(self.meta["subject_ids"])
        self.rng = np.random.default_rng(seed + (0 if train else 99991))
        idx = np.arange(self.meta["n"], dtype=np.int64)
        if indices is not None:
            idx = np.intersect1d(idx, np.asarray(indices, dtype=np.int64), assume_unique=False)
        self.idx = idx

    def __len__(self) -> int:
        return len(self.idx)

    def _aug(self, img: np.ndarray) -> np.ndarray:
        if self.aug == "strong":
            return self._aug_strong(img)
        r = self.rng
        s = self.size
        # light random-resized crop: area 0.88-1.0, near-square aspect
        for _ in range(6):
            area = r.uniform(0.88, 1.0) * s * s
            ar = math.exp(r.uniform(math.log(0.95), math.log(1.05)))
            w = int(round(math.sqrt(area * ar)))
            h = int(round(math.sqrt(area / ar)))
            if w <= s and h <= s:
                break
        w, h = min(w, s), min(h, s)
        x0 = int(r.integers(0, s - w + 1))
        y0 = int(r.integers(0, s - h + 1))
        img = img[y0:y0 + h, x0:x0 + w]
        if (h, w) != (s, s):
            img = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR)
        if r.random() < 0.5:
            img = img[:, ::-1]
        if r.random() < 0.7:
            a = 1.0 + r.uniform(-0.12, 0.12)
            b = r.uniform(-0.06, 0.06) * 255.0
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        return img

    def _aug_strong(self, img: np.ndarray) -> np.ndarray:
        """Heavier recipe: rotation + wider crop + colour jitter + cutout.

        One-variable test of augmentation strength.  The light recipe reaches
        train loss 0.21 by epoch 11 while the held-out score peaks at epoch 5,
        i.e. it memorises early; the original V72 run showed a higher train loss
        at the same epoch.
        """
        r = self.rng
        s = self.size
        if r.random() < 0.5:
            ang = r.uniform(-7.0, 7.0)
            M = cv2.getRotationMatrix2D((s / 2, s / 2), ang, 1.0)
            img = cv2.warpAffine(img, M, (s, s), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        for _ in range(10):
            area = r.uniform(0.70, 1.0) * s * s
            ar = math.exp(r.uniform(math.log(0.90), math.log(1.10)))
            w = int(round(math.sqrt(area * ar)))
            h = int(round(math.sqrt(area / ar)))
            if w <= s and h <= s:
                break
        w, h = min(w, s), min(h, s)
        x0 = int(r.integers(0, s - w + 1))
        y0 = int(r.integers(0, s - h + 1))
        img = img[y0:y0 + h, x0:x0 + w]
        if (h, w) != (s, s):
            img = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR)
        if r.random() < 0.5:
            img = img[:, ::-1]
        if r.random() < 0.8:
            a = 1.0 + r.uniform(-0.15, 0.15)
            b = r.uniform(-0.08, 0.08) * 255.0
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        if r.random() < 0.25:
            ch = int(s * r.uniform(0.06, 0.16))
            cw = int(s * r.uniform(0.06, 0.16))
            y0 = int(r.integers(0, s - ch))
            x0 = int(r.integers(0, s - cw))
            img = img.copy()
            img[y0:y0 + ch, x0:x0 + cw] = 0
        return img

    def __getitem__(self, i: int):
        j = int(self.idx[i])
        img = np.asarray(open_mm(self.mm_path)[j])
        if self.train:
            img = self._aug(img)
        elif img.shape[0] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0).repeat(3, 1, 1)
        x = x.float().div_(255.0).sub_(torch.from_numpy(MEAN)).div_(torch.from_numpy(STD))
        return x, torch.from_numpy(self.labels[j]), j


# --------------------------------------------------------------------------- model
class V72Net(nn.Module):
    """torchvision ConvNeXt with the AI-1 classifier, optional stage-2 aux head."""

    def __init__(self, arch: str = "tiny", num_classes: int = 10, drop: float = 0.15,
                 aux_weight: float = 0.0, pretrained: bool = True) -> None:
        super().__init__()
        ctor, w = _ARCH[arch]
        m = ctor(weights=w if pretrained else None)
        self.arch = arch
        self.features = m.features
        self.avgpool = m.avgpool
        self.norm = m.classifier[0]          # LayerNorm2d(dim)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(m.classifier[2].in_features, num_classes)
        self.aux_weight = aux_weight
        if aux_weight > 0:
            self.aux_head = nn.Linear(384, num_classes)   # features[5] channels
        else:
            self.aux_head = None

    def forward(self, x: torch.Tensor, want_s2: bool = False):
        f = x
        s2 = None
        for i, mod in enumerate(self.features):
            f = mod(f)
            if want_s2 and i == 5:
                s2 = f
        z = self.fc(self.drop(self.norm(self.avgpool(f)).flatten(1)))
        if self.aux_head is not None and s2 is not None:
            a = self.aux_head(s2.mean((2, 3)))
            return z, a, s2
        if want_s2:
            return z, s2
        return z


# --------------------------------------------------------------------------- utils
class EMA:
    """Weight averaging.

    `warmup=False` is the fixed-decay form used by the original V72 run
    (`d = 0.999` from the first step).  `warmup=True` keeps this project's older
    schedule `d = min(decay, (1+n)/(10+n))`, which starts much closer to the raw
    weights and is only kept for reproducing earlier runs.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = False) -> None:
        self.decay = decay
        self.warmup = warmup
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items() if v.dtype.is_floating_point}
        self.n = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n)) if self.warmup else self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)

    def apply_to(self, model: nn.Module) -> dict:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        sd = model.state_dict()
        for k in self.shadow:
            sd[k] = self.shadow[k].to(sd[k].dtype)
        model.load_state_dict(sd)
        return backup


def cosine_lr(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def seed_worker(worker_id: int) -> None:
    """Give every DataLoader worker its own augmentation random stream.

    Without this, all workers inherit an identical copy of the Dataset's
    `default_rng`, so augmentation parameters repeat across workers with the same
    sequence.  Seeding from the worker's own torch seed keeps the stream
    independent per worker and per epoch (workers are re-created each epoch).
    """
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "rng"):
        info.dataset.rng = np.random.default_rng(int(info.seed) % (2 ** 32))


def pos_weight_from(labels: np.ndarray, cap: float = 5.0) -> torch.Tensor:
    pos = labels.sum(0).astype(np.float64)
    neg = labels.shape[0] - pos
    w = np.minimum(neg / np.maximum(pos, 1.0), cap)
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict(model: nn.Module, ds: Cache320, bs: int, workers: int, device: str,
            want_s2: bool = False):
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers,
                        pin_memory=True, persistent_workers=False)
    model.eval()
    probs = np.zeros((len(ds), C.NUM_CLASSES), dtype=np.float32)
    idxs = np.zeros(len(ds), dtype=np.int64)
    s2 = np.zeros((len(ds), 384), dtype=np.float32) if want_s2 else None
    p = 0
    for x, _, j in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
            out = model(x, want_s2=want_s2)
        if want_s2:
            out = model(x, want_s2=True)
            # models trained with --aux-stage2 return (logits, aux_logits, s2);
            # the auxiliary head is never used at inference time.
            logits, s2b = (out[0], out[2]) if len(out) == 3 else out
            s2[p:p + x.shape[0]] = s2b.float().mean((2, 3)).cpu().numpy()
        else:
            logits = out[0] if isinstance(out, tuple) else out
        probs[p:p + x.shape[0]] = torch.sigmoid(logits.float()).cpu().numpy()
        idxs[p:p + x.shape[0]] = j.numpy()
        p += x.shape[0]
    return probs, idxs, s2


def study_level(probs: np.ndarray, idxs: np.ndarray, ds: Cache320):
    study_ids = ds.study_ids[idxs]
    y_img = ds.labels[idxs]
    uniq, inv = np.unique(study_ids, return_inverse=True)
    acc = np.zeros((len(uniq), C.NUM_CLASSES), dtype=np.float64)
    cnt = np.zeros(len(uniq), dtype=np.float64)
    y = np.zeros((len(uniq), C.NUM_CLASSES), dtype=np.float32)
    for k in range(len(idxs)):
        acc[inv[k]] += probs[k]
        cnt[inv[k]] += 1.0
        y[inv[k]] = y_img[k]
    return acc / cnt[:, None], y, uniq


def evaluate(model: nn.Module, ds: Cache320, bs: int, workers: int, device: str,
             want_s2: bool = False):
    probs, idxs, s2 = predict(model, ds, bs, workers, device, want_s2=want_s2)
    sp, sy, uniq = study_level(probs, idxs, ds)
    pc = M.per_class_auc(sy, sp)
    macro = float(np.nanmean(pc))
    return {"macro": macro, "per_class": pc, "study_prob": sp, "study_y": sy,
            "studies": uniq, "image_prob": probs, "image_idx": idxs, "s2": s2}


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="tiny", choices=["tiny", "small"])
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--cache-size", type=int, default=0, help="cache dir side (default = --size)")
    ap.add_argument("--fold", type=int, default=0, help="-1 trains on all of train.csv")
    ap.add_argument("--cache-split", default="train",
                    help="cache prefix to train from; use trainval after folding valid in")
    ap.add_argument("--fixed-end", action="store_true",
                    help="save last.pt as the deliverable; no best-epoch selection")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=1.0, help="epochs")
    ap.add_argument("--drop", type=float, default=0.15)
    ap.add_argument("--pos-cap", type=float, default=5.0)
    ap.add_argument("--aux-stage2", type=float, default=0.0,
                    help="weight of the stage-2 auxiliary BCE; 0 disables")
    ap.add_argument("--aug", default="light", choices=["light", "strong"])
    ap.add_argument("--ema-warmup", action="store_true",
                    help="use (1+n)/(10+n) warmup EMA instead of fixed decay")
    ap.add_argument("--no-decay-norm", action="store_true",
                    help="exclude LayerNorm / bias parameters from weight decay")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--clip", type=float, default=5.0, help="0 disables gradient clipping")
    ap.add_argument("--max-iters", type=int, default=0, help="smoke test only")
    ap.add_argument("--limit-eval", type=int, default=0, help="smoke test only")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_size = args.cache_size or args.size
    tag = args.tag or f"v72_{args.arch}_{args.size}_f{args.fold}"

    out_dir = Path(args.out) if args.out else (C.CKPT / tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = C.LOGS / f"{tag}.jsonl"
    if log_path.exists():
        log_path.unlink()

    # ---- data: patient-level folds over train.csv (same split as every other run)
    meta_tr = json.loads((C.cache_dir("train", cache_size) / "meta.json").read_text(encoding="utf-8"))
    folds = D.make_folds(meta_tr["subject_ids"], args.folds, seed=42)
    if args.fold >= 0:
        tr_idx = np.where(folds != args.fold)[0]
        va_idx = np.where(folds == args.fold)[0]
        va_split = "train"
    else:
        tr_idx = None
        va_idx = None
        va_split = "valid"

    tr_ds = Cache320(args.cache_split, args.size, True, indices=tr_idx, cache_size=cache_size,
                     seed=args.seed, aug=args.aug)
    va_ds = Cache320(va_split, args.size, False,
                     indices=va_idx if va_split == "train" else None, cache_size=cache_size)
    if args.limit_eval:
        va_ds.idx = va_ds.idx[:args.limit_eval]

    pw = pos_weight_from(tr_ds.labels[tr_ds.idx]).to(device)
    print(f"[{tag}] arch={args.arch} size={args.size} train={len(tr_ds)} eval={len(va_ds)} "
          f"({va_split}) device={device}")
    print(f"[{tag}] pos_weight " + " ".join(f"{v:.2f}" for v in pw.cpu().tolist()))

    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                           pin_memory=True, drop_last=True, persistent_workers=False,
                           worker_init_fn=seed_worker)

    model = V72Net(args.arch, aux_weight=args.aux_stage2).to(device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{tag}] trainable {n_par/1e6:.2f}M  aux={args.aux_stage2}")

    if args.no_decay_norm:
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if (p.ndim <= 1 or n.endswith(".bias")) else decay).append(p)
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args.wd},
             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
        print(f"[{tag}] wd excluded for {sum(p.numel() for p in no_decay)/1e6:.2f}M "
              f"norm/bias params")
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    ema = EMA(model, args.ema_decay, warmup=args.ema_warmup)

    spe = max(1, len(tr_loader))
    total_steps = spe * args.epochs
    warm_steps = max(1, int(spe * args.warmup))

    best = -1.0
    step = 0
    t_start = time.perf_counter()
    log_f = open(log_path, "a", encoding="utf-8")
    history = []

    for epoch in range(args.epochs):
        model.train()
        run, run_aux, nb = 0.0, 0.0, 0
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for it, (x, y, _) in enumerate(tr_loader):
            if args.max_iters and it >= args.max_iters:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
                if args.aux_stage2 > 0:
                    logits, aux_logits, _ = model(x, want_s2=True)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pw)
                    loss_aux = F.binary_cross_entropy_with_logits(aux_logits.float(), y, pos_weight=pw)
                    loss = loss + args.aux_stage2 * loss_aux
                else:
                    logits = model(x)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pw)
            scaler.scale(loss).backward()
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, total_steps, warm_steps, args.lr)
            scaler.unscale_(opt)
            if args.clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
            step += 1
            run += float(loss.detach())
            nb += 1
            if it % 20 == 0:
                el = time.perf_counter() - t0
                print(f"  e{epoch} it{it}/{spe} loss {run/max(1,nb):.4f} {nb/el:.2f} it/s",
                      end="\r", flush=True)
        tr_time = time.perf_counter() - t0

        backup = ema.apply_to(model)
        res = evaluate(model, va_ds, max(16, args.batch), args.workers, device)
        macro = res["macro"]
        rec = {"tag": tag, "epoch": epoch, "loss": round(run / max(1, nb), 5),
               "macro_auc": macro,
               "per_class": [None if not np.isfinite(a) else round(float(a), 4)
                             for a in res["per_class"]],
               "train_s": round(tr_time, 1),
               "total_s": round(time.perf_counter() - t_start, 1)}
        history.append(rec)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(f"\n[{tag}] e{epoch} loss {run/max(1,nb):.4f} study-macroAUC {macro:.4f} "
              f"({tr_time:.0f}s) " + " ".join(
                  f"{i+1}:{'--' if not np.isfinite(a) else f'{a:.3f}'}"
                  for i, a in enumerate(res["per_class"])))

        if macro > best:
            best = macro
            if not args.fixed_end:
                torch.save({"model": model.state_dict(), "args": vars(args),
                            "epoch": epoch, "macro_auc": macro, "weights": "ema",
                            "arch": args.arch, "norm": "imagenet", "size": args.size},
                           out_dir / "best.pt")
                print(f"  -> saved best ({best:.4f})")
        if epoch == args.epochs - 1:
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "epoch": epoch, "macro_auc": macro, "weights": "ema",
                        "arch": args.arch, "norm": "imagenet", "size": args.size},
                       out_dir / "last.pt")
        model.load_state_dict(backup)

    log_f.close()
    (out_dir / "history.json").write_text(
        json.dumps({"args": vars(args), "history": history, "best": best}, indent=2),
        encoding="utf-8")
    print(f"[{tag}] done, best study-macroAUC {best:.4f} -> {out_dir}")


if __name__ == "__main__":
    main()
