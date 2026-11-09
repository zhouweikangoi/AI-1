"""EVA-02 Small task adaptation with LP-FT on the official train split.

Why this model: it is a ViT with masked-image-modelling pretraining (EVA-CLIP
teacher), so both the architecture family and the pretraining objective differ
from the ConvNeXt-Tiny path that currently leads the ensemble.  ImageNet accuracy
is not evidence for this task; it is only a reason to test a genuinely different
representation.

Protocol (docs/11 §2):
    stage 1  freeze the backbone, fit a linear head on training-fold patients only
    stage 2  8 epochs, backbone lr 1e-5 / head lr 1e-4, 1-epoch warmup, cosine
             standard fixed-decay EMA 0.999, per-image BCE with pos_weight <= 5

Preprocessing is taken from the model's own `pretrained_cfg`, not from the
ConvNeXt path: 336x336 bicubic, CLIP mean/std.  The 320 cache is never upscaled.

Usage:
    python src/train_eva.py --fold 0 --epochs 8 --tag eva02s_336_f0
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
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from research_v72_readout import fit_readout  # noqa: E402
from train_v72 import EMA, seed_worker, pos_weight_from, open_mm  # noqa: E402

cv2.setNumThreads(1)
torch.backends.cudnn.benchmark = True

NAME = "eva02_small_patch14_336.mim_in22k_ft_in1k"
SIZE = 336
MEAN = np.float32([0.48145466, 0.4578275, 0.40821073]).reshape(3, 1, 1)
STD = np.float32([0.26862954, 0.26130258, 0.27577711]).reshape(3, 1, 1)


class CacheEVA(Dataset):
    def __init__(self, split: str, train: bool, indices: np.ndarray | None = None,
                 size: int = SIZE, seed: int = 0) -> None:
        self.size = size
        self.train = train
        self.meta = json.loads((C.cache_dir(split, size) / "meta.json").read_text(encoding="utf-8"))
        self.mm_path = C.cache_dir(split, size) / "images.npy"
        self.labels = D.parse_labels(self.meta["labels"])
        self.study_ids = np.array(self.meta["study_ids"])
        self.subject_ids = np.array(self.meta["subject_ids"])
        self.rng = np.random.default_rng(seed + (0 if train else 99991))
        idx = np.arange(self.meta["n"], dtype=np.int64)
        if indices is not None:
            idx = np.intersect1d(idx, np.asarray(indices, dtype=np.int64))
        self.idx = idx

    def __len__(self) -> int:
        return len(self.idx)

    def _aug(self, img: np.ndarray) -> np.ndarray:
        r = self.rng
        s = self.size
        for _ in range(6):
            area = r.uniform(0.85, 1.0) * s * s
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
            img = cv2.resize(img, (s, s), interpolation=cv2.INTER_CUBIC)
        if r.random() < 0.5:
            img = img[:, ::-1]
        if r.random() < 0.7:
            a = 1.0 + r.uniform(-0.12, 0.12)
            b = r.uniform(-0.06, 0.06) * 255.0
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        return img

    def __getitem__(self, i: int):
        j = int(self.idx[i])
        img = np.asarray(open_mm(self.mm_path)[j])
        if self.train:
            img = self._aug(img)
        x = torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0).repeat(3, 1, 1)
        x = x.float().div_(255.0).sub_(torch.from_numpy(MEAN)).div_(torch.from_numpy(STD))
        return x, torch.from_numpy(self.labels[j]), j


def build(pretrained: bool = True, drop_path: float = 0.0) -> nn.Module:
    return timm.create_model(NAME, pretrained=pretrained, num_classes=C.NUM_CLASSES,
                             drop_rate=0.1, drop_path_rate=drop_path)


@torch.no_grad()
def extract_prelogits(model: nn.Module, ds: CacheEVA, bs: int, workers: int, device: str):
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers,
                        pin_memory=True, worker_init_fn=seed_worker)
    model.eval()
    feats = None
    idxs = np.zeros(len(ds), dtype=np.int64)
    p = 0
    for x, _, j in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.bfloat16):
            f = model.forward_features(x)
            z = model.forward_head(f, pre_logits=True)
        z = z.float()
        if feats is None:
            feats = np.zeros((len(ds), z.shape[1]), dtype=np.float32)
        feats[p:p + x.shape[0]] = z.cpu().numpy()
        idxs[p:p + x.shape[0]] = j.numpy()
        p += x.shape[0]
        if p % 3200 < x.shape[0]:
            print(f"  LP features {p}/{len(ds)}", flush=True)
    return feats, idxs


@torch.no_grad()
def predict(model: nn.Module, ds: CacheEVA, bs: int, workers: int, device: str):
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers,
                        pin_memory=True, worker_init_fn=seed_worker)
    model.eval()
    probs = np.zeros((len(ds), C.NUM_CLASSES), dtype=np.float32)
    idxs = np.zeros(len(ds), dtype=np.int64)
    p = 0
    for x, _, j in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.bfloat16):
            logits = model(x)
        probs[p:p + x.shape[0]] = torch.sigmoid(logits.float()).cpu().numpy()
        idxs[p:p + x.shape[0]] = j.numpy()
        p += x.shape[0]
    return probs, idxs


def study_level(probs, idxs, ds: CacheEVA):
    sid = ds.study_ids[idxs]
    y_img = ds.labels[idxs]
    uniq, first, inv = np.unique(sid, return_index=True, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    acc = np.zeros((len(uniq), C.NUM_CLASSES), dtype=np.float64)
    np.add.at(acc, inv, probs)
    return acc / cnt[:, None], y_img[first], uniq


def evaluate(model, ds, bs, workers, device):
    probs, idxs = predict(model, ds, bs, workers, device)
    sp, sy, uniq = study_level(probs, idxs, ds)
    pc = M.per_class_auc(sy, sp)
    return {"macro": float(np.nanmean(pc)), "per_class": pc, "study_prob": sp,
            "study_y": sy, "studies": uniq}


@torch.no_grad()
def _probe(model: nn.Module, x: torch.Tensor) -> list:
    """Deterministic fingerprint of the current weights (fp32, no autocast)."""
    was = model.training
    model.eval()
    z = model(x.float()).float().cpu().numpy()
    model.train(was)
    return [round(float(v), 6) for v in z[:4, :5].ravel()]


def _save_ckpt(path: Path, state: dict, args, epoch: int, macro: float,
               weights: str, probe: list) -> None:
    torch.save({"model": state, "args": vars(args), "epoch": epoch,
                "macro_auc": macro, "weights": weights, "arch": "eva02_small_336",
                "norm": "clip", "size": SIZE, "probe": probe,
                "probe_images": 8, "probe_dtype": "fp32"}, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--cache-split", default="train",
                    help="cache prefix to train from; use trainval when valid is folded in")
    ap.add_argument("--lr-epochs", type=int, default=0,
                    help="length of the cosine plan in epochs; 0 means --epochs. "
                         "A 8-epoch plan stopped at 6 is NOT the same as a 6-epoch plan.")
    ap.add_argument("--no-eval", action="store_true",
                    help="final mode: never build or score the monitor split; keep every "
                         "epoch's EMA and hand over last.pt as the fixed endpoint")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=1.0)
    ap.add_argument("--pos-cap", type=float, default=5.0)
    ap.add_argument("--drop-path", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--lpf", type=float, default=0.01, help="C for the LP stage")
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--max-iters", type=int, default=0)
    ap.add_argument("--limit-eval", type=int, default=0)
    ap.add_argument("--tag", default="eva02s_336")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out) if args.out else (C.CKPT / args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = C.LOGS / f"{args.tag}.jsonl"
    if log_path.exists():
        log_path.unlink()

    meta_tr = json.loads((C.cache_dir(args.cache_split, SIZE) / "meta.json").read_text(encoding="utf-8"))
    folds = D.make_folds(meta_tr["subject_ids"], args.folds, seed=42)
    if args.fold >= 0:
        tr_idx = np.where(folds != args.fold)[0]
        va_idx = np.where(folds == args.fold)[0]
        va_split = "train"
    else:  # fold -1: all of train.csv, monitor the official valid split
        tr_idx, va_idx, va_split = None, None, "valid"
    tr_ds = CacheEVA(args.cache_split, True, indices=tr_idx, seed=args.seed)
    va_ds = None if args.no_eval else CacheEVA(va_split, False, indices=va_idx)
    if va_ds is not None and args.limit_eval:
        va_ds.idx = va_ds.idx[:args.limit_eval]

    pw = pos_weight_from(tr_ds.labels[tr_ds.idx], cap=args.pos_cap).to(device)
    print(f"[{args.tag}] EVA-02 S 336  cache={args.cache_split} train={len(tr_ds)} "
          f"eval={len(va_ds) if va_ds is not None else 'none'} "
          f"bs={args.batch} lr_bb={args.lr_backbone} lr_head={args.lr_head} "
          f"epochs={args.epochs} plan={args.lr_epochs or args.epochs}", flush=True)

    model = build(pretrained=True, drop_path=args.drop_path).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[{args.tag}] params {n_par/1e6:.2f}M", flush=True)

    # ---------------- stage 1: linear probe on frozen features
    t0 = time.perf_counter()
    feats, fidx = extract_prelogits(model, tr_ds, args.eval_batch, args.workers, device)
    st_y = D.parse_labels(meta_tr["labels"])[fidx]
    t_fit = time.perf_counter()
    coef, ic = fit_readout(feats, st_y, reg=args.lpf, solver="lbfgs")  # per-image
    print(f"[{args.tag}] LP fit on {len(feats)} images: {time.perf_counter()-t_fit:.0f}s", flush=True)
    with torch.no_grad():
        model.head.weight.copy_(torch.tensor(coef, dtype=model.head.weight.dtype, device=device))
        model.head.bias.copy_(torch.tensor(ic, dtype=model.head.bias.dtype, device=device))
    if va_ds is not None:
        lp = evaluate(model, va_ds, args.eval_batch, args.workers, device)
        print(f"[{args.tag}] LP head only (per-image LR C={args.lpf}) -> fold-{args.fold} "
              f"study macro-AUC {lp['macro']:.4f}  ({time.perf_counter()-t0:.0f}s)", flush=True)
    else:
        nan = float("nan")
        lp = {"macro": nan, "per_class": [nan] * C.NUM_CLASSES}
        print(f"[{args.tag}] LP head fitted on {len(feats)} images; "
              f"evaluation skipped (final mode)  ({time.perf_counter()-t0:.0f}s)", flush=True)

    # ---------------- stage 2: LP-FT
    for p in model.parameters():
        p.requires_grad_(True)
    head_params = list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    bb_params = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": args.lr_backbone},
         {"params": head_params, "lr": args.lr_head}], weight_decay=args.wd)
    ema = EMA(model, args.ema_decay, warmup=False)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                           pin_memory=True, drop_last=True, persistent_workers=False,
                           worker_init_fn=seed_worker)
    spe = max(1, len(tr_loader))
    total_steps = spe * (args.lr_epochs or args.epochs)
    warm_steps = max(1, int(spe * args.warmup))
    base_lrs = [g["lr"] for g in opt.param_groups]

    def cosine(step):
        if step < warm_steps:
            return (step + 1) / warm_steps
        p = (step - warm_steps) / max(1, total_steps - warm_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    best, step = lp["macro"], 0
    history = [{"stage": "LP", "macro_auc": lp["macro"],
                "per_class": [round(float(a), 4) for a in lp["per_class"]]}]
    log_f = open(log_path, "a", encoding="utf-8")
    t_start = time.perf_counter()

    probe_src = va_ds if va_ds is not None else tr_ds
    n_probe = min(8, len(probe_src))
    probe_x = torch.stack([probe_src[i][0] for i in range(n_probe)]).to(device)

    for epoch in range(args.epochs):
        model.train()
        run, nb = 0.0, 0
        te = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for it, (x, y, _) in enumerate(tr_loader):
            if args.max_iters and it >= args.max_iters:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.bfloat16):
                logits = model(x)
                loss = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pw)
            loss.backward()
            for g, lr0 in zip(opt.param_groups, base_lrs):
                g["lr"] = lr0 * cosine(step)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
            step += 1
            run += float(loss.detach())
            nb += 1
            if it % 10 == 0:
                print(f"  e{epoch} it{it}/{spe} loss {run/max(1,nb):.4f} "
                      f"{nb/(time.perf_counter()-te):.2f} it/s", end="\r", flush=True)
        tr_s = time.perf_counter() - te

        backup = ema.apply_to(model)                      # model now holds EMA weights
        ema_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        probe = _probe(model, probe_x)                    # fingerprint of the EMA weights
        if va_ds is not None:
            res = evaluate(model, va_ds, args.eval_batch, args.workers, device)
            macro = res["macro"]
            per_class = res["per_class"]
        else:                                             # final mode: no monitor split
            res, macro = None, float("nan")
            per_class = [float("nan")] * C.NUM_CLASSES
        model.load_state_dict(backup)                     # back to the raw weights
        raw_probe = _probe(model, probe_x)

        rec = {"tag": args.tag, "epoch": epoch, "loss": round(run / max(1, nb), 5),
               "macro_auc": None if not np.isfinite(macro) else macro,
               "train_s": round(tr_s, 1),
               "total_s": round(time.perf_counter() - t_start, 1),
               "per_class": [None if not np.isfinite(a) else round(float(a), 4)
                             for a in per_class]}
        history.append(rec)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if va_ds is not None:
            print(f"\n[{args.tag}] e{epoch} loss {run/max(1,nb):.4f} study-macroAUC {macro:.4f} "
                  f"({tr_s:.0f}s) " + " ".join(
                      f"{i+1}:{'--' if not np.isfinite(a) else f'{a:.3f}'}"
                      for i, a in enumerate(per_class)), flush=True)
        else:
            print(f"\n[{args.tag}] e{epoch} loss {run/max(1,nb):.4f} ({tr_s:.0f}s) "
                  f"[final mode, eval skipped]", flush=True)

        if args.no_eval:
            _save_ckpt(out_dir / "last.pt", ema_state, args, epoch, macro, "ema", probe)
            _save_ckpt(out_dir / "last_raw.pt", model.state_dict(), args, epoch, macro,
                       "raw", raw_probe)
            print(f"  -> saved epoch {epoch} as the fixed endpoint", flush=True)
        elif macro > best:
            best = macro
            _save_ckpt(out_dir / "best.pt", ema_state, args, epoch, macro, "ema", probe)
            _save_ckpt(out_dir / "best_raw.pt", model.state_dict(), args, epoch, macro, "raw", raw_probe)
            print(f"  -> saved best ({best:.4f}) [ema + raw]", flush=True)
        elif epoch == args.epochs - 1:
            _save_ckpt(out_dir / "last.pt", ema_state, args, epoch, macro, "ema", probe)
            _save_ckpt(out_dir / "last_raw.pt", model.state_dict(), args, epoch, macro, "raw", raw_probe)

    log_f.close()
    (out_dir / "history.json").write_text(
        json.dumps({"args": vars(args), "history": history,
                    "best": None if not np.isfinite(best) else best}, indent=2),
        encoding="utf-8")
    tail = "fixed end" if args.no_eval else f"best {best:.4f}"
    print(f"[{args.tag}] done, {tail} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
