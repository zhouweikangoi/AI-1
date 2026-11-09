"""Inference / prediction pipeline.

This module is the single source of truth for how a model turns files into
probabilities.  `cost.py` imports `load_model` and `infer_one` from here, which is
an explicit requirement of the competition rules ("cost.py must import and call
the same inference function / model-loading logic as predict.py").

Preprocessing notes
-------------------
* Decoding uses OpenCV reduced-scale decoding with an adaptive factor, so that
  the decoded shorter edge is still >= the network input (downsample, never
  upsample).  Measured cost: ~14-16 ms per 2-3K JPEG, versus ~23 ms for a full
  decode.  Since the official latency budget is end-to-end and includes
  preprocessing, this is the single largest lever on the 100 ms limit.
* Normalisation is per-image deterministic, so it is legal under rule 6
  (no cross-sample statistics, no test-time fitting).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import spatial
from scipy.special import expit

import config as C
from data import view_index
from model import CXRNet

cv2.setNumThreads(1)

MEAN = 0.485
STD = 0.229

_REDUCE = {
    1: cv2.IMREAD_GRAYSCALE,
    2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
    4: cv2.IMREAD_REDUCED_GRAYSCALE_4,
    8: cv2.IMREAD_REDUCED_GRAYSCALE_8,
}

# Frontal views carry more diagnostic signal than lateral ones for most of the
# ten findings; CXR-LT top solutions likewise weight the frontal projection
# higher.  The exact ratio is searched on cross-validation and then FROZEN.
# Plain mean across a study's images.  A weight sweep over the lateral-view weight
# (0.0 -> 1.0) plus mean/max pooling gave 0.7638 vs 0.7637 at 448: all inside the
# bootstrap noise band.  Re-weighting adds nothing because every image was already
# trained against its study label, so it is already predicting at study granularity.
# Equal weights also keep cost.py consistent: it sees only image paths, not the
# ViewPosition column, and can therefore only ever compute an unweighted mean.
DEFAULT_VIEW_WEIGHTS = {"AP": 1.0, "PA": 1.0, "LATERAL": 1.0, "LL": 1.0, "UNKNOWN": 1.0}


def pick_flag(path: str | Path, target: int) -> int:
    """Choose a reduction factor keeping the shorter edge >= target."""
    ok = False
    try:
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
        ok = True
    except Exception:
        h = w = 0
    if not ok:
        a = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if a is None:
            raise RuntimeError(f"cannot read {path}")
        h, w = a.shape
        m = min(h, w)
        for f in (8, 4, 2):
            if m / f >= target:
                return _REDUCE[f]
        return _REDUCE[1]
    m = min(h, w)
    for f in (8, 4, 2):
        if m / f >= target:
            return _REDUCE[f]
    return _REDUCE[1]


def decode(path: str | Path, size: int) -> np.ndarray:
    a = cv2.imread(str(path), pick_flag(path, size))
    if a is None:
        raise RuntimeError(f"decode failed: {path}")
    if a.shape[0] != size or a.shape[1] != size:
        a = cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)
    return a


def to_input(gray: np.ndarray, device: str) -> torch.Tensor:
    x = gray.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    t = torch.from_numpy(np.ascontiguousarray(x))[None, None]
    t = t.expand(1, 3, -1, -1)
    return t.to(device, non_blocking=False)


def load_model(ckpt_path: str | Path, device: str = "cuda", fp16: bool = False,
               nhwc: bool = False) -> tuple[CXRNet, dict]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    a = ck["args"]
    model = CXRNet(
        backbone=a["backbone"],
        num_classes=C.NUM_CLASSES,
        use_decoder=not a.get("no_decoder", False),
        use_meta=not a.get("no_meta", False),
        drop=0.0,
        drop_path=0.0,
        pretrained=False,  # the complete checkpoint is loaded below; offline inference
    )
    # "model" holds the EMA weights -- exactly the ones the reported metric used.
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    if nhwc:
        model = model.to(memory_format=torch.channels_last)
    if fp16:
        model = model.half()
    _attach_tap(model)
    return model, a


def _attach_tap(model: "CXRNet") -> None:
    """Capture the 40x40 stage-2 map; it is computed anyway inside the backbone."""
    holder: dict[str, torch.Tensor] = {}
    model._tap = holder
    model.backbone.stages[2].register_forward_hook(
        lambda mod, inp, out: holder.__setitem__("s2", out))


@torch.inference_mode()
def infer_one(model: CXRNet, path: str | Path, size: int, device: str = "cuda",
              view: str = "", orient: str = "", want_feat: bool = False):
    """Full per-image path: decode -> preprocess -> forward -> sigmoid.

    Precision and memory format follow the model itself, so the training-time
    autocast path and the shipped fp16/NHWC path share this single function.
    Returns a (10,) float32 array in class order 1..10, or `(probs, feat)` when
    `want_feat` is set, where feat is the 768-d pooled token mean in float64.

    Every secondary readout in this file is a *linear* map on that same pooled
    vector, so carrying the vector (instead of each readout's logits) keeps one
    encoder pass for any number of readouts, and averaging over a study's views
    commutes with the map exactly.
    """
    gray = decode(path, size)
    x = to_input(gray, device)
    dtype = next(model.parameters()).dtype
    if dtype == torch.float16:
        x = x.half()
    if model.parameters().__next__().is_contiguous(memory_format=torch.channels_last):
        x = x.to(memory_format=torch.channels_last)
    v = torch.tensor([view_index(view)], device=device)
    o = torch.tensor([C.ORIENTATIONS.index(orient) if orient in C.ORIENTATIONS
                      else C.ORIENTATIONS.index("UNKNOWN")], device=device)

    if not want_feat:
        if dtype == torch.float16:
            logits = model(x, v, o)                   # weights already fp16
        else:
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(x, v, o)
        return torch.sigmoid(logits.float()).cpu().numpy()[0]

    tok = model.features(x)
    if model.use_decoder:
        logits = model.head(tok)
    else:
        logits = model.head(model.drop(tok.mean(dim=1)))
    if model.use_meta:
        m = torch.cat([model.view_emb(v), model.ori_emb(o)], dim=-1)
        logits = logits + model.meta_bias(m)
    probs = torch.sigmoid(logits.float()).cpu().numpy()[0]
    feat = tok.mean(dim=1, dtype=torch.float32).cpu().numpy()[0].astype(np.float64)
    s2 = getattr(model, "_tap", {}).get("s2")
    s2v = (spatial.stage2_vector(s2).cpu().numpy()[0].astype(np.float64)
           if s2 is not None else np.zeros(0))
    return probs, feat, s2v


class DualReadout:
    """Fixed second readout: linear map on study-mean pooled tokens.

    Parameters come from `probe_parameters.npz` (coef, intercept) and are never
    updated at inference time.  `share` is a single global constant, not tuned
    per class or per sample.
    """

    def __init__(self, coef: np.ndarray, intercept: np.ndarray, share: float) -> None:
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = np.asarray(intercept, dtype=np.float64)
        self.share = float(share)

    def __call__(self, base: np.ndarray, feat: np.ndarray) -> np.ndarray:
        return (1.0 - self.share) * base + self.share * expit(feat @ self.coef.T + self.intercept)


class ConditionalReadout:
    """Metadata-conditioned linear readout, fused per class with a fixed gate.

    score = W x + b + M m + sum_k (U_k x + c_k) * (m_k - centre_k)

    `x` is the study-mean pooled token vector and `m` the 9 metadata values
    (mean one-hot ViewPosition x5, mean one-hot PatientOrientation x3, log1p of
    the study's image count).  Everything is fitted on the train split and held
    fixed here; the gate is a per-class constant chosen on fold-0.
    """

    def __init__(self, z) -> None:
        self.coef = z["coef"].astype(np.float64)
        self.intercept = z["intercept"].astype(np.float64)
        self.metadata_coef = z["metadata_coef"].astype(np.float64)
        self.condition_coef = z["condition_coef"].astype(np.float64)
        self.condition_intercept = z["condition_intercept"].astype(np.float64)
        self.condition_cols = z["condition_cols"].astype(np.int64)
        self.condition_center = z["condition_center"].astype(np.float64)
        self.gate = z["gate"].astype(np.float64)

    def __call__(self, base: np.ndarray, feat: np.ndarray, metadata: np.ndarray) -> np.ndarray:
        cond = metadata[self.condition_cols] - self.condition_center
        inter = self.condition_coef @ feat + self.condition_intercept      # (10, 3)
        q = expit(self.coef @ feat + self.intercept
                  + self.metadata_coef @ metadata
                  + (inter * cond[None, :]).sum(axis=1))
        return (1.0 - self.gate) * base + self.gate * q


class SpatialReadout:
    """Per-class linear readout on the stage-2 summary block.

    `gate` is zero for every class except the two the fold-0 screen selected
    (pneumothorax and cardiomegaly), so the other eight outputs pass through
    untouched.
    """

    def __init__(self, z) -> None:
        self.coef = z["coef"].astype(np.float64)
        self.intercept = z["intercept"].astype(np.float64)
        self.gate = z["gate"].astype(np.float64)

    def __call__(self, base: np.ndarray, s2: np.ndarray) -> np.ndarray:
        q = expit(s2 @ self.coef.T + self.intercept)
        return (1.0 - self.gate) * base + self.gate * q


def metadata_vector(views: list[str], orients: list[str]) -> np.ndarray:
    """The 9 study-level metadata values, identical to the training-time table."""
    n = len(views)
    m = np.zeros(9, dtype=np.float64)
    for vw in views:
        m[view_index(vw)] += 1.0
    for ori in orients:
        j = C.ORIENTATIONS.index(ori) if ori in C.ORIENTATIONS else C.ORIENTATIONS.index("UNKNOWN")
        m[5 + j] += 1.0
    m[:8] /= max(n, 1)
    m[8] = np.log1p(n)
    return m


def load_dual(path: str | Path, share: float = 0.2) -> "DualReadout":
    z = np.load(str(path))
    return DualReadout(z["coef"], z["intercept"], share)


def load_conditional(path: str | Path) -> "ConditionalReadout":
    return ConditionalReadout(np.load(str(path)))


def load_spatial(path: str | Path) -> "SpatialReadout":
    return SpatialReadout(np.load(str(path)))


def aggregate(probs: np.ndarray, views: list[str],
              weights: dict[str, float] | None = None) -> np.ndarray:
    """Deterministic view-weighted aggregation of one study's images.

    Explicitly permitted by supplement section 7: a deterministic aggregation of
    a patient's own model outputs, with no parameter fitting and no use of
    test-set statistics.
    """
    w = weights or DEFAULT_VIEW_WEIGHTS
    ws = np.array([w.get(v or "UNKNOWN", 0.8) for v in views], dtype=np.float64)
    ws = ws / ws.sum()
    return (probs * ws[:, None]).sum(axis=0)


def predict_split(split: str, ckpt: str, size: int, out_npy: str,
                  device: str = "cuda", batch_log: int = 500,
                  fp16: bool = False, nhwc: bool = False,
                  dual: "DualReadout | None" = None,
                  conditional: "ConditionalReadout | None" = None,
                  spat: "SpatialReadout | None" = None) -> dict:
    """Run a whole split and store study-level probabilities.

    Readouts are applied in a fixed order -- view-weighted mean of the head's
    per-image probabilities, then the linear second readout, then the gated
    metadata-conditioned readout.  All of them read the same single encoder
    pass; none of them looks at another study.
    """
    rows = list(csv.DictReader(open(C.csv_path(split), newline="", encoding="utf-8")))
    model, a = load_model(ckpt, device, fp16=fp16, nhwc=nhwc)
    want_feat = dual is not None or conditional is not None or spat is not None

    by_study: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_study[r["Study_id"]].append(i)

    img_probs = np.zeros((len(rows), C.NUM_CLASSES), dtype=np.float32)
    img_feat = img_s2 = None
    if want_feat:
        d = getattr(model, "num_features", None) or getattr(model, "feature_dim", None) or 768
        img_feat = np.zeros((len(rows), int(d)), dtype=np.float64)
        img_s2 = np.zeros((len(rows), 5 * 384), dtype=np.float64)

    t0 = time.perf_counter()
    for k, r in enumerate(rows):
        p = C.image_path(split, r["Subject_id"], r["Study_id"], r["Dicom_id"])
        out = infer_one(model, p, size, device, r["ViewPosition"], r["PatientOrientation"],
                        want_feat=want_feat)
        if want_feat:
            img_probs[k], img_feat[k], s2v = out
            if spat is not None:
                img_s2[k] = s2v
        else:
            img_probs[k] = out
        if batch_log and (k + 1) % batch_log == 0:
            el = time.perf_counter() - t0
            print(f"  {split} {k+1}/{len(rows)}  {(k+1)/el:.1f} img/s  eta {(len(rows)-k-1)/((k+1)/el):.0f}s",
                  flush=True)

    studies = list(by_study.keys())
    sp = np.zeros((len(studies), C.NUM_CLASSES), dtype=np.float32)
    for i, s_id in enumerate(studies):
        idx = by_study[s_id]
        p = aggregate(img_probs[idx], [rows[j]["ViewPosition"] for j in idx])
        if want_feat:
            feat = img_feat[idx].mean(axis=0, dtype=np.float64)
            if dual is not None:
                p = dual(p, feat)
            if conditional is not None:
                p = conditional(p, feat,
                                metadata_vector([rows[j]["ViewPosition"] for j in idx],
                                                [rows[j]["PatientOrientation"] for j in idx]))
            if spat is not None:
                p = spat(p, img_s2[idx].mean(axis=0, dtype=np.float64))
        sp[i] = p

    np.save(out_npy, sp)
    meta = {"split": split, "ckpt": str(ckpt), "size": size,
            "studies": studies, "view_weights": DEFAULT_VIEW_WEIGHTS,
            "dual_share": None if dual is None else dual.share,
            "conditional": conditional is not None,
            "conditional_gate": None if conditional is None else conditional.gate.tolist(),
            "spatial_gate": None if spat is None else spat.gate.tolist(),
            "elapsed_s": round(time.perf_counter() - t0, 1)}
    Path(out_npy).with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"[{split}] {len(studies)} studies, {len(rows)} images, saved {out_npy}")
    return meta


def write_submission(test_csv: str, probs_npy: str, out_csv: str,
                     gate: float = 0.5, thresholds: dict[int, float] | None = None) -> None:
    """Expand study-level probabilities into the required 10-rows-per-study CSV."""
    rows = list(csv.DictReader(open(test_csv, newline="", encoding="utf-8")))
    meta = json.loads(Path(probs_npy).with_suffix(".json").read_text(encoding="utf-8"))
    studies = meta["studies"]
    sp = np.load(probs_npy)

    subj_of: dict[str, str] = {}
    order: list[str] = []
    for r in rows:
        if r["Study_id"] not in subj_of:
            subj_of[r["Study_id"]] = r["Subject_id"]
            order.append(r["Study_id"])

    assert set(order) == set(studies), "study set mismatch between test.csv and predictions"
    pos = {s: i for i, s in enumerate(studies)}

    thr = thresholds or {}
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Subject_id", "Study_id", "Predict_class", "Probability", "Gate"])
        for s in order:
            p = sp[pos[s]]
            for c in range(1, C.NUM_CLASSES + 1):
                t = float(thr.get(c, gate))
                w.writerow([subj_of[s], s, c, f"{float(p[c-1]):.6f}", f"{t:.2f}"])
    n = len(order) * C.NUM_CLASSES
    print(f"[submission] {len(order)} studies x {C.NUM_CLASSES} = {n} rows -> {out_csv}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--submission", default="")
    ap.add_argument("--gate", type=float, default=0.5)
    ap.add_argument("--fp16", action="store_true", help="ship fp16 weights (faster)")
    ap.add_argument("--nhwc", action="store_true", help="channels_last memory format")
    ap.add_argument("--dual", default="", help="probe_parameters.npz for the second readout")
    ap.add_argument("--share", type=float, default=0.2, help="weight of the second readout")
    ap.add_argument("--conditional", default="", help="conditional_parameters.npz")
    ap.add_argument("--spatial", default="", help="spatial_parameters.npz")
    args = ap.parse_args()

    dual = load_dual(args.dual, args.share) if args.dual else None
    conditional = load_conditional(args.conditional) if args.conditional else None
    spat = load_spatial(args.spatial) if args.spatial else None
    out = args.out or str(C.SUB / f"{args.split}_probs.npy")
    meta = predict_split(args.split, args.ckpt, args.size, out, args.device,
                         fp16=args.fp16, nhwc=args.nhwc, dual=dual,
                         conditional=conditional, spat=spat)
    if args.submission:
        write_submission(str(C.csv_path(args.split)), out, args.submission, args.gate)
    print(json.dumps({k: v for k, v in meta.items() if k != "studies"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
