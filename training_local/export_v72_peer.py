"""Convert a train_v72 checkpoint into the state_dict layout `load_peer` expects.

train_v72.V72Net keeps torchvision's `features` / `avgpool` untouched and only
renames the classifier pieces:

    V72Net.norm  ->  classifier.0      (LayerNorm2d)
    V72Net.fc    ->  classifier.2.1    (Linear, inside Sequential(Dropout, Linear))
    aux_head.*   ->  dropped (never used at inference)

so the converted weights load straight into `peer_models.load_peer`, letting a new
backbone join the delivered pipeline without duplicating the model definition.

Usage:
    python src/export_v72_peer.py --ckpt work/ckpt/t0_tiny320_full --which best \
        --out work/ckpt/t0_tiny320_full/peer_best.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def convert(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if k.startswith("aux_head."):
            continue
        if k.startswith("norm."):
            out["classifier.0." + k.split(".", 1)[1]] = v
        elif k.startswith("fc."):
            out["classifier.2.1." + k.split(".", 1)[1]] = v
        else:
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--which", default="best")
    ap.add_argument("--out", default="")
    ap.add_argument("--fp16", action="store_true", default=True)
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    state = torch.load(ckpt / f"{args.which}.pt", map_location="cpu", weights_only=False)
    sd = convert(state["model"])
    if args.fp16:
        sd = {k: (v.half() if v.dtype.is_floating_point else v) for k, v in sd.items()}
    out = Path(args.out) if args.out else ckpt / f"peer_{args.which}.pt"
    torch.save(sd, out)
    n = sum(v.numel() for v in sd.values())
    print(f"wrote {out}  tensors={len(sd)}  params={n/1e6:.2f}M  "
          f"size={out.stat().st_size/1024**2:.1f}MB  arch={state.get('arch')} "
          f"epoch={state.get('epoch')}")
    missing = [k for k in ("classifier.0.weight", "classifier.2.1.weight") if k not in sd]
    if missing:
        raise SystemExit(f"conversion incomplete, missing {missing}")


if __name__ == "__main__":
    main()
