"""Export an EVA checkpoint to the flat fp16 state_dict the peer loader expects.

`compliance_*` branches load plain `state_dict`s (`weights_only=True`), while the
training entry writes a wrapper with args/probe.  This converts one into the
other without changing any value, and checks the conversion by running both
paths on the same image.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path("F:/ncccu")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="work/ckpt/eva02s_336_full_v2/best.pt")
    ap.add_argument("--out", default="work/research/eva_pkg/eva02s_fp16.pt")
    ap.add_argument("--check", action="store_true", help="compare against eva_runtime")
    args = ap.parse_args()

    ck = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    assert str(ck.get("arch", "")).startswith("eva"), ck.get("arch")
    sd = {k: v.half() for k, v in ck["model"].items()}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, out)
    n = sum(v.numel() for v in sd.values())
    print(f"wrote {out}  {out.stat().st_size/1024**2:.1f} MB  params {n/1e6:.2f}M  "
          f"weights={ck.get('weights')} epoch={ck.get('epoch')} auc={ck.get('macro_auc'):.6f}")

    if args.check:
        import eva_runtime as R
        from peer_models import load_peer, peer_forward, decode_gray
        import csv
        rows = list(csv.DictReader(open(ROOT / "data/cxr_first/valid.csv", newline="",
                                        encoding="utf-8")))
        picks = [rows[i] for i in (0, 37, 500, 1200)]
        m_ref, _ = R.load_eva(ROOT / args.ckpt, "cuda", fp16=True, nhwc=True)
        m_peer = load_peer(out, "eva02_small_336", half=True)
        for r in picks:
            p = ROOT / "data/cxr_first/valid" / r["Subject_id"] / r["Study_id"] / f"{r['Dicom_id']}.jpg"
            a = R.infer_one_eva(m_ref, p, "cuda")
            b = peer_forward(m_peer, decode_gray(p, 336), 336, half=True, clip=True)
            print(f"  {r['Dicom_id']}  max|diff| {np.abs(a - b).max():.2e}  "
                  f"argmax {int(a.argmax())}/{int(b.argmax())}")


if __name__ == "__main__":
    main()
