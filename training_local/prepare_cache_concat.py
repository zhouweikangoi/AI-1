"""Concatenate two existing uint8 caches into one, without re-decoding JPEGs.

Used for the final training run, which legally adds the official valid split to
the training set (supplement allows it) after every protocol decision is frozen.
Both halves are already 320x320 uint8 and share the same row convention, so a
byte-level copy is exact — no second resampling, no interpolation drift.

Usage:
    python src/prepare_cache_concat.py --parts train valid --size 320 --out trainval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["train", "valid"])
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--out", default="trainval")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    outs = C.cache_dir(args.out, args.size)
    outs.mkdir(parents=True, exist_ok=True)
    npy, meta_p = outs / "images.npy", outs / "meta.json"
    if npy.exists() and meta_p.exists() and not args.overwrite:
        print(f"exists, skipping: {outs}")
        return

    metas = []
    for p in args.parts:
        m = json.loads((C.cache_dir(p, args.size) / "meta.json").read_text(encoding="utf-8"))
        assert m["size"] == args.size, (p, m["size"])
        metas.append((p, m))
    n_total = sum(m["n"] for _, m in metas)
    print(f"concat {[p for p, _ in metas]} -> {n_total} images ({args.out}_{args.size})")

    mm = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8,
                                   shape=(n_total, args.size, args.size))
    pos = 0
    for name, m in metas:
        src = np.load(C.cache_dir(name, args.size) / "images.npy", mmap_mode="r")
        assert src.shape[0] == m["n"]
        step = 4096
        for i in range(0, m["n"], step):
            j = min(i + step, m["n"])
            mm[pos + i:pos + j] = src[i:j]
        pos += m["n"]
        print(f"  {name}: {m['n']} rows")
    mm.flush()
    del mm

    merged = {"n": n_total, "size": args.size, "parts": [p for p, _ in metas]}
    for key in ("labels", "study_ids", "subject_ids", "view_positions",
                "orientations", "dicom_ids"):
        vals = []
        for _, m in metas:
            vals.extend(m.get(key, []))
        merged[key] = vals
    meta_p.write_text(json.dumps(merged), encoding="utf-8")
    print(f"wrote {npy} ({npy.stat().st_size/1024**3:.1f} GB) and meta.json")


if __name__ == "__main__":
    main()
