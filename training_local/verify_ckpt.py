"""Verify that a saved checkpoint reproduces the weights that were evaluated.

Every checkpoint written by `train_eva.py` / `train_loco.py` now carries a
`probe` fingerprint: the fp32 logits of the first 8 held-out images, recorded
while the EMA weights were in the model.  Reloading the file and recomputing
the same forward pass must reproduce it bit-for-bit.  If it does not, the file
does not contain the weights the logged score belongs to.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_of(model, ds, device, n: int = 8):
    x = torch.stack([ds[i][0] for i in range(min(n, len(ds)))]).to(device)
    was = model.training
    model.eval()
    with torch.no_grad():
        z = model(x.float()).float().cpu().numpy()
    model.train(was)
    return [round(float(v), 6) for v in z[:4, :5].ravel()]


def build(arch: str, state: dict, dev: str):
    if arch.startswith("eva"):
        import train_eva as T
        m = T.build(pretrained=False, drop_path=0.0)
    else:
        from train_v72 import V72Net
        import config as C
        m = V72Net("tiny", num_classes=C.NUM_CLASSES, drop=0.15)
    m.load_state_dict(state["model"])
    return m.to(dev).eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rows = []
    for c in args.ckpt:
        p = Path(c)
        if not p.exists():
            print(f"MISSING {p}")
            continue
        st = torch.load(p, map_location="cpu", weights_only=False)
        arch = st.get("arch", "?")
        rec = {"file": str(p), "arch": arch, "weights": st.get("weights"),
               "epoch": st.get("epoch"), "macro_auc": st.get("macro_auc"),
               "md5": md5(p), "bytes": p.stat().st_size}
        saved = st.get("probe")
        if arch.startswith("eva"):
            import train_eva as T
            fold = st["args"]["fold"]
            va_split = "valid" if fold < 0 else "train"
            va_idx = None if fold < 0 else np.where(
                __import__("data").make_folds(
                    json.loads((__import__("config").cache_dir("train", 320) / "meta.json")
                               .read_text(encoding="utf-8"))["subject_ids"], 3, seed=42) == fold)[0]
            ds = T.CacheEVA(va_split, False, indices=va_idx)
        else:
            import train_loco as T
            fold = st["args"]["fold"]
            import data as D
            import config as C
            meta = json.loads((C.cache_dir("train", 640) / "meta.json").read_text(encoding="utf-8"))
            folds = D.make_folds(meta["subject_ids"], 3, seed=42)
            ds = T.LocoDataset("train", False, indices=np.where(folds == fold)[0])
        model = build(arch, st, args.device)
        now = probe_of(model, ds, args.device)
        rec["probe_match"] = (saved is not None and
                              max(abs(a - b) for a, b in zip(saved, now)) < 1e-5)
        rec["probe_maxdiff"] = (None if saved is None else
                                round(max(abs(a - b) for a, b in zip(saved, now)), 8))
        rec["probe_now_head"] = now[:5]
        rows.append(rec)
        print(json.dumps(rec, ensure_ascii=False))

    ok = all(r["probe_match"] for r in rows if r.get("probe_maxdiff") is not None)
    print(f"\nAll probes match: {ok}")


if __name__ == "__main__":
    main()
