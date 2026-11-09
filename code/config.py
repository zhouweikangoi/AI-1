"""Central configuration for the NCCCU 2026 AI challenge (chest X-ray multi-label).

All paths are absolute to avoid ambiguity when the working directory differs.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- hub mirror
# huggingface.co is unreachable from this host (proxy returns 502); hf-mirror.com
# is reachable and serves the timm weights.  Must be set BEFORE huggingface_hub
# is imported, so config.py has to be imported first in every entry point.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENDPOINT", "https://hf-mirror.com")


# ---------------------------------------------------------------- paths
ROOT = Path(os.environ.get("NCCCU_ROOT", "F:/ncccu"))
DATA = ROOT / "data" / "cxr_first"
WORK = ROOT / "work"
CACHE = WORK / "cache"
CKPT = WORK / "ckpt"
LOGS = WORK / "logs"
SUB = WORK / "sub"
BENCH = WORK / "bench"
DOCS = ROOT / "docs"

for _p in (WORK, CACHE, CKPT, LOGS, SUB, BENCH):
    # Tolerate read-only / absent working dirs: the graded package runs predict.py
    # and cost.py from a different location where these paths do not exist, and an
    # exception at import time would take the whole inference path down.
    try:
        _p.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

SPLITS = ("train", "valid", "test")

# ---------------------------------------------------------------- classes
# Official id -> (zh, en).  id 10 is "No Finding" and never co-occurs with 1-9.
CLASSES: dict[int, tuple[str, str]] = {
    1: ("纵膈心影增大", "Enlarged Cardiomediastinum"),
    2: ("气胸", "Pneumothorax"),
    3: ("肺部实变", "Consolidation"),
    4: ("肺炎", "Pneumonia"),
    5: ("肺水肿", "Edema"),
    6: ("心影扩大", "Cardiomegaly"),
    7: ("肺不张", "Atelectasis"),
    8: ("肺部阴影", "Lung Opacity"),
    9: ("胸腔积液", "Pleural Effusion"),
    10: ("无异常发现", "No Finding"),
}
NUM_CLASSES = 10
CLASS_IDS = list(range(1, 11))

# ---------------------------------------------------------------- metadata vocab
VIEW_POSITIONS = ["AP", "PA", "LATERAL", "LL", "UNKNOWN"]  # "PA LLD" -> UNKNOWN
ORIENTATIONS = ["Erect", "Recumbent", "UNKNOWN"]

# ---------------------------------------------------------------- cache layout
# Pre-resized grayscale cache.  Side length in pixels for the shorter edge is
# controlled by CACHE_SIZE; images are stored as fixed CACHE x CACHE uint8.
CACHE_SIZE = 640  # cache side; training crops/resizes down from here
CACHE_DTYPE = "uint8"


def csv_path(split: str) -> Path:
    return DATA / f"{split}.csv"


def image_path(split: str, subject_id: str, study_id: str, dicom_id: str) -> Path:
    return DATA / split / subject_id / study_id / f"{dicom_id}.jpg"


def cache_dir(split: str, size: int = CACHE_SIZE) -> Path:
    return CACHE / f"{split}_{size}"


def env_threads() -> int:
    return int(os.environ.get("NCCCU_THREADS", "0")) or (os.cpu_count() or 8)
