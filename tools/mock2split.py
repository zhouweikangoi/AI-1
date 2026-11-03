#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 `make_mock_data.py` 的宽表布局转成 `data.py` 期望的官方 split 布局。

make_mock_data 产出：
    <root>/<split>/images/<study>_<n>.jpg
    <root>/<split>/labels.csv          # Study_id,c0..c9（宽表 0/1）
data.py 期望（`XrayDataset.img_root = data_root / split`）：
    <root>/<split>.csv                 # 长表：Dicom_id,Subject_id,Study_id,ViewPosition,
                                       #       PatientOrientation,Predict_class（"1;3"，1-based）
    <root>/<split>/<Subject>/<Study>/<Dicom>.jpg

用途：SAM/ASAM 冒烟测试（验证两段式反传不崩），不追求 AUC 有意义。
用法：python tools/mock2split.py --root data/mock_sam
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

SPLITS = [("train", "train"), ("val", "valid")]


def convert(root: Path):
    for src_split, dst_split in SPLITS:
        d = root / src_split
        lab = pd.read_csv(d / "labels.csv", encoding="utf-8-sig", dtype={"Study_id": str})
        cls_cols = [c for c in lab.columns if c.startswith("c")]
        rows = []
        for r in lab.itertuples(index=False):
            sid = getattr(r, "Study_id")
            if not sid:
                continue
            pos = [str(i + 1) for i, c in enumerate(cls_cols) if getattr(r, c) == 1]
            pc = ";".join(pos)
            for img in sorted((d / "images").glob(f"{sid}_*.jpg")):
                subj = sid.split("_")[0]
                dst = root / dst_split / subj / sid / f"{img.stem}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    shutil.copy2(img, dst)
                rows.append(dict(Dicom_id=img.stem, Subject_id=subj, Study_id=sid,
                                 ViewPosition="PA", PatientOrientation="",
                                 Predict_class=pc))
        df = pd.DataFrame(rows)
        df.to_csv(root / f"{dst_split}.csv", index=False, encoding="utf-8")
        print(f"  {dst_split}.csv: {len(df)} 图 / {df.Study_id.nunique()} Study")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/mock_sam")
    a = ap.parse_args()
    convert(Path(a.root))
    print("[完成] 现在可以跑 --data-root", a.root)
