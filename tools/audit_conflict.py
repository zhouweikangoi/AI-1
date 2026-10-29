#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""标签冲突反查 —— 用已收敛的 v2+v7 融合模型在 train 上回扫，
定位"模型极确信、标签相反"的样本，量化脏数据规模。

判据（双阈值，避免单侧偏置）：
  FN-hard : y=1 但 p < 0.05   → 标签说有病变，模型几乎确信没有
  FP-hard : y=0 但 p > 0.95   → 标签说没有，模型几乎确信有

注意：模型自身的错误也会落入这两类。所以本脚本只做"规模量化 + 抽样导出"，
最终定性要靠人眼看图（导出 contact sheet）。

输出：
  runs/audit/conflict_train.csv     每图每类的 p / y / 冲突标记
  runs/audit/conflict_summary.csv   每类的冲突数与占比
  runs/audit/conflict_sheet_*.jpg   抽样拼图供目视复核
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from predict import load_models  # noqa: E402

NAMES = ["纵隔心影增大", "气胸", "肺部实变", "肺炎", "肺水肿",
         "心影扩大", "肺不张", "肺部阴影", "胸腔积液", "无异常"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class PackDS(Dataset):
    def __init__(self, npy, idx_csv, df):
        self.arr = np.load(npy, mmap_mode="r")
        self.idx = pd.read_csv(idx_csv, encoding="utf-8-sig", dtype=str)
        self.df = df

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        im = np.asarray(self.arr[i], dtype=np.float32) / 255.0
        im = (im - MEAN) / STD
        return torch.from_numpy(im).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--models", default="runs/best/b0/best.pt,runs/best/cnx/best.pt")
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--out", default="runs/audit")
    ap.add_argument("--sheet", type=int, default=0, help="导出多少张拼图佐证")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    npy = ROOT / "data/pack320" / f"{args.split}.npy"
    icv = ROOT / "data/pack320" / f"{args.split}_index.csv"
    raw = pd.read_csv(ROOT / "data/raw/cxr_first" / f"{args.split}.csv",
                      encoding="utf-8-sig", dtype=str)
    raw["ViewPosition"] = raw["ViewPosition"].fillna("nan")
    raw["labels"] = raw["Predict_class"].apply(
        lambda s: {int(x) for x in str(s).replace(" ", "").split(";") if x})
    raw["y"] = raw["labels"].apply(lambda s: [1 if c in s else 0 for c in range(1, 11)])

    idx = pd.read_csv(icv, encoding="utf-8-sig", dtype=str)
    print(f"{args.split}: npy {len(idx)} 行 ｜ raw csv {len(raw)} 行")

    # pack 的顺序与 raw csv 是否严格对齐？index 只有 Subject/Study，用序列比对
    same = (idx["Subject_id"].values == raw["Subject_id"].values).all() and \
           (idx["Study_id"].values == raw["Study_id"].values).all()
    if not same:
        raise SystemExit("pack320 的行序与 raw csv 不一致，先重跑 pack_npy.py")
    print("pack 行序与 raw csv 严格对齐：OK")
    order = raw
    Y = np.array(order["y"].tolist(), dtype=np.float32)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, sizes, metas, dev = load_models(args.models, device=dev, amp=True)
    print(f"融合 {len(models)} 个模型，尺寸 {sizes}，设备 {dev}")

    ds = PackDS(npy, icv, raw)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=False,
                    num_workers=0, pin_memory=True)

    P = np.zeros((len(ds), 10), dtype=np.float32)
    k = 0
    with torch.no_grad():
        for bi, x in enumerate(dl):
            x = x.to(dev, non_blocking=True)
            acc = None
            for m, s in zip(models, sizes):
                xi = x if s == x.shape[-1] else torch.nn.functional.interpolate(
                    x, size=(s, s), mode="bilinear", align_corners=False)
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                    o = torch.sigmoid(m(xi).float())
                acc = o if acc is None else acc + o
            acc = (acc / len(models)).float().cpu().numpy()
            P[k:k + len(acc)] = acc
            k += len(acc)
            if bi % 50 == 0:
                print(f"  {k}/{len(ds)}", flush=True)

    np.save(out / f"probs_{args.split}.npy", P)

    # ---- 冲突统计 ----
    rows = []
    for c in range(10):
        p, y = P[:, c], Y[:, c]
        fn = int(((y == 1) & (p < 0.05)).sum())
        fp = int(((y == 0) & (p > 0.95)).sum())
        pos = int(y.sum())
        neg = int((y == 0).sum())
        rows.append({
            "class": c + 1, "name": NAMES[c], "pos": pos, "neg": neg,
            "FN_hard": fn, "FN_rate": fn / max(pos, 1),
            "FP_hard": fp, "FP_rate": fp / max(neg, 1),
            "conflict": fn + fp,
            "conflict_rate": (fn + fp) / max(pos + neg, 1),
        })
    S = pd.DataFrame(rows)
    S.to_csv(out / f"conflict_summary_{args.split}.csv", index=False)

    print("\n" + "=" * 88)
    print("标签冲突统计（p<0.05 判为模型确信阴性；p>0.95 判为模型确信阳性）")
    print("=" * 88)
    print(f"{'类别':<14}{'正例':>7}{'FN硬':>7}{'FN率':>8}{'负例':>8}{'FP硬':>7}{'FP率':>8}")
    for r in rows:
        print(f"{r['name']:<14}{r['pos']:>7}{r['FN_hard']:>7}{r['FN_rate']:>7.1%}"
              f"{r['neg']:>8}{r['FP_hard']:>7}{r['FP_rate']:>7.1%}")
    tot_fn = S.FN_hard.sum()
    tot_pos = S.pos.sum()
    tot_fp = S.FP_hard.sum()
    tot_neg = S.neg.sum()
    print("-" * 88)
    print(f"{'合计':<14}{tot_pos:>7}{tot_fn:>7}{tot_fn/tot_pos:>7.1%}"
          f"{tot_neg:>8}{tot_fp:>7}{tot_fp/tot_neg:>7.1%}")
    print(f"\n硬冲突总数 {tot_fn + tot_fp} / {(tot_pos + tot_neg)} 个(图,类)对 "
          f"= {(tot_fn+tot_fp)/(tot_pos+tot_neg):.2%}")

    # ---- 导出明细 ----
    det = order[["Dicom_id", "Subject_id", "Study_id", "ViewPosition",
                 "PatientOrientation"]].copy()
    det["n_lab"] = [len(set(l) - {10}) for l in order["labels"]]
    det["no_finding"] = [int(10 in l) for l in order["labels"]]
    for c in range(10):
        det[f"p{c+1}"] = P[:, c]
    for c in range(10):
        det[f"y{c+1}"] = Y[:, c].astype(int)
    det["fn_hard_any"] = ((Y == 1) & (P < 0.05)).sum(1)
    det["fp_hard_any"] = ((Y == 0) & (P > 0.95)).sum(1)
    det.to_csv(out / f"conflict_detail_{args.split}.csv", index=False)
    print(f"明细 → runs/audit/conflict_detail_{args.split}.csv")

    # 全对/全错的图级视角
    print(f"\n图级：至少 1 个硬 FN 的图 {int((det.fn_hard_any > 0).sum())} "
          f"({(det.fn_hard_any>0).mean():.1%}) ｜ "
          f"至少 1 个硬 FP 的图 {int((det.fp_hard_any > 0).sum())} "
          f"({(det.fp_hard_any>0).mean():.1%})")

    # 按体位看冲突集中度
    print("\n冲突按体位分布（每千图）：")
    for vp, g in det.groupby("ViewPosition"):
        if len(g) < 50:
            continue
        print(f"  {vp:<10} n={len(g):>6}  FN硬/千图 {g.fn_hard_any.mean()*1000:>7.1f}  "
              f"FP硬/千图 {g.fp_hard_any.mean()*1000:>7.1f}")


if __name__ == "__main__":
    main()
