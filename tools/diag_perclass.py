#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐类诊断：用官方提交通路（predict_file）跑一个带标注的 split，出逐类 AUC。

用途
----
线上分数明显低于本地时，需要区分两种完全不同的原因：
  1) 整体泛化差距      → 所有类别均匀下降，属于欠拟合/过拟合，调训练
  2) 某一类塌了        → 单类 AUC 骤降到 0.5~0.6，多半是类别 id 映射错位（致命 bug）

本脚本按 predict.py 的**同一通路**（predict_file / ValFast / batch=1）推理，
因此结果与 submission.csv 同源，可与 meta.json 里打包通路的
per_class_auc_study 直接对比。

用法
----
  python tools/diag_perclass.py --ckpt runs/v0_b0_224_pre/best.pt \
      --data-root data/raw/cxr_first --split valid
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

from data import CLASS_IDS, NUM_CLASSES, XrayDataset          # noqa: E402
from metrics import aggregate_study, macro_auc                # noqa: E402
from predict import load_model, predict_file                  # noqa: E402
from sklearn.metrics import roc_auc_score                     # noqa: E402

# 官方 10 类（00-赛题档案 §八 已核对：CheXpert 体系去掉 Lung Lesion / Fracture）
CLASS_NAMES = [
    "纵隔心影增大", "气胸", "肺部实变", "肺炎", "肺水肿",
    "心影扩大", "肺不张", "肺部阴影", "胸腔积液", "无异常发现",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（调试）")
    ap.add_argument("--out", default=None, help="逐类结果写 json")
    args = ap.parse_args()

    model, device, ma, meta = load_model(Path(args.ckpt), amp=args.amp)
    size = ma["img_size"]
    ds = XrayDataset(args.data_root, split=args.split, size=size, train=False)

    rows = ds.rows[:args.limit] if args.limit else ds.rows
    n = len(rows)
    print(f"[诊断] {args.split} 共 {n} 张图 / {ds.n_study} 个 Study，"
          f"输入 {size}px，精度 {'fp16' if args.amp else 'fp32'}")

    ps, ys, sids = [], [], []
    t0 = time.time()
    for i, (rel, sid, y) in enumerate(rows):
        p = predict_file(model, device, ds.img_root / rel, size, amp=args.amp)
        ps.append(p)
        ys.append(y)
        sids.append(sid)
        if (i + 1) % 200 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{n}  {el:.0f}s  平均 {el/(i+1)*1000:.0f}ms/张")
    dt = time.time() - t0
    print(f"[诊断] 推理完成 {dt:.1f}s，平均 {dt/n*1000:.1f}ms/张")

    p_img, y_img = np.stack(ps), np.stack(ys)
    y_stu, p_stu = aggregate_study(y_img, p_img, sids)
    auc_macro, auc_cls = macro_auc(y_stu, p_stu)

    # 对照 meta.json 里打包通路（train 时用于选 best 的口径）
    ref = meta.get("per_class_auc_study")
    print(f"\n{'id':>3} {'类别':<12} {'阳性率':>7} {'本通路AUC':>10} "
          f"{'打包通路':>9} {'差值':>8}")
    print("-" * 58)
    for k, cid in enumerate(CLASS_IDS):
        pos = float(y_stu[:, k].mean())
        cur = auc_cls[k]
        r = ref[k] if ref else float("nan")
        d = cur - r if ref else float("nan")
        flag = "  ⚠️" if ref and d < -0.06 else ""
        print(f"{cid:>3} {CLASS_NAMES[k]:<12} {pos*100:>6.1f}% {cur:>10.4f} "
              f"{r:>9.4f} {d:>+8.4f}{flag}")
    print("-" * 58)
    print(f"{'':>3} {'Macro':<12} {'':>7} {auc_macro:>10.4f} "
          f"{(meta.get('best_auc') or float('nan')):>9.4f} "
          f"{auc_macro - (meta.get('best_auc') or float('nan')):>+8.4f}")

    # 判定：均匀下降 vs 单类坍塌
    if ref:
        diffs = np.array([auc_cls[k] - ref[k] for k in range(NUM_CLASSES)])
        print(f"\n[判定] 逐类差值 min={diffs.min():+.4f} max={diffs.max():+.4f} "
              f"std={diffs.std():.4f}")
        if diffs.min() < -0.10:
            k = int(np.argmin(diffs))
            print(f"  ⚠️ 类别 {k+1}({CLASS_NAMES[k]}) 单项掉 {diffs[k]:+.4f}，"
                  f"疑似类别映射/标签问题，不是普通泛化")
        else:
            print("  → 无单类坍塌，差值分布均匀，属口径差异或泛化差距")

    if args.out:
        out = {
            "ckpt": str(args.ckpt), "split": args.split, "size": size,
            "amp": args.amp, "ms_per_img": round(dt / n * 1000, 2),
            "macro_auc": round(auc_macro, 6),
            "per_class": {str(cid): round(float(auc_cls[k]), 6)
                          for k, cid in enumerate(CLASS_IDS)},
            "pos_rate": {str(cid): round(float(y_stu[:, k].mean()), 6)
                         for k, cid in enumerate(CLASS_IDS)},
        }
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        print(f"[诊断] 结果已写入 {args.out}")


if __name__ == "__main__":
    main()
