#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""体位条件化模型评估：Study 级指标 + 体位分层 + 可直接对比的基线口径

为什么不用 tools/diag_view.py：那个脚本
  ① 走 predict_file()，体位条件化模型没有体位入口（会直接抛错，见 predict.py 的保护）；
  ② 缓存 npz 里的 vp 是"Study 首图体位按 Study 展开"，不是图级真实体位——
     这正是 2026-10-29 查出来的 study_view 指标 bug 的来源。
本脚本改用图级真实体位（XrayDataset.vps，来自原始 csv），逐图传入模型。

用法
----
    python tools/eval_viewcond.py \
        --ckpts runs/v7_cnxT_320_light/best.pt,runs/v19_cnxT_320_viewcond/best.pt

输出
----
    每个模型一行：Study Macro-AUC ｜ 分层 AP/PA/LAT/LL ｜ study_view（按 test 构成加权）
    并把逐图概率缓存到 runs/.cache_valid_pred/，供 tools/eval_pool.py 做融合矩阵。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from data import (VIEW_POSITIONS, XrayDataset, dominant_view,   # noqa: E402
                  study_views)
from metrics import aggregate_study, macro_auc          # noqa: E402
from predict import load_model, predict_file_ens        # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"


def test_dist(data_root):
    """test 的 Study 级体位构成（分层加权目标，口径同 data.dominant_view）"""
    df = pd.read_csv(Path(data_root) / "test.csv", encoding="utf-8-sig", dtype=str)
    per = {sid: dominant_view(list(g.fillna("NA")))
           for sid, g in df.groupby("Study_id", sort=False).ViewPosition}
    return pd.Series(list(per.values())).value_counts(normalize=True).to_dict()


def stratified(y_stu, p_stu, sid_stu, vp_study, tgt, min_n=20):
    """按体位分层算 macro-AUC，再按目标分布加权（与 eval_pool 同口径）"""
    num = den = 0.0
    detail = {}
    for v, w in tgt.items():
        k = np.array([vp_study.get(s, "NA") == v for s in sid_stu])
        if k.sum() < min_n:
            continue
        a, _ = macro_auc(y_stu[k], p_stu[k])
        if np.isnan(a):
            continue
        detail[v] = (round(float(a), 4), int(k.sum()))
        num += a * w
        den += w
    return (num / den if den else float("nan")), detail


def get_preds(ckpt, data_root, split="valid", amp=True, force=False, tag=None):
    """跑一遍官方通路（read_image_sized + 单图前向），缓存逐图概率"""
    CACHE.mkdir(parents=True, exist_ok=True)
    name = tag or Path(ckpt).parent.name
    f = CACHE / f"{name}_{split}_{'fp16' if amp else 'fp32'}.npz"
    if f.exists() and not force:
        z = np.load(f, allow_pickle=True)
        return z["p"], z["y"], z["sid"], z["vp"]

    model, device, ma, _ = load_model(Path(ckpt), amp=amp)
    ds = XrayDataset(data_root, split=split, size=ma["img_size"], train=False)
    need_vp = getattr(model, "view_film", None) is not None
    ps, ys, sids = [], [], []
    for i, (rel, sid, y) in enumerate(ds.rows):
        vps = [ds.vps[i]] if need_vp else None
        ps.append(predict_file_ens([model], device, ds.img_root / rel,
                                   [ma["img_size"]], amp=amp, vps=vps))
        ys.append(y)
        sids.append(sid)
        if (i + 1) % 400 == 0:
            print(f"  {i+1}/{len(ds.rows)}", flush=True)
    p, y, sid = np.stack(ps), np.stack(ys), np.array(sids)
    vp = np.array(ds.vps, dtype=np.int64)        # 图级真实体位（不是 Study 首图）
    np.savez_compressed(f, p=p, y=y, sid=sid, vp=vp)
    return p, y, sid, vp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True, help="逗号分隔的 best.pt 列表")
    ap.add_argument("--data-root", default="data/raw/cxr_first")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--force", action="store_true", help="忽略缓存重跑")
    args = ap.parse_args()

    tgt = test_dist(args.data_root)
    print("[目标构成] test 的 Study 级体位："
          + "  ".join(f"{k}:{v*100:.1f}%" for k, v in tgt.items()))

    rows = []
    for ck in [c.strip() for c in args.ckpts.split(",") if c.strip()]:
        p, y, sid, vp = get_preds(ck, args.data_root, args.split, force=args.force)
        y_stu, p_stu = aggregate_study(y.astype(np.float32), p.astype(np.float32), sid)
        sid_stu = list(dict.fromkeys(sid))
        auc_stu, _ = macro_auc(y_stu, p_stu)
        vp_stu = study_views(sid, vp)
        sv, det = stratified(y_stu, p_stu, sid_stu, vp_stu, tgt)
        per = {k: v[0] for k, v in det.items()}
        rows.append(dict(run=Path(ck).parent.name,
                         study=round(float(auc_stu), 4),
                         study_view=round(float(sv), 4),
                         AP=per.get("AP", np.nan), PA=per.get("PA", np.nan),
                         LAT=per.get("LATERAL", np.nan), LL=per.get("LL", np.nan)))
        print(f"[{Path(ck).parent.name}] study={auc_stu:.4f} study_view={sv:.4f} "
              f"| " + "  ".join(f"{k}={det[k][0]:.4f}(n={det[k][1]})" for k in det))

    T = pd.DataFrame(rows)
    print("\n" + "=" * 92)
    print(T.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if len(T) > 1:
        base = T.iloc[0]
        print("\n相对第一行（" + base.run + "）的差值：")
        for _, r in T.iloc[1:].iterrows():
            print(f"  {r.run:<28} study {r.study-base.study:+.4f}  "
                  f"study_view {r.study_view-base.study_view:+.4f}  "
                  f"AP {r.AP-base.AP:+.4f}")
    print("\n一致性提示：预估线上 ≈ study_view − 0.0095（两个线上点标定的偏差）")


if __name__ == "__main__":
    main()
