#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多标签胸片分类训练（两条路线一开关切换）

用法：
    python code/train.py --data-root data/mock --epochs 3 --no-pretrained
    python code/train.py --data-root data/mock --epochs 3            # ImageNet 预训练
    python code/train.py --data-root data/train --model resnet50 --img-size 384

合规：--no-pretrained 为从零训练（任何读法下合规的保底路线）；
--pretrained 是否合规待官方书面答复，答复前不用于最终提交。

实验纪律（沿 04-走进照片复用分析.md）：每档只动一个变量，输出目录按
tag 区分，meta.json 记录全部超参——台账（06-实验台账.md）与之一一对应。
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import NUM_CLASSES, build_loaders
from metrics import aggregate_study, macro_auc, macro_f1
from model import HEADS, build_model, replace_head


def seed_all(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    ys, ps, sids = [], [], []
    for x, y, sid in loader:
        with torch.amp.autocast("cuda"):
            p = model(x.to(device, non_blocking=True))
        ps.append(torch.sigmoid(p.float()).cpu())
        ys.append(y)
        sids += list(sid)
    return (torch.cat(ys).numpy(), torch.cat(ps).numpy(), sids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/mock")
    ap.add_argument("--model", default="efficientnet_b0",
                    choices=list(HEADS))
    ap.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True,
                    help="--no-pretrained = 从零训练（合规保底路线）")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--pos-weight", choices=["auto", "none"], default="auto",
                    help="加权BCE：按类别频率倒数，截断到[1,10]——过强会伤AUC")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--cache", default=None,
                    help="预缩放缓存根（tools/make_cache.py 生成）")
    ap.add_argument("--pack", default=None,
                    help="打包目录（tools/pack_npy.py 生成）——比 --cache 快一个数量级，优先用")
    ap.add_argument("--tag", default=None, help="输出目录名；缺省按配置自动生成")
    ap.add_argument("--out-root", default="runs")
    args = ap.parse_args()

    seed_all()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    tag = args.tag or (f"{args.model}_{args.img_size}"
                       f"{'_pre' if args.pretrained else '_scratch'}")
    out_dir = Path(args.out_root) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_ds, va_ds, tr_loader, va_loader = build_loaders(
        args.data_root, size=args.img_size, batch_size=args.batch_size,
        workers=args.workers, cache=args.cache, pack=args.pack)
    print(f"[数据] 训练 {len(tr_ds)} 图 / {tr_ds.n_study} Study ｜ "
          f"验证 {len(va_ds)} 图 / {va_ds.n_study} Study")

    model = replace_head(build_model(args.model, args.pretrained), args.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    size_mb = n_params * 4 / 1e6
    print(f"[模型] {args.model} {'预训练' if args.pretrained else '从零'} | "
          f"{n_params/1e6:.1f}M 参数 | fp32 约 {size_mb:.0f} MB"
          f"{' ⚠️超500MB红线' if size_mb > 500 else '（500MB红线内）'}")

    if args.pos_weight == "auto":
        pos = np.array([r[2] for r in tr_ds.rows]).sum(0)
        neg = len(tr_ds.rows) - pos
        pw = np.clip(neg / np.maximum(pos, 1), 1.0, 10.0)
        print(f"[损失] pos_weight: {np.round(pw, 1).tolist()}")
        pw_t = torch.tensor(pw, dtype=torch.float32, device=device)
    else:
        pw_t = None
    crit = nn.BCEWithLogitsLoss(pos_weight=pw_t)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    steps_per_epoch = max(len(tr_loader), 1)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup_steps, 1.0)
        if s < warmup_steps else
        0.5 * (1 + np.cos(np.pi * (s - warmup_steps) / max(total_steps - warmup_steps, 1))))
    scaler = torch.amp.GradScaler("cuda")

    meta = {"args": vars(args), "n_params": n_params, "size_mb_fp32": size_mb,
            "best_auc": 0.0, "history": []}
    best = 0.0
    for ep in range(args.epochs):
        model.train()
        t0, loss_sum = time.time(), 0.0
        for it, (x, y, _) in enumerate(tr_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item()
        y_img, p_img, sid_img = evaluate(model, va_loader, device)
        y_stu, p_stu = aggregate_study(y_img, p_img, sid_img)
        auc_img, aucs = macro_auc(y_img, p_img)
        auc_stu, aucs_stu = macro_auc(y_stu, p_stu)
        f1_stu = macro_f1(y_stu, p_stu)
        row = {"epoch": ep + 1, "loss": round(loss_sum / steps_per_epoch, 4),
               "lr": sched.get_last_lr()[0], "auc_image": round(auc_img, 4),
               "auc_study": round(auc_stu, 4), "f1_study@0.5": round(f1_stu, 4),
               "sec": round(time.time() - t0, 1)}
        meta["history"].append(row)
        print(f"[ep{ep+1}/{args.epochs}] loss={row['loss']} "
              f"AUC图={auc_img:.4f} AUCStudy={auc_stu:.4f} F1={f1_stu:.4f} "
              f"({row['sec']}s)")
        if auc_stu >= best:  # >=：至少落一个 last 可用的权重
            best = auc_stu
            meta["best_auc"] = best
            meta["best_epoch"] = ep + 1
            meta["per_class_auc_study"] = aucs_stu
            torch.save(model.state_dict(), out_dir / "best.pt")
    torch.save(model.state_dict(), out_dir / "last.pt")
    meta["norm"] = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] best Study-AUC={best:.4f} → {out_dir/'best.pt'} "
          f"+ meta.json（台账用）")


if __name__ == "__main__":
    main()
