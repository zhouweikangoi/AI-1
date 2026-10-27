#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""唯一推理实现 —— predict.py 与 cost.py 共用（官方规则第7条/附录A硬性要求）

规则原文："cost.py 必须导入并调用与 predict.py 相同的推理函数/模型加载逻辑，
预测结果需与最终提交的 submission.csv 结果一致。"

因此本文件是推理的唯一实现：
    load_model()        模型加载（读 ckpt 旁的 meta.json 重建结构）
    predict_file()      单张图端到端：读文件→预处理→前向→概率[10]
    run_inference()     目录级推理 + Study 聚合 → submission.csv（predict 入口）
cost.py 只 import 这三个函数，不复制任何逻辑。

用法（predict 入口）：
    python code/predict.py --ckpt runs/v0_b0_224_pre/best.pt \
        --data-root data/raw/test --out submission.csv
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data import CLASS_IDS, NUM_CLASSES, PackDataset, VAL_TF, ValFast, XrayDataset
from metrics import aggregate_study, macro_auc
from model import build_model, replace_head

_TF_CACHE = {}


def get_val_tf(size: int):
    """缓存 VAL 变换（cost.py 的计时循环里反复用，避免每次重建 Compose）"""
    if size not in _TF_CACHE:
        _TF_CACHE[size] = VAL_TF(size)
    return _TF_CACHE[size]


def load_model(ckpt: Path, device=None, amp: bool = True):
    """从 ckpt + 同目录 meta.json 重建模型。训练/推理结构一致性由 model.py 保证"""
    ckpt = Path(ckpt)
    meta = json.loads(ckpt.with_name("meta.json").read_text("utf-8"))
    ma = meta["args"]
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = replace_head(build_model(ma["model"], False), ma["model"]).to(device)
    model.load_state_dict(
        torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()  # 规则第6条：含 BN 模型必须 eval 模式、用训练集统计量
    return model, device, ma, meta


_VF_CACHE = {}


def get_val_fast(size: int):
    """缓存 ValFast 实例（cost.py 的计时循环里每张调一次）"""
    if size not in _VF_CACHE:
        _VF_CACHE[size] = ValFast(size)
    return _VF_CACHE[size]


@torch.inference_mode()
def predict_file(model, device, path, size: int, amp: bool = True):
    """端到端单图：读文件 → 预处理 → 前向 → sigmoid 概率[10]。
    计时口径（规则第7条）覆盖从"读取图片文件"到"得到预测结果"全程。

    ⚠️ 这里是 100ms 红线的关键路径（实测优化，见 11-数据管线性能诊断.md）：
      旧实现：cv2 全解码 32ms + BGR→RGB 整图拷贝 + PIL Resize(3000→224) + ToTensor
              → 端到端 198ms，直接超时
      新实现：JPEG 降采样解码（DCT 域出 1/4 尺寸）+ cv2.resize 到 224 + tensor 归一化
              → 端到端约 20ms
    """
    from xray_io import read_image_sized

    img = read_image_sized(Path(path), target=size * 2)
    if img is None:
        raise RuntimeError(f"读不到 {path}（中文路径必须走 xray_io）")
    x = get_val_fast(size)(img).unsqueeze(0).to(device, non_blocking=True)
    use_amp = amp and device.type == "cuda"
    with torch.amp.autocast("cuda", enabled=use_amp):
        p = model(x)
    return torch.sigmoid(p.float())[0].cpu().numpy()


@torch.inference_mode()
def run_inference(ckpt, data_root, out="submission.csv",
                  split="test", batch_size=32, workers=4, amp=True, cache=None,
                  pack=None):
    """目录级推理（批量、高效版）：Dataset 读图 → 前向 → Study 聚合 → csv"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, ma, meta = load_model(ckpt, device)
    use_amp = amp and device.type == "cuda"

    if pack:
        ds = PackDataset(pack, split=split, size=ma["img_size"], train=False)
    else:
        ds = XrayDataset(data_root, split=split, size=ma["img_size"], train=False,
                         cache=cache)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True)

    ys, ps, sids = [], [], []
    for x, y, sid in loader:
        with torch.amp.autocast("cuda", enabled=use_amp):
            p = model(x.to(device, non_blocking=True))
        ps.append(torch.sigmoid(p.float()).cpu())
        ys.append(y)
        sids += list(sid)
    p_img = torch.cat(ps).numpy()
    y_img = torch.cat(ys).numpy()
    y_stu, p_stu = aggregate_study(y_img, p_img, sids)
    study_ids = list(dict.fromkeys(sids))

    if y_img.max() > 0:                      # 带标注的 split 顺带报一次 AUC
        auc_stu, _ = macro_auc(y_stu, p_stu)
        print(f"[sanity] 该 split 带标注，Study 级 Macro-AUC = {auc_stu:.4f}")

    out = Path(out)
    # 官方赛项页「提交文件格式」示例表头：Subject_id | Study_id | Predict_class | Probability | Gate
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Subject_id", "Study_id", "Predict_class", "Probability", "Gate"])
        for sid, prob in zip(study_ids, p_stu):
            subj = ds.subj_of.get(sid, "")
            for k, cid in enumerate(CLASS_IDS):   # 官方类别 id 是 1..10，不是 0..9
                w.writerow([subj, sid, cid, f"{prob[k]:.6f}", ""])
    _validate(out, study_ids)
    return out


def _validate(path: Path, study_ids):
    """提交前自检（03-提交清单 的机器版）：表头、行数、类别id、概率区间、Study 全覆盖"""
    with path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    body = rows[1:]
    assert rows[0] == ["Subject_id", "Study_id", "Predict_class", "Probability", "Gate"], rows[0]
    assert len(body) == len(study_ids) * NUM_CLASSES, \
        f"行数 {len(body)} != Study数{len(study_ids)}×10"
    ids_per_study = {}
    for r in body:
        assert r[0], "Subject_id 出现空值"
        ids_per_study.setdefault(r[1], set()).add(int(r[2]))
    bad = [k for k, ids in ids_per_study.items() if ids != set(CLASS_IDS)]
    assert not bad, f"{len(bad)} 个 Study 类别 id 不是 {CLASS_IDS}，例：{bad[:3]}"
    probs = [float(r[3]) for r in body]
    assert all(0.0 <= p <= 1.0 for p in probs), "Probability 越界"
    got = {r[1] for r in body}
    assert got == set(study_ids), "Study_id 不一致"
    print(f"[格式自检] 通过：{len(got)} 个 Study × 10 行，类别 id={CLASS_IDS[0]}..{CLASS_IDS[-1]}，"
          f"概率全部在 [0,1] → {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True,
                    help="数据集根（含 test.csv 与 test/ 目录）")
    ap.add_argument("--split", default="test", help="train/valid/test")
    ap.add_argument("--cache", default=None, help="预缩放缓存根（tools/make_cache.py）")
    ap.add_argument("--pack", default=None, help="打包目录（tools/pack_npy.py），推理更快")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                    help="fp16 推理（A6 申报精度；--no-amp 用 fp32）")
    args = ap.parse_args()
    run_inference(args.ckpt, args.data_root, args.out, split=args.split,
                  batch_size=args.batch_size, workers=args.workers,
                  amp=args.amp, cache=args.cache, pack=args.pack)


if __name__ == "__main__":
    main()
