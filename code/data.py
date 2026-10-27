#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多标签胸片数据集与增强 —— 已按官方真实格式对齐（2026-10-27 核对）

真实布局（实测，`tools/prepare_data.py --probe` 输出）：
    data/raw/cxr_first/
        train.csv  valid.csv  test.csv
        train/subject_XXXXX/study_XXXXX/pic_XXXXXX.jpg
        valid/subject_XXXXX/study_XXXXX/pic_XXXXXX.jpg
        test /subject_XXXXX/study_XXXXX/pic_XXXXXX.jpg

csv 列（train/valid）：
    Dicom_id, Subject_id, Study_id, ViewPosition, PatientOrientation, Rows, Columns, Predict_class
test.csv 无 Predict_class（无标签，推理时占位 0）。

⚠️ 标签格式（我们此前假设 c0..c9 的 0/1 列，实际不是）：
    Predict_class 是**分号分隔的类别 id 字符串**，如 "7;6;9"、"3;5;8;9"，id ∈ 1..10。
    **编号从 1 开始，不是 0-9** → 内部统一减 1 转 0-based 索引，提交时再加回 1。
    id=10 为 No Finding，与 1-9 完全互斥（6683 例中与其他类共现 0 次，实测）。

实测统计（2026-10-27）：
    图像 30344 / 1422 / 2218 ｜ Study 18513 / 859 / 1414 ｜ Subject 11055 / 228 / 136
    三个集合的 Subject 零重叠（官方按病人划分，无泄漏）
    原始尺寸 1409-4280 px，长宽比中位 1.20（非方图，Resize 会轻微形变，可接受）

标注协议背景：类别只有在报告中"被正面提及且出现在图像中"才标 1——
未提及≠阴性，0 里混着"没写"，这是 CheXpert/MIMIC 系标注的固有噪声。

设计要点：
- 训练按"图"展开（同 Study 多图共享该 Study 的标签，逐图过增强）；
- 验证也按"图"出概率，指标层（metrics.py）再聚合到 Study 级。
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from xray_io import read_image

# ---- 类别定义（1-based，与官方 csv 一致）----
NUM_CLASSES = 10
CLASS_IDS = list(range(1, NUM_CLASSES + 1))   # [1..10]，提交时直接用这组 id
NO_FINDING_ID = 10                            # 与 1-9 互斥；AUC 上表现为"正常 vs 异常"
ID_OFFSET = 1                                 # 内部索引 = 官方 id - 1

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 医学影像增强红线：只允许水平翻转（左右解剖近似对称），
# 禁止垂直翻转/大角度旋转（上下方向有诊断意义），形变幅度压小。
#
# 性能取舍（2026-10-27 实测）：
#   RandomAffine 在 PIL 上每次约 8-12ms，是数据管线的头号瓶颈（原 435s/轮）。
#   有缓存时改用 RandomResizedCrop（纯裁剪+一次双线性），语义等价（轻度缩放+平移）
#   但快一个数量级；无缓存时才退回 Resize+Affine。
def build_train_tf(size: int, cached: bool = False):
    ops = []
    if cached:
        # 缓存图已是 320×320：直接随机裁+缩放，省一次全图 resize
        ops.append(transforms.RandomResizedCrop(size, scale=(0.85, 1.0),
                                                ratio=(0.9, 1.1)))
    else:
        ops.append(transforms.Resize((size, size)))
        ops.append(transforms.RandomAffine(degrees=5, translate=(0.05, 0.05),
                                           scale=(0.9, 1.1)))
    ops += [
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(ops)


VAL_TF = lambda size: transforms.Compose([
    transforms.Resize((size, size)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def parse_labels(s) -> np.ndarray:
    """'7;6;9' → float32[10]（0-based）。空/NaN → 全 0（测试集）"""
    y = np.zeros(NUM_CLASSES, dtype=np.float32)
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return y
    for tok in str(s).strip().split(";"):
        tok = tok.strip()
        if not tok:
            continue
        y[int(tok) - ID_OFFSET] = 1.0
    return y


def format_labels(y) -> str:
    """内部 0-based 向量 → 官方 '7;6;9' 格式（升序，No Finding 单独）"""
    ids = [str(i + ID_OFFSET) for i, v in enumerate(y) if v > 0.5]
    return ";".join(ids)


def study_of(p) -> str:
    """图像路径 → Study_id。

    官方结构是三层嵌套：subject_00000/study_00000/pic_000000.jpg
    → 直接取父目录名（父目录形如 study_XXXXX）。
    扁平目录（cost.py 自建的计时样本）回落到文件名主干。
    """
    p = Path(p)
    if p.parent.name.startswith("study_"):
        return p.parent.name
    if p.parent.name.startswith("subject_"):
        return p.parent.name          # 异常结构兜底，保证不崩
    return p.stem


def read_split_csv(root, split):
    """读官方 split csv；自动处理 BOM"""
    p = Path(root) / f"{split}.csv"
    if not p.exists():
        raise FileNotFoundError(f"缺标注文件: {p}")
    df = pd.read_csv(p, encoding="utf-8-sig", dtype={
        "Dicom_id": str, "Subject_id": str, "Study_id": str,
        "ViewPosition": str, "PatientOrientation": str})
    return df


class XrayDataset(torch.utils.data.Dataset):
    """逐图多标签数据集，返回 (tensor, label[10], study_id)

    root      : 数据集根（含 {split}.csv 与 {split}/ 目录）
    split     : train / valid / test
    cache     : 预缩放缓存根（tools/make_cache.py 生成）；None 则读原图。
                路径结构与原图一致，缺文件时自动回落到原图。
    """

    def __init__(self, root, split="train", size: int = 224,
                 train: bool = True, cache=None):
        self.root = Path(root)
        self.split = split
        self.img_root = self.root / split
        if not self.img_root.is_dir():
            raise FileNotFoundError(f"缺图像目录: {self.img_root}")
        self.cache_root = Path(cache) if cache else None

        df = read_split_csv(self.root, split)
        has_label = "Predict_class" in df.columns
        label_map = {}
        if has_label:
            # Study 级标签：同 Study 内已实测一致，取首个
            uniq = df.drop_duplicates("Study_id")[["Study_id", "Predict_class"]]
            label_map = {r.Study_id: parse_labels(r.Predict_class)
                         for r in uniq.itertuples()}
        else:
            print(f"[data] {split} 无 Predict_class → 推理模式，标签占位全 0")

        self.rows = []      # (相对路径, study_id, label[10])
        self.subj_of = {}   # study_id → subject_id（官方提交示例首列是 Subject_id）
        missing = 0
        for r in df.itertuples():
            rel = Path(r.Subject_id) / r.Study_id / f"{r.Dicom_id}.jpg"
            if not (self.img_root / rel).exists():
                missing += 1
                continue
            y = label_map.get(r.Study_id, np.zeros(NUM_CLASSES, np.float32))
            self.rows.append((rel, r.Study_id, y))
            self.subj_of.setdefault(r.Study_id, r.Subject_id)
        if missing:
            print(f"[data] ⚠️ {split}: {missing} 条 csv 记录找不到对应图像，已跳过")
        if not self.rows:
            raise RuntimeError(f"{split} 一条数据都没匹配上，检查目录结构")

        self.study_ids = sorted({sid for _, sid, _ in self.rows})
        self.transform = (build_train_tf(size, cached=cache is not None)
                          if train else VAL_TF(size))

    # ---- 便捷属性（train.py 打日志用）----
    @property
    def labels(self) -> np.ndarray:
        return np.stack([y for _, _, y in self.rows])

    @property
    def n_study(self) -> int:
        return len(self.study_ids)

    def __len__(self):
        return len(self.rows)

    def _resolve(self, rel: Path) -> Path:
        if self.cache_root is not None:
            c = self.cache_root / self.split / rel
            if c.exists():
                return c
        return self.img_root / rel

    def __getitem__(self, i):
        rel, sid, y = self.rows[i]
        img = read_image(self._resolve(rel))
        if img is None:
            raise RuntimeError(f"读不到 {rel}（中文路径？必须走 xray_io.read_image）")
        img = Image.fromarray(img[:, :, ::-1])          # BGR→RGB→PIL
        return self.transform(img), torch.from_numpy(y), sid


def _worker_init(_worker_id):
    """⚠️ 关键：每个 DataLoader 子进程默认会继承 OpenMP 线程池（本机 20 核），
    6 个 worker 各开 20 线程 = 120 线程抢 20 核，实测把吞吐从 400+ 图/s 压到 24 图/s。
    这里把每个子进程的 torch / cv2 线程数锁到 1。"""
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass


def build_loaders(data_root, size=224, batch_size=32, workers=8,
                  cache=None, splits=("train", "valid")):
    """返回 (tr_ds, va_ds, tr_loader, va_loader)"""
    tr = XrayDataset(data_root, splits[0], size, train=True, cache=cache)
    va = XrayDataset(data_root, splits[1], size, train=False, cache=cache)
    common = dict(batch_size=batch_size, num_workers=workers,
                  persistent_workers=workers > 0, pin_memory=True,
                  prefetch_factor=4 if workers > 0 else None,
                  worker_init_fn=_worker_init if workers > 0 else None)
    tr_loader = torch.utils.data.DataLoader(tr, shuffle=True, drop_last=False, **common)
    va_loader = torch.utils.data.DataLoader(va, shuffle=False, **common)
    return tr, va, tr_loader, va_loader
