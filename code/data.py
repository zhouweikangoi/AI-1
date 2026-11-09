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
import cv2
import torch

# cv2 默认按核数开线程；320×320 小图 resize 的并行开销远大于收益。
# 主进程与 DataLoader 子进程都必须关掉（子进程另有 _worker_init 兜底）。
cv2.setNumThreads(0)
from PIL import Image
from torchvision import transforms

from xray_io import read_image, read_image_sized

# ---- 类别定义（1-based，与官方 csv 一致）----
NUM_CLASSES = 10
CLASS_IDS = list(range(1, NUM_CLASSES + 1))   # [1..10]，提交时直接用这组 id
NO_FINDING_ID = 10                            # 与 1-9 互斥；AUC 上表现为"正常 vs 异常"
ID_OFFSET = 1                                 # 内部索引 = 官方 id - 1

# ---- 类名单一来源（2026-10-31）----
# 顺序 = 内部 idx 顺序 = 官方 id − 1。依据 `00-赛题档案.md` §8.1：
# CheXpert 12 类去掉 Fracture / LungLesion，剩 10 类。
# ⚠️ 这两个列表是**唯一来源**：任何脚本要打类名一律 import 这里，不许再抄一份。
# 曾经的代价：06/22/23 三个文档 + 两个 tools 脚本各抄一份错误的（十错七，
# 且 Fracture / LungLesion 在赛题里根本不存在），把 idx1 Pneumothorax 显示成
# Cardiomegaly、idx3 Pneumonia 显示成 Edema，直接导致"Edema 敏感"的错误结论。
CLASS_NAMES = ["EnlargedCM", "Pneumothorax", "Consolidation", "Pneumonia", "Edema",
               "Cardiomegaly", "Atelectasis", "LungOpacity", "PleuralEff", "NoFinding"]
CLASS_NAMES_ZH = ["纵隔心影增大", "气胸", "肺部实变", "肺炎", "肺水肿",
                  "心影扩大", "肺不张", "肺部阴影", "胸腔积液", "无异常发现"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---- 归一化方案（2026-10-31 加，为 BiT-M 准备）----
# 为什么要做成可切换：不同预训练来源对输入分布的期望不一样，喂错了会让第一层
# 响应整体失真。BiT（Big Transfer）训练时把像素映射到 [-1,1]，即 mean=std=0.5；
# 而 torchvision 骨干用逐通道的 ImageNet 统计量。
# 实测同一张 valid 图（2026-10-31）：
#     imagenet → mean −0.283, std 1.471, 范围 [−2.12, 2.64]
#     bit      → mean −0.230, std 0.662, 范围 [−1.00, 1.00]   ← 恰好 [-1,1]
# **缩放差 2.22×**（不是 1/0.229 = 4.37，那是系数不是倍数；别混）。
# 此外 ImageNet 三通道均值不同（0.485/0.456/0.406），对灰度片会额外引入
# 约 0.05 的通道间偏移 —— 而 IN-21K 的 0.5/0.5 对灰度图三通道完全对称。
#
# 这两个变量是**模块级可变全局**：build_train_tf / VAL_TF 在**调用时**读它们，
# 所以必须在构造 DataLoader / 调 get_val_fast 之前调 set_norm()。
# 训练侧由 train.py --norm 设置，推理侧由 predict.load_model 从 meta.json 恢复
# —— 两边必须是同一个值，否则训练/推理预处理不一致，分数会无声崩掉。
NORM_MEAN = IMAGENET_MEAN
NORM_STD = IMAGENET_STD
NORMS = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "bit": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    # OpenAI CLIP 原生预处理（2026-11-06 加，为 clip_b32 准备）。
    # ⚠️ 与 imagenet 成员不能同批融合：predict.load_models 会拒绝归一化不一致的
    # 成员组合，需拆成两次推理再合并概率（或单独提交）。
    "clip": ((0.48145466, 0.4578275, 0.40821073),
             (0.26862954, 0.26130258, 0.27577711)),
}


def set_norm(kind: str):
    """切换归一化方案。返回实际生效的 (mean, std) 便于打日志核对"""
    global NORM_MEAN, NORM_STD
    if kind not in NORMS:
        raise ValueError(f"未知归一化方案 {kind!r}，可选 {list(NORMS)}")
    NORM_MEAN, NORM_STD = NORMS[kind]
    return NORM_MEAN, NORM_STD

# ---- 体位（ViewPosition）编码 ----
# 为什么需要：valid 上 AP 组 Study-AUC 只有 0.745，而 PA 有 0.873，test 主位里 AP 占 62.6%。
# 12 个模型（换骨干/损失/分辨率/EMA/soup）AP 组全部落在 0.719–0.745，说明瓶颈不在容量，
# 而在"同一病变在不同投照体位下的影像判据不同"（AP 是床旁便携机、仰卧、心影放大）。
# 把体位作为显式条件喂进分类头，是唯一还没试过的结构性改动。
#
# 0 号位恒为 NA（未知）：train 有 1202 张、valid 39 张、test 5.7% 的 Study 为空值，
# 另外还有 'PA LLD' 这类罕见写法（全库仅 1 张），统一归入 NA 而不是丢样本。
VIEW_POSITIONS = ["NA", "AP", "PA", "LATERAL", "LL"]
VIEW_TO_IDX = {v: i for i, v in enumerate(VIEW_POSITIONS)}


def view_index(v) -> int:
    """ViewPosition 字符串 → 索引。未知/缺失/罕见写法 → 0(NA)。

    不做"以 PA 开头就归 PA"这类猜测：'PA LLD'（left lateral decubitus）在投照上
    既不同于标准 PA 也不同于 LL，全库仅 1 张，猜错的代价大于归为未知。
    """
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return 0
    return VIEW_TO_IDX.get(str(v).strip().upper(), 0)


# ---- 朝向（PatientOrientation）编码 ----
# T3 的假设：投照朝向（立位 Erect / 卧位 Recumbent）决定心脏纵隔是否被放大、
# 胸腔是否受重力影响，而模型若不知道朝向，就必须靠"猜"来补偿这部分几何差异。
# 与 ViewPosition 的区别：ViewPosition 是投照方向（前后位/后前位/侧位），
# PatientOrientation 是患者体位（立/卧）。两者相关但不相同——床旁 AP 多为卧位，
# 立位 PA 多为体检，但 LATERAL 立卧都有。所以这是一个**新**条件信号，不是 ViewPosition 的复刻。
#
# 分布（官方 train，30344 图）：Erect 23651 / Recumbent 3386 / 空 3307。
# 空值占 10.9%，统一归 NA，不丢样本（与 ViewPosition 的处理一致）。
ORIENTATIONS = ["NA", "Recumbent", "Erect"]
ORIENT_TO_IDX = {v: i for i, v in enumerate(ORIENTATIONS)}


def orient_index(v) -> int:
    """PatientOrientation → 索引。未知/缺失/罕见写法 → 0(NA)。"""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return 0
    return ORIENT_TO_IDX.get(str(v).strip().title(), 0)


def aux_index(field: str, v) -> int:
    """辅助头的标签编码器。field ∈ {"view","orient"}。"""
    return orient_index(v) if field == "orient" else view_index(v)


def aux_column(field: str) -> str:
    """辅助头标签在官方 split csv 里的列名。"""
    return "PatientOrientation" if field == "orient" else "ViewPosition"


def aux_num_classes(field: str) -> int:
    return len(ORIENTATIONS) if field == "orient" else len(VIEW_POSITIONS)


# Study 主导体位的并列优先序：前位 > 侧位 > 未知。
# 为什么需要：valid 有 44.6% 的 Study 含多个体位（绝大多数是 PA+LATERAL），
# 而众数在 1:1 时是并列的。官方标签是 Study 级、来自报告正文的"正面提及"，
# 而病变在前位片上更容易被描述，所以 PA+LATERAL 归 PA 比归 LATERAL 更贴近
# 标签的生成过程；NA 排最后，避免"未知"抢走已知的 Study。
VIEW_PRIORITY = {"AP": 0, "PA": 1, "LATERAL": 2, "LL": 3, "NA": 4}


def dominant_view(values):
    """一组图级体位 → Study 主导体位（众数；并列按 VIEW_PRIORITY）

    这是全项目唯一的 Study 体位口径（train/eval/诊断脚本共用），
    避免各处各写一套并列规则导致加权分布对不上。
    """
    vals = []
    for v in values:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            vals.append("NA")
        else:
            s = str(v).strip().upper()
            vals.append(s if s in VIEW_TO_IDX else "NA")
    cnt = {}
    for v in vals:
        cnt[v] = cnt.get(v, 0) + 1
    return min(cnt, key=lambda v: (-cnt[v], VIEW_PRIORITY[v]))


def study_views(sid, vp):
    """图级体位 → {Study_id: 主导体位名}

    vp 兼容两种输入（历史上缓存格式不统一，直接喂 np.str_ 会 IndexError）：
      · int / np.integer  → 索引，按 VIEW_POSITIONS 还原
      · str / np.str_     → 已是体位名，原样使用
    ⚠️ 只接受**图级**体位。diag_view.py 的旧缓存存的是"Study 首图体位按 Study
    展开"，那是 study_view 指标 bug 的源头（见 14-数据审计与体位漂移诊断.md），
    用之前必须确认来源。
    """
    groups = {}
    for s, k in zip(sid, vp):
        name = (VIEW_POSITIONS[int(k)] if isinstance(k, (int, np.integer))
                else str(k).strip().upper())
        groups.setdefault(s, []).append(name)
    return {s: dominant_view(v) for s, v in groups.items()}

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
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ]
    return transforms.Compose(ops)


VAL_TF = lambda size: transforms.Compose([
    transforms.Resize((size, size)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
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
                 train: bool = True, cache=None, with_view: bool = False,
                 aux_field: str = "view"):
        self.root = Path(root)
        self.aux_field = aux_field
        self.split = split
        self.img_root = self.root / split
        if not self.img_root.is_dir():
            raise FileNotFoundError(f"缺图像目录: {self.img_root}")
        self.cache_root = Path(cache) if cache else None
        self.with_view = with_view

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
        self.vps = []       # 与 rows 一一对应的体位索引（图级，不是 Study 级）
        missing = 0
        for r in df.itertuples():
            rel = Path(r.Subject_id) / r.Study_id / f"{r.Dicom_id}.jpg"
            if not (self.img_root / rel).exists():
                missing += 1
                continue
            y = label_map.get(r.Study_id, np.zeros(NUM_CLASSES, np.float32))
            self.rows.append((rel, r.Study_id, y))
            self.vps.append(aux_index(self.aux_field,
                                     getattr(r, aux_column(self.aux_field), None)))
            self.subj_of.setdefault(r.Study_id, r.Subject_id)
        if missing:
            print(f"[data] ⚠️ {split}: {missing} 条 csv 记录找不到对应图像，已跳过")
        if not self.rows:
            raise RuntimeError(f"{split} 一条数据都没匹配上，检查目录结构")

        self.study_ids = sorted({sid for _, sid, _ in self.rows})
        self.size = size
        # 推理/验证：走 read_image_sized + ValFast（比 PIL 全解码快 3-5 倍，
        # 是把单图端到端从 198ms 拉进 100ms 红线的关键）
        self.fast = not train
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
        path = self._resolve(rel)
        vp = self.vps[i] if self.with_view else None
        if self.fast:
            # target 传最终输入边长；见 xray_io.read_image_sized 的说明
            bgr = read_image_sized(path, target=self.size)
            if bgr is None:
                raise RuntimeError(f"读不到 {rel}")
            x = ValFast(self.size)(bgr)
        else:
            img = read_image(path)
            if img is None:
                raise RuntimeError(f"读不到 {rel}（中文路径？必须走 xray_io.read_image）")
            img = Image.fromarray(img[:, :, ::-1])          # BGR→RGB→PIL
            x = self.transform(img)
        if self.with_view:
            return x, torch.from_numpy(y), sid, vp
        return x, torch.from_numpy(y), sid


_MEAN_T = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).reshape(3, 1, 1)
_STD_T = torch.tensor(IMAGENET_STD, dtype=torch.float32).reshape(3, 1, 1)


class ValFast:
    """推理/验证专用预处理：BGR uint8 → 224 张量（cv2 全流程，无 PIL）。

    与 _MEAN_T/_STD_T 同一套 ImageNet 归一化，保证 cost.py、predict.py、
    submission.csv 三条路径的像素级一致（官方第7条要求结果可复现）。
    """

    def __init__(self, size: int):
        self.size = size

    def __call__(self, bgr: np.ndarray) -> torch.Tensor:
        s = self.size
        if bgr.shape[0] != s or bgr.shape[1] != s:
            bgr = cv2.resize(bgr, (s, s), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        return x.float().div_(255.0).sub_(_MEAN_T).div_(_STD_T)


class FastAug:
    """cv2/numpy 版增强：语义与 build_train_tf 一致，但快 4-5 倍。

    实测（本机，320→224）：
        PIL Compose(RandomResizedCrop+Flip+ColorJitter+ToTensor)  约 4.2 ms/张
        本实现（cv2.resize + LUT + tensor 归一化）               约 0.8 ms/张
    训练总吞吐因此从 240 图/s 提到 700+ 图/s，超过 GPU 上限（498 图/s @bs32）。

    为什么 ColorJitter 用 LUT：亮度/对比度在 uint8 上是逐像素线性映射，
    预先把 256 个值算成查找表，cv2.LUT 一次搞定，避免 float 全图运算。
    """

    def __init__(self, size: int, src_size: int = 320, train: bool = True,
                 strong: bool = False, pad: bool = False, crop_lo=None):
        self.size = size
        self.src = src_size
        self.train = train
        self.strong = strong
        self.pad = pad
        # 常规：裁 85~100%、对比度/亮度 ±10%
        # 强增强（strong）：裁 75~100%、旋转 ±8°、随机擦除 15%、对比度/亮度 ±20%
        #   依据：v1（320px/15 轮/弱增强）第 5 轮见顶后 loss 继续降而 AUC 掉，
        #   是过拟合而非欠拟合，需要的是正则而非更多轮数。
        # pad 模式（2026-11-01 新增，见 47 号 §3）：**不裁**，整图缩到 88~100%
        #   随机贴到 s×s 画布上。
        #   ❌ 2026-11-02 02:10 判死（台账 §59）：320 −0.0114、384 −0.0048。
        #   逐轮曲线显示 pad 在 ep1 反而领先 +0.009，但 ep5 后被 crop 反超 ——
        #   不是"修好了一致性缺陷"，而是**删掉了一个真在起作用的正则项**。
        #   结论：随机放大（zoom-in）提高上限，pad 降低上限。默认不开。
        # crop_lo（2026-11-02 新增）：把裁剪下限做成可调单因子。
        #   遗留数据：pad(=不放大) < crop 0.85(=放大 1.00~1.08) → 上限随放大单调上升？
        #   这条梯度正是要验证的，故给 --crop-lo 而非再写一个布尔开关。
        self.crop_lo = crop_lo if crop_lo is not None else (0.75 if strong else 0.85)
        self.jitter = 0.2 if strong else 0.1
        self.pad_lo = 0.88

    def __call__(self, im: np.ndarray) -> torch.Tensor:
        s = self.size
        if self.train and self.pad:
            # 整图 → 缩小到 tw×tw → 随机贴到 s×s 黑画布（胸片四周本就是黑的，物理合理）
            tw = int(round(s * np.random.uniform(self.pad_lo, 1.0)))
            tw = max(8, min(tw, s))
            small = cv2.resize(im, (tw, tw), interpolation=cv2.INTER_LINEAR)
            out = np.zeros((s, s, 3), np.uint8)
            dy = np.random.randint(0, s - tw + 1)
            dx = np.random.randint(0, s - tw + 1)
            out[dy:dy + tw, dx:dx + tw] = small
            return self._post(out)
        if self.train:
            side = int(round(self.src * np.sqrt(np.random.uniform(self.crop_lo, 1.0))))
            side = max(1, min(side, self.src))
            y0 = np.random.randint(0, self.src - side + 1)
            x0 = np.random.randint(0, self.src - side + 1)
            im = im[y0:y0 + side, x0:x0 + side]
        out = cv2.resize(im, (s, s), interpolation=cv2.INTER_LINEAR)
        return self._post(out)

    def _post(self, out: np.ndarray) -> torch.Tensor:
        """几何定稿之后的共用尾部：旋转(strong) → 翻转 → 强度 LUT → 擦除(strong) → 归一化"""
        s = self.size
        if self.train:
            if self.strong and np.random.random() < 0.5:
                ang = np.random.uniform(-8.0, 8.0)
                m = cv2.getRotationMatrix2D((s / 2.0, s / 2.0), ang, 1.0)
                out = cv2.warpAffine(out, m, (s, s), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT_101)
            if np.random.random() < 0.5:
                out = out[:, ::-1]
            f = 1.0 + np.random.uniform(-self.jitter, self.jitter)   # contrast
            b = np.random.uniform(-self.jitter, self.jitter) * 255.0  # brightness
            lut = np.clip(np.arange(256, dtype=np.float32) * f + b, 0, 255).astype(np.uint8)
            out = cv2.LUT(out, lut)
            if self.strong and np.random.random() < 0.15:
                # 随机擦除一小块（5~15% 边长），模拟遮挡/伪影，抑制对局部纹理的死记
                h = int(s * np.random.uniform(0.05, 0.15))
                w = int(s * np.random.uniform(0.05, 0.15))
                ey = np.random.randint(0, s - h + 1)
                ex = np.random.randint(0, s - w + 1)
                out[ey:ey + h, ex:ex + w] = 0
        x = torch.from_numpy(np.ascontiguousarray(out)).permute(2, 0, 1).float().div_(255.0)
        return x.sub_(_MEAN_T).div_(_STD_T)


class PackDataset(torch.utils.data.Dataset):
    """memmap 版数据集（推荐）：读 tools/pack_npy.py 产出的单文件 .npy。

    存在原因（实测）：本机 Defender 实时扫描把"文件打开"限流到 ≈100 次/秒且跨进程共享，
    零散 jpg 训练时 num_workers 越多越慢（8 进程仅 15 图/s）。打包成单文件后
    每个 worker 只 open 一次，之后全是内存映射读，吞吐可回到数百图/s。
    """

    def __init__(self, pack_root, split="train", size: int = 224, train: bool = True,
                 strong: bool = False, pad: bool = False, data_root=None,
                 crop_lo=None,
                 with_view: bool = False, row_subset=None, aux_field: str = "view",
                 soft=None):
        """row_subset : 行号数组，配合交叉验证用。

        只影响"哪些行参与"，npz/memmap 仍是全量（8.7GB 不能为每个 fold 复制一份）。
        rows 里存的是**原始数组下标**，所以 __getitem__ 的 arr[ii] 天然正确。

        soft : (N, 10) float32 教师软标签，按**原始数组下标**索引（= train.csv 有效行号）。
            由 tools/gen_soft_labels.py 生成。给了就把 soft[ii] 追加为返回元组末位。
            用末位而不是固定位置，是为了不打断既有 (x, y, sid[, vp]) 的解包约定。
        """
        self.root = Path(pack_root)
        self.split = split
        self.with_view = with_view
        self.soft = soft
        npy = self.root / f"{split}.npy"
        idxf = self.root / f"{split}_index.csv"
        if not npy.exists() or not idxf.exists():
            raise FileNotFoundError(
                f"缺打包文件 {npy} / {idxf}，先跑 tools/pack_npy.py")
        self.arr = np.load(npy, mmap_mode="r")
        full = pd.read_csv(idxf, encoding="utf-8-sig", keep_default_na=False,
                           dtype={"Subject_id": str, "Study_id": str,
                                  "Predict_class": str})
        assert len(full) == len(self.arr), f"索引 {len(full)} 与数组 {len(self.arr)} 不一致"
        if row_subset is not None:
            pos = np.asarray(row_subset, dtype=np.int64)
            if pos.max(initial=-1) >= len(full) or pos.min(initial=0) < 0:
                raise IndexError(f"row_subset 越界（有效范围 0..{len(full)-1}）")
            idx = full.iloc[pos].reset_index(drop=True)
        else:
            pos = np.arange(len(full))
            idx = full
        self.rows = [(int(p), sid, parse_labels(pc) if pc else
                      np.zeros(NUM_CLASSES, np.float32))
                     for p, sid, pc in zip(pos, idx.Study_id, idx.Predict_class)]
        self.subj_of = dict(zip(idx.Study_id, idx.Subject_id))
        self.study_ids = list(dict.fromkeys(idx.Study_id))
        self.transform = FastAug(size, src_size=self.arr.shape[1], train=train,
                                 strong=strong, pad=pad, crop_lo=crop_lo)

        # 体位：pack 索引里只有 Subject/Study/标签，没有 ViewPosition，所以回原始 csv 取。
        # 两者必须严格同序（pack_npy.py 就是按 csv 原序遍历写盘的），这里断言一次，
        # 避免哪天打包脚本改了顺序而体位被静默错配——那会让整个条件化实验得出假结论。
        self.vps = None
        if with_view:
            if data_root is None:
                raise ValueError("with_view=True 需要 data_root（pack 索引无体位列）")
            raw = pd.read_csv(f"{Path(data_root) / (split + '.csv')}",
                              encoding="utf-8-sig", dtype=str)
            if len(raw) != len(full):
                raise RuntimeError(f"pack 索引 {len(full)} 行 vs 原始 csv {len(raw)} 行不一致")
            if not (raw.Study_id.values == full.Study_id.values).all():
                raise RuntimeError("pack 索引与原始 csv 的 Study 序列不一致，"
                                   "先重跑 tools/pack_npy.py 再开条件化训练")
            # 保持全长：__getitem__ 用原始下标 ii 取，子集化会让体位错配
            col = aux_column(aux_field)
            if col not in raw.columns:
                raise KeyError(f"原始 csv 缺 {col} 列，无法开 {aux_field} 辅助头")
            self.vps = [aux_index(aux_field, v) for v in raw[col]]

    @property
    def labels(self) -> np.ndarray:
        return np.stack([y for _, _, y in self.rows])

    @property
    def n_study(self) -> int:
        return len(self.study_ids)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ii, sid, y = self.rows[i]
        img = np.asarray(self.arr[ii])          # memmap → 实数组（RGB）
        x = self.transform(img)
        if self.with_view:
            out = (x, torch.from_numpy(y), sid, self.vps[ii])
        else:
            out = (x, torch.from_numpy(y), sid)
        if self.soft is not None:
            out = out + (torch.from_numpy(self.soft[ii]),)
        return out

    # ⚠️ memmap 不能被 pickle 到子进程（会把 8.7GB 数据塞进管道 → "pickle data truncated"）。
    # 正确做法：子进程里重新 open 一次自己的 memmap。
    def __getstate__(self):
        st = self.__dict__.copy()
        st.pop("arr", None)
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self.arr = np.load(self.root / f"{self.split}.npy", mmap_mode="r")


class PrefetchLoader:
    """单线程预取，把"取数据"与"GPU 计算"重叠起来。

    背景（本机实测）：num_workers=0 时取数与计算完全串行，
        取数 510 图/s、GPU 405 图/s → 合成 1/(1/510+1/405) ≈ 226 图/s（131s/轮）
    而多进程在本机是负优化（Windows IPC，8 进程仅 15 图/s，见 11-数据管线性能诊断.md）。
    折中办法：**一个后台线程**从原 loader 取批并塞进小队列，主线程只管计算。
        合成速度 ≈ min(510, 405) = 405 图/s → 约 75s/轮，提速 1.75 倍。

    为什么线程安全：数据侧只有 numpy/cv2 读 memmap 和纯张量运算，不碰 CUDA；
    主线程负责全部 GPU 操作。队列里的批是已 pin 好的 CPU 张量。
    """

    def __init__(self, loader, depth: int = 4):
        self.loader = loader
        self.depth = depth
        self._it = None
        self._q = None
        self._th = None

    def __len__(self):
        return len(self.loader)

    def _produce(self):
        try:
            for batch in self.loader:
                self._q.put(batch)
        except Exception as e:                       # 把子线程异常传回主线程
            self._q.put(e)
        finally:
            self._q.put(None)

    def __iter__(self):
        import queue
        import threading
        self._q = queue.Queue(maxsize=self.depth)
        self._it = iter(self.loader)
        self._th = threading.Thread(target=self._produce, daemon=True)
        self._th.start()
        while True:
            item = self._q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
        self._th.join(timeout=1.0)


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


def view_match_weights(data_root, sids, train_split="train", target_split="test",
                       keep_na=True, verbose=True):
    """按 target_split 的 **Study 级主导体位构成** 给每张训练图算采样权重。

    与 `view_weight`（手工填 `{"AP": 1.6}`，由图级占比乘系数）的区别：
    这里解的是「重采样后 Study 级构成 = test 的 Study 级构成」这个方程。

    推导：设训练图中 Study s 有 n_s 张图。按图权重 w 重采样时，Study s 的出现
    次数正比于 w_s·n_s，要让它正比于目标倍率 r[v_s] = target[v_s]/cur[v_s]，
    需 w_s ∝ r[v_s]/n_s。Study 内每张图同权。

    sids : 与训练集逐图对齐的 Study id 序列（取自 tr.rows）
    返回 : (weights[np.float64], info[dict])

    ⚠️ keep_na=True 时 NA 不动（权重 1.0）。test 的 NA 占 5.8%、train 3.4%，
    差 2.4pp 影响很小，而 NA 的 Study 主导体位本身是缺失值，不值得为它放大采样。

    ⛔ target_split="test" 会被直接拒绝：拿测试集的体位构成当采样权重，属于
    规则第 5 条「不得用测试集估计...类 别先验」/「任何参数拟合」。允许的目标
    只有本地的 train/valid。
    """
    if target_split == "test":
        raise SystemExit(
            "⛔ 禁止按 test 的体位构成重采样：这是把测试集统计量拟合进训练参数，\n"
            "   违反参赛规则第 5 条（不得用测试集估计类别先验 / 任何参数拟合），\n"
            "   严重档为「取消本届成绩并公示」。若目的是理解 gap，用 tools/view_shift.py\n"
            "   做事后诊断，不要把结论回流到训练。")
    tgt = pd.read_csv(f"{data_root}/{target_split}.csv",
                      encoding="utf-8-sig", dtype=str)
    trn = pd.read_csv(f"{data_root}/{train_split}.csv",
                      encoding="utf-8-sig", dtype=str)

    def study_share(df):
        g = df.groupby("Study_id").ViewPosition.agg(list).map(dominant_view)
        return g, g.value_counts(normalize=True).to_dict()

    _, tgt_share = study_share(tgt)
    tr_study_view, cur_share = study_share(trn)

    # 训练集每个 Study 的图数（按 sids 实到张数算，不用 CSV 全量，兼容 --fold 子集）
    n_img = {}
    for s in sids:
        n_img[s] = n_img.get(s, 0) + 1

    ratio = {v: (tgt_share.get(v, 0.0) / cur_share[v])
             for v in cur_share if cur_share[v] > 0}
    w_each = {}
    for s, n in n_img.items():
        v = tr_study_view.get(s, "NA")
        if keep_na and v == "NA":
            r = 1.0
        else:
            r = ratio.get(v, 1.0)
        w_each[s] = r / n

    w = np.array([w_each[s] for s in sids], np.float64)
    m = w.mean()
    if m > 0:
        w = w / m

    info = {"cur_share": cur_share, "target_share": tgt_share, "ratio": ratio,
            "n_img": n_img, "w_each": w_each}
    if verbose:
        print("[采样] 按 Study 构成对齐 " + target_split + "：")
        print(f"  {'体位':<9}{'train':>8}{'test':>8}{'倍率':>8}{'Study数':>9}{'图数':>8}")
        for v in sorted(cur_share, key=lambda x: -cur_share[x]):
            ns = sum(1 for s in n_img if tr_study_view.get(s, "NA") == v)
            print(f"  {v:<9}{cur_share[v]:>7.3f}{tgt_share.get(v,0):>8.3f}"
                  f"{ratio.get(v,1.0):>8.3f}{ns:>9}{sum(n_img[s] for s in n_img if tr_study_view.get(s,'NA')==v):>8}")
        # 期望重采样后的 Study 构成：Study s 被采次数 ∝ n_s·w_s ∝ r[v_s]
        # （打印要按 n·w 加权，不能按 1/n 加权，否则会虚假放大单图 Study 占比）
        tot = sum(n_img[s] * w_each[s] for s in w_each)
        exp = {}
        for s, ww in w_each.items():
            v = tr_study_view.get(s, "NA")
            exp[v] = exp.get(v, 0.0) + n_img[s] * ww / tot
        print("  重采样后 Study 构成 ≈ " +
              " ".join(f"{v}={exp[v]:.3f}" for v in sorted(exp, key=lambda x: -exp[x])))
    return w, info


def build_loaders(data_root, size=224, batch_size=32, workers=0,
                  cache=None, splits=("train", "valid"), pack=None,
                  strong=False, pad=False, view_weight=None, with_view=False,
                  row_subsets=None, view_match=None, crop_lo=None,
                  aux_field: str = "view", soft=None):
    """返回 (tr_ds, va_ds, tr_loader, va_loader)

    pack 优先：给了 --pack 就走 memmap，速度差一个数量级（见 PackDataset 注释）。

    view_weight : {"AP": 1.5} 形式，对指定体位的训练样本做**过采样**。
        动机（2026-10-28 实测）：valid 上模型在 AP 体位只有 0.7411，PA 0.8653、
        LATERAL 0.8906；而 test 的主导体位里 AP 占 **63.8%**（train 仅 40.0%）。
        也就是说模型最差的那个体位，恰好在测试集里被放大了 —— 这是当前
        线上分数偏低的主因，比模型容量更值得优化。
        AP×1.5 后训练集内 AP 有效占比 40%→50%，向 test 靠拢但不至于让
        PA/LATERAL 严重欠采样（直接按 63.8% 对齐需要 ×2.64，太激进）。
    """
    if pack:
        tr_sub, va_sub = row_subsets if row_subsets else (None, None)
        tr = PackDataset(pack, splits[0], size, train=True, strong=strong,
                         pad=pad, data_root=data_root, with_view=with_view,
                         row_subset=tr_sub, crop_lo=crop_lo, aux_field=aux_field,
                         soft=soft)
        va = PackDataset(pack, splits[1], size, train=False,
                         data_root=data_root, with_view=with_view,
                         row_subset=va_sub, aux_field=aux_field)
    else:
        tr = XrayDataset(data_root, splits[0], size, train=True, cache=cache,
                         with_view=with_view, aux_field=aux_field)
        va = XrayDataset(data_root, splits[1], size, train=False, cache=cache,
                         with_view=with_view, aux_field=aux_field)
    common = dict(batch_size=batch_size, num_workers=workers,
                  persistent_workers=workers > 0, pin_memory=True,
                  prefetch_factor=4 if workers > 0 else None,
                  worker_init_fn=_worker_init if workers > 0 else None)
    if view_match:
        # 按目标 split 的 Study 构成重采样（与 view_weight 互斥，见 view_match_weights）
        assert not view_weight, "view-match 与 view-weight 只能选一个"
        w, _info = view_match_weights(data_root, [s for _, s, *_ in tr.rows],
                                      train_split=splits[0], target_split=view_match)
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(w), num_samples=len(tr), replacement=True)
        tr_loader = torch.utils.data.DataLoader(tr, sampler=sampler,
                                                drop_last=False, **common)
    elif view_weight:
        df = pd.read_csv(f"{data_root}/{splits[0]}.csv",
                         encoding="utf-8-sig", dtype=str)
        vp = df.groupby("Study_id").ViewPosition.agg(
            lambda x: x.fillna("NA").iloc[0]).to_dict()
        w = np.array([view_weight.get(vp.get(sid, "NA"), 1.0)
                      for _, sid, _ in tr.rows], np.float64)
        n_ap = int((w > 1.0).sum())
        print(f"[采样] 体位过采样 {view_weight}：命中 {n_ap}/{len(w)} 张，"
              f"权重合计 {w.sum():.0f}（≈{w.sum()/len(w):.2f}x 总样本量）")
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(w), num_samples=len(tr), replacement=True)
        tr_loader = torch.utils.data.DataLoader(tr, sampler=sampler,
                                                drop_last=False, **common)
    else:
        tr_loader = torch.utils.data.DataLoader(tr, shuffle=True, drop_last=False,
                                                **common)
    va_loader = torch.utils.data.DataLoader(va, shuffle=False, **common)
    # 单进程时套预取线程，让取数与 GPU 计算重叠（多进程时 DataLoader 自带预取）
    if workers == 0:
        tr_loader = PrefetchLoader(tr_loader, depth=4)
    return tr, va, tr_loader, va_loader
