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
        if self.fast:
            # target 传最终输入边长；见 xray_io.read_image_sized 的说明
            bgr = read_image_sized(path, target=self.size)
            if bgr is None:
                raise RuntimeError(f"读不到 {rel}")
            return ValFast(self.size)(bgr), torch.from_numpy(y), sid
        img = read_image(path)
        if img is None:
            raise RuntimeError(f"读不到 {rel}（中文路径？必须走 xray_io.read_image）")
        img = Image.fromarray(img[:, :, ::-1])          # BGR→RGB→PIL
        return self.transform(img), torch.from_numpy(y), sid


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
                 strong: bool = False):
        self.size = size
        self.src = src_size
        self.train = train
        self.strong = strong
        # 常规：裁 85~100%、对比度/亮度 ±10%
        # 强增强（strong）：裁 75~100%、旋转 ±8°、随机擦除 15%、对比度/亮度 ±20%
        #   依据：v1（320px/15 轮/弱增强）第 5 轮见顶后 loss 继续降而 AUC 掉，
        #   是过拟合而非欠拟合，需要的是正则而非更多轮数。
        self.crop_lo = 0.75 if strong else 0.85
        self.jitter = 0.2 if strong else 0.1

    def __call__(self, im: np.ndarray) -> torch.Tensor:
        s = self.size
        if self.train:
            side = int(round(self.src * np.sqrt(np.random.uniform(self.crop_lo, 1.0))))
            side = max(1, min(side, self.src))
            y0 = np.random.randint(0, self.src - side + 1)
            x0 = np.random.randint(0, self.src - side + 1)
            im = im[y0:y0 + side, x0:x0 + side]
        out = cv2.resize(im, (s, s), interpolation=cv2.INTER_LINEAR)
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
                 strong: bool = False):
        self.root = Path(pack_root)
        self.split = split
        npy = self.root / f"{split}.npy"
        idxf = self.root / f"{split}_index.csv"
        if not npy.exists() or not idxf.exists():
            raise FileNotFoundError(
                f"缺打包文件 {npy} / {idxf}，先跑 tools/pack_npy.py")
        self.arr = np.load(npy, mmap_mode="r")
        idx = pd.read_csv(idxf, encoding="utf-8-sig", keep_default_na=False,
                          dtype={"Subject_id": str, "Study_id": str,
                                 "Predict_class": str})
        assert len(idx) == len(self.arr), f"索引 {len(idx)} 与数组 {len(self.arr)} 不一致"
        self.rows = [(i, sid, parse_labels(pc) if pc else
                      np.zeros(NUM_CLASSES, np.float32))
                     for i, sid, pc in zip(range(len(idx)), idx.Study_id,
                                           idx.Predict_class)]
        self.subj_of = dict(zip(idx.Study_id, idx.Subject_id))
        self.study_ids = list(dict.fromkeys(idx.Study_id))
        self.transform = FastAug(size, src_size=self.arr.shape[1], train=train,
                                 strong=strong)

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
        return self.transform(img), torch.from_numpy(y), sid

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


def build_loaders(data_root, size=224, batch_size=32, workers=0,
                  cache=None, splits=("train", "valid"), pack=None,
                  strong=False, view_weight=None):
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
        tr = PackDataset(pack, splits[0], size, train=True, strong=strong)
        va = PackDataset(pack, splits[1], size, train=False)
    else:
        tr = XrayDataset(data_root, splits[0], size, train=True, cache=cache)
        va = XrayDataset(data_root, splits[1], size, train=False, cache=cache)
    common = dict(batch_size=batch_size, num_workers=workers,
                  persistent_workers=workers > 0, pin_memory=True,
                  prefetch_factor=4 if workers > 0 else None,
                  worker_init_fn=_worker_init if workers > 0 else None)
    if view_weight:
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
