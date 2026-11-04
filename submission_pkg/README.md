# 最终提交材料 · 复现说明

> 对应官方《规则》附录 A 与 2026-10-27《补充说明》第二条。
> 本包内所有文件均可用下方命令独立复现，除官方数据集外不依赖任何外部资源。

## 1 · 一句话方案

三份 **ConvNeXt-Tiny** 独立微调权重（同为 torchvision `IMAGENET1K_V1` 初始化），
推理时对 **sigmoid 概率等权平均**；同一 Study 的多张影像取 **mean**。
无 TTA、无外部数据、无伪标签、无跨样本自适应。

## 2 · 包结构

```
队伍名_最终提交材料/
├── code/
│   ├── train.py           训练脚本（含全部命令行参数，可复现三个成员）
│   ├── predict.py         推理唯一通路（batch=1，原图，确定性预处理）
│   ├── model.py           骨干 + 分类头
│   ├── data.py            数据读取、增强、Study 聚合
│   ├── metrics.py         官方指标 Macro-AUC
│   ├── xray_io.py         影像读取与预处理
│   ├── utils.py           按官方约定的文件名，转发 xray_io + metrics
│   ├── cost.py            测速脚本（与 predict.py 共用同一推理逻辑）
│   └── requirements.txt   对齐官方服务器环境
├── model/                 推理实际加载的权重（解压后 319 MB）
│   ├── v7_320/best.pt
│   ├── v31_s22_384/best.pt
│   └── v31_auc_448/best.pt
├── pretrain_model/        预训练权重原件（110 MB）
│   └── convnext_tiny-983f1562.pth
├── licenses/
│   └── torchvision-BSD-3-Clause.txt
├── cost.py                测速入口（与 code/cost.py 内容相同）
├── 模型核验材料与数据申明清单.xlsx
└── submission.csv         历史最高分那一份（线上 0.7752）
```

`model/` + `pretrain_model/` = **429 MB < 500 MB 上限**。

## 3 · 环境

```
Python 3.12 · CUDA 12.8 · cuDNN 9（官方容器）
torch==2.10.0  torchvision==0.25.0  numpy/pandas/scikit-learn/Pillow
```

`code/requirements.txt` 即此清单。**未包含本地训练环境**（本地为 torch 2.14+cu126 / Py3.10，
仅用于训练，不参与推理）。

## 4 · 复现推理（生成 submission.csv）

```bash
cd code
python predict.py \
  --ckpt ../model/v7_320/best.pt,../model/v31_s22_384/best.pt,../model/v31_auc_448/best.pt \
  --sizes 320,384,448 \
  --data-root <官方数据集根目录> \
  --split test \
  --out ../submission_reproduced.csv \
  --amp
```

- `--data-root` 需含 `test.csv`（列 `Subject_id, Study_id, Dicom_id, ...`）与 `test/` 影像目录。
- `--sizes 320,384,448` **必须与 cost.py 完全一致**，否则两套通路重算会判不一致。
- 脚本末尾打印格式自检：`1414 个 Study × 10 行，类别 id=1..10，概率 ∈ [0,1]`。

> 三个权重在各自 `meta.json` 中记录的训练尺寸为 `320 / 384 / 384`；
> 第三份以 448 推理属 **FixRes 外推**：只改输入 resize，不改权重、BN 统计量或任何可学习参数，
> 属于第 6 条允许的「固定参数前向」。

## 5 · 复现测速

```bash
python cost.py submission.csv <100张计时样本目录> <5张预热图目录> \
  --ckpt "model/v7_320/best.pt,model/v31_s22_384/best.pt,model/v31_auc_448/best.pt" \
  --precision fp16 --sizes "320,384,448" --rounds 3
```

`--precision` 必须与生成 CSV 时一致（本包为 `fp16`），否则概率漂移会触发不一致告警。

**本机实测**（RTX 4060 Laptop 8GB，batch=1，原图通路，GPU 空闲，连续 3 轮）：

| 指标 | 本次（包内 cost.py） | 前一次复测 |
|---|---:|---:|
| 均值 | **59.5 ms** | 64.8 ms |
| 中位 | 59.0 ms | 63.8 ms |
| P95 | 70.4 ms | 77.6 ms |
| 最慢 | 75.3 ms | 84.4 ms |
| 官方上限 | 100 ms（均值） | 100 ms |

两次读数差 5 ms 来自 GPU 占用不同；**真实区间均值 59~65 ms，P95 70~78 ms**，余量 35% 以上。

同一轮的一致性核验：比对 88 个 Study（覆盖 100 张）、容差 1e-3 →
**一致 88 / 不一致 0 / 最大 |Δp| = 5.066e-07**。

## 6 · 三份权重的身份

| 目录 | 训练输入 | 选点依据 | 单模 Study-AUC | SHA-256（前 16 位） |
|---|---:|---|---:|---|
| `v7_320` | 320 | view | 0.8043 | `aa8d29dcb29df91a` |
| `v31_s22_384` | 384 | auc | 0.8044 | `681d2d4af97fbb74` |
| `v31_auc_448` | 384（448 推理） | auc | 0.8050 | `e9493dd6db4f5243` |

三成员等权融合，本地 859 Study **0.8121**，官方线上实测 **0.7752**。
完整 SHA-256 见 `模型核验材料与数据申明清单.xlsx` A5。

## 7 · 合规申报摘要

| 条款 | 本方案做法 |
|---|---|
| 第 1 条 权重 | 仅 torchvision 官方 `convnext_tiny`（BSD-3-Clause，非 NC，非 gated） |
| 第 2 条 数据 | 仅赛方训练集做有监督微调；无外部医学数据、无伪标签 |
| 第 3 条 验证集 | **方案 A**：859 例不并入训练，仅用于 checkpoint 选择 |
| 第 4 条 增强 | 裁剪缩放 + 水平翻转 + 亮度/对比度抖动；推理期全部关闭 |
| 第 5 条 测试集 | 仅本地验证脚本可跑通，未用于任何参数拟合或选择 |
| 第 6 条 推理 | 固定参数前向，`eval()`，无 TTA，无跨样本统计 |
| 第 7 条 耗时 | 均值 64.8 ms < 100 ms |

## 8 · 打包与校验

```bash
cd submission_pkg && zip -r ../队伍名_最终提交材料.zip .
```

打包前自查（已逐项通过）：

- [x] `A5` 的 SHA-256 与 `pretrain_model/`、`model/` 实测一致（`certutil -hashfile ... SHA256` 复核）
- [x] `predict.py` 与 `cost.py` 共用同一推理函数，`--sizes` / `--precision` 已对齐
- [x] 体积 429 MB ≤ 500 MB
- [x] 包内无训练中间产物、无多余格式权重
- [x] `B1` 与三个成员 `meta.json` 的实际配置一致（`fold=None`，未合并 valid）
- [x] 包内 `code/` 已与仓库 `code/` 逐一比对一致（`cmp` 全通过）
