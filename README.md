# 人工智能挑战赛 工作区总览

> **2026年第八届全国高校计算机能力挑战赛·人工智能挑战赛**
> 创建日期：2026-10-25 ｜ 更新：2026-10-27 ｜ 状态：🟡 **数据已落盘并体检完成，v0 待训**（距省赛截止 **17天**）

---

## 一、参赛身份卡

| 项目 | 内容 |
|---|---|
| 赛题 | 胸部X光片（Chest X-ray）**多标签疾病分类**，10类 |
| 数据 | 训练集18,513次检查（带标注）｜验证集859次｜测试集1,414次（无标注） |
| 评价指标 | **主：宏平均AUC**｜辅：宏平均F1（同分时二次排序） |
| 提交 | `submission.csv`（Study_id + 每类的概率）；初赛只交csv，**国赛需交csv+模型复现验证** |
| 硬约束 | 模型压缩前≤**500MB**｜单图端到端≤**100ms**｜**仅限主办方数据**（外部标注数据违规）｜仅可用主办方训练集 |
| 服务器 | T4 16GB，PyTorch 2.10.0 + torchvision 0.25，Python 3.12，CUDA 12.8 |
| 费用 | 200元/队（国赛不另收） |
| 组队 | 1-3人 + 1名指导老师；允许跨校（以本校通知为准） |
| 报名/省赛截止 | **2026年11月13日 23:59** |
| 国赛 | 11月19日17:00 — 11月24日（交模型复现） |

## 二、关键时间倒排（今天10/25 → 11/13，共19天）

```
第1-3天   下载数据、跑通baseline管线、本地小规模验证
第4-10天  正式训练调优（数据增强、多标签阈值、模型选型）
第11-14天 冲榜迭代 + 合规检查（模型大小/延迟）
第15-17天 最终模型训练 + 测试集推理
第18天    生成 submission.csv 提交（留2天缓冲！）
```

## 三、与华为ICT主线的关系

- 本赛事为**并行项**：21天窗口（现19天）、CV新领域，不影响华为ICT的组队和A1选题推进
- 分工原则：**队内有人接活就报，没人接活就放弃**——不要为它拖慢主线
- 可迁移经验：LMCC T2 的**数据清洗 + 训练循环 + 评测纪律**直接可用；本地RTX 4060 8GB可承担训练

## 四、文件导航

| 文件 | 作用 | 状态 |
|---|---|---|
| `00-赛题档案.md` | 官方赛项规程全量要点 | ✅ |
| `01-备赛计划.md` | 19天倒排 + 每日任务 | ✅ |
| `02-技术方案.md` | baseline选型 + 合规红线 + 冲榜路径 | ✅ |
| `03-提交清单.md` | 提交前后checklist | ✅ |
| `04-走进照片复用分析.md` | 走进照片项目对本次比赛的复用结论（环境/坑/方法论） | ✅ |
| `05-学习路径.md` | LLM/Agent 背景 → 18 天多标签CV 的最小学习清单 | ✅ |
| `06-实验台账.md` | 每次实验一行，超参见 runs/<tag>/meta.json | ✅ |
| `07-官方提问稿.md` | 给官方（群/电话）提问的现成文本 + 答复记录表 | ✅ Q1 已答 |
| `08-现状盘点与冲刺补丁.md` | **10/27 现状 vs 缺口 + 修正后排期（看这个执行）** | ✅ 当前主执行文档 |
| `09-官方参赛规则解读.md` | **官方 11 条规则 + 附录A 材料清单逐条拆解（权威，优先看）** | ✅ 2026-10-27 |
| `09-官方参赛规则（原文PDF）.pdf` / `（原文提取）.txt` | 官方规则原文存档，合规核验时要用 | ✅ |
| `code/` | 训练/推理/评测管线（双路线，中文路径安全） | ✅ 冒烟通过，待接真实数据 |
| `tools/env_smoke_test.py` | 训练环境冒烟测试（用走进照片的 .venv 跑） | ✅ |

## 五、本周必须完成的3件事

1. **确认报名缴费完成**（官网 ncccu.org.cn，200元/队）—— 未缴费=无提交资格
2. **数据集落盘**（10月15日已开放）：解压到 `data/raw/` → 跑 `code/inspect_data.py` 体检 → 改 `data.py` 适配层
3. **首次提交占榜**：v0 训完 → `infer.py` 出 csv → 上传，趁早付格式试错的成本

> ✅ 2026-10-27：**ImageNet 预训练权重已确认合规**（"通用自然图像"），主线走迁移学习，从零训练仅作消融对照。
> ⚠️ 医学预训练权重（CheXpert/MIMIC/NIH）仍属外部标注数据，禁止使用。

---

## 六、队友上手：数据准备与最小可跑流程（2026-10-27 更新）

> 仓库里**不含数据**（33,984 张图约 55GB，走 `.gitignore` 排除）。数据由各自从官方网盘下载。

### 6.1 目录约定（必须严格一致，代码按此路径写死）

```
人工智能挑战赛/
├── data/
│   ├── cxr_first.zip          # 官方原始压缩包（55.23 GB）
│   ├── raw/cxr_first/         # 解压后
│   │   ├── train.csv  valid.csv  test.csv
│   │   ├── train/subject_XXXXX/study_XXXXX/pic_XXXXXX.jpg
│   │   ├── valid/subject_XXXXX/study_XXXXX/pic_XXXXXX.jpg
│   │   └── test /subject_XXXXX/study_XXXXX/pic_XXXXXX.jpg
│   └── cache320/              # 预缩放缓存（可选，但强烈建议）
└── runs/                      # 训练产物（*.pt 不入库，meta.json 入库）
```

### 6.2 三步准备

```bash
# ① 不解压先体检（秒级，确认包完整）
python tools/prepare_data.py --zip data/cxr_first.zip --probe

# ② 解压到 data/raw（可中断续跑，实测约 5 分钟）
python tools/prepare_data.py --zip data/cxr_first.zip --extract --dest data/raw

# ③ 建 320px 预缩放缓存（实测 6.4 分钟，把 30ms/张的原图 IO 降到 1ms 级）
python tools/make_cache.py --root data/raw/cxr_first --out data/cache320 --size 320
```

### 6.3 训练与出提交

```bash
python code/train.py --data-root data/raw/cxr_first --cache data/cache320 \
    --epochs 5 --img-size 224 --batch-size 32 --workers 8 --tag v0_b0_224_pre

python code/predict.py --ckpt runs/v0_b0_224_pre/best.pt \
    --data-root data/raw/cxr_first --cache data/cache320 --out submission.csv
```

### 6.4 官方类别表（务必记住：id 从 **1** 开始，不是 0）

| id | 中文 | English | train 占比 |
|---|---|---|---|
| 1 | 纵膈心影增大 | Enlarged Cardiomediastinum | 3.4% |
| 2 | 气胸 | Pneumothorax | 4.9% |
| 3 | 肺部实变 | Consolidation | 5.1% |
| 4 | 肺炎 | Pneumonia | 7.8% |
| 5 | 肺水肿 | Edema | 13.0% |
| 6 | 心影扩大 | Cardiomegaly | 21.0% |
| 7 | 肺不张 | Atelectasis | 21.4% |
| 8 | 肺部阴影 | Lung Opacity | 24.4% |
| 9 | 胸腔积液 | Pleural Effusion | 25.1% |
| 10 | 无异常发现 | No Finding | 36.1%（与 1-9 互斥） |

### 6.5 提交格式（官方示例原文）

```
Subject_id, Study_id, Predict_class, Probability, Gate
```

- 每个 Study_id 必须**恰好 10 行**（类别 id 1-10 全覆盖）
- `Probability` ∈ [0,1]；`Gate` 用默认阈值 0.5 时**留空**
- `code/predict.py` 自带格式自检，不通过会直接报错
