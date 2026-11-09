# 128 · 两份合规强预训练权重接入完成，chain43 两个 20ep 受控训练已开跑

> 日期：2026-11-07 05:01
> 状态：**下载完成 → 加载链路验证通过 → 训练已启动，判决未出**
> 本文只记录已实测的事实与设计决策，**不预设涨分结论**。
> 承接 `127`（通道突破）→ 本轮把权重真正接进训练通路。

---

## 一、下载结果：`127` 的预估被实测推翻（更快的那一侧）

`125` 判「LAION / DINOv2 权重不可达」→ `127` 订正为「换 `pytorch_model.bin` 可达，单连接 373KB/s，约 15min/份」。
`127` 那个 373KB/s 是 **单线程首段 2MB 的测速**，并行全量下载实测快 8 倍：

| 权重 | 大小（B） | 实测速度 | 耗时 | 校验 |
|---|---:|---:|---:|---|
| `clip_b16_laion2b.bin` | 344,829,806 | **3,055,684 B/s** | 112.8s | 大小精确、`torch.load` 153 keys |
| `dinov2_b14_lvd142m.bin` | 346,381,893 | **2,617,876 B/s** | 132.3s | 大小精确、`torch.load` 174 keys |

两份**并行**下载，04:55:10 → 04:57:26 全部完成（2m17s）。
两份都有 `pos_embed` / `patch_embed`，无 `state_dict` 包装层。产物在 `data/pretrained/`，
被 `.gitignore:2` 的 `data/` 覆盖 → **不入库、不进材料包**。

### 申报用 SHA-256（A5）

```
6bb3abd4ae8295f41ccceef32229b6a9c4d87fd9ef307fd064ecf4535ff1ab09  clip_b16_laion2b.bin
c8f07b5edc5f37f0ec8205fd8777d8c594281d05fc7abd4569f273ea3838e4d6  dinov2_b14_lvd142m.bin
```

---

## 二、加载链路：为什么插值必须放在「权重侧」

### 2.1 实测的键/形状差异（`timm 1.0.30`）

| | ckpt keys | ckpt `pos_embed` | 320 模型 `pos_embed` | 差异 |
|---|---:|---|---|---|
| `vit_base_patch16_clip_224.laion2b` | 153 | (1, **197**, 768) @224 | (1, **401**, 768) = 20²+1 | 多 `head.weight/bias` 2 项 |
| `vit_base_patch14_dinov2.lvd142m` | 174 | (1, **1370**, 768) @518 | (1, **485**, 768) = 22²+1 | **missing 0 / unexpected 0** |

两份权重对 `timm.create_model(..., num_classes=0, img_size=320)` 的 `missing_keys` 都是 **0**；
CLIP 只多一个原分类头，剔除 `head.*` 即可。唯一实质差异是位置编码长度。

### 2.2 处置（`code/model.py`）

```python
sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
from timm.layers import resample_abs_pos_embed
sd["pos_embed"] = resample_abs_pos_embed(
    sd["pos_embed"], new_size=list(model.patch_embed.grid_size),
    num_prefix_tokens=1)
model.load_state_dict(sd, strict=True)
```

**关键设计**：不让 timm 在 forward 里动态插值，而是把插值后的 `pos_embed` 直接存进训练出的
`best.pt`。这样：

- 训练侧 `build_model(name, True)` → 读 `data/pretrained/*.bin` + 插值
- 推理侧 `build_model(name, False)` + `load_state_dict(best.pt)` → **完全不读那两个 345MB 文件**

即**跨机复现边界与 `clip_b32` 一致**：评测机只需 `code/model.py` + `transformers`/`timm` 能构造同构网络，
不需要权重 bin。这一点直接决定材料包能否成立（否则要把 690MB 塞进 500MB 红线）。

### 2.3 回归验证（全部实测通过）

| 项 | 结果 |
|---|---|
| `vit_clip_b16` pretrained=True | 86.0M 参数，320 前向 `(2,10)`、全有限值 |
| `dinov2_b14` pretrained=True | 85.9M 参数，320 前向 `(2,10)`、全有限值 |
| 模拟 predict 侧 `strict=True` | CLIP **153 keys** / DINOv2 **176 keys**，均通过 |
| #17 三成员旧 ckpt | `v7` / `v72` / `v31_384ema_auc` 全部 `load_model` OK |
| 训练显存（bs16@320, AMP fp16, AdamW） | CLIP peak **3.52GB** / DINOv2 peak **4.27GB**（8GB 卡安全） |
| 单步耗时 | CLIP 0.37s / DINOv2 0.31s → 1897 steps/ep ≈ **11.8 / 9.8 min 每轮** |

---

## 三、配方决策：三条纪律，都是为了不重演「欠拟合混杂」

`tools/chain43_strong_pretrain.sh` 跑两个 run，串行：

| tag | 骨干 | norm | epochs | seed |
|---|---|---|---:|---:|
| `v104_clip_b16_laion_20ep_s33` | LAION-2B CLIP ViT-B/16 | imagenet | **20** | 33 |
| `v105_dinov2_b14_lvd_20ep_s33` | LVD-142M DINOv2 ViT-B/14 | imagenet | **20** | 33 |

其余逐项复刻 chain42：`lr 5e-5 / wd 0.05 / warmup 1ep / bs16 / EMA 0.999 /
select_by auc / pos_weight auto cap5 / dropout 0.15 / save-last 2 / pack320`。

**① 为什么 20ep**：chain41 的 8ep 让 B/32 三个 run 的 best 全落在最后一轮，构成欠拟合混杂，
被迫再跑 chain42 补 20ep 才排除（峰值 ep13）。重演会再白烧一轮。而且 `v103`（B/32, 20ep）
是现成基线，20ep 对齐后 **`v103 ↔ v104` 就是「只换预训练权重」的干净对照**。

**② 为什么 imagenet norm**：`predict.py:145-148` 会拒绝归一化方案不一致的混融。
`v101` 用 clip norm 单模更好（0.770043 vs v100 0.766685），但它的 `kd_eval` 只能本地诊断、
**不能进提交包**。DINOv2 的 timm pretrained cfg 本就是 ImageNet mean/std（原生方案）；
CLIP-B/16 用 imagenet norm 在 v100 已验证可训。用 imagenet 才能「若 Δ 转正即可直接构提交」。

**③ 不顺手提 lr**：`116` 里「train loss 降慢 ⇒ lr 太小 ⇒ 提 lr」已被 ConvNeXt-S 两次实验证伪
（lr2e-4 0.8034 / lr5e-4 0.7985）。单因子纪律。

### 判据（跑完看数据，不预设）

| 情形 | 处置 |
|---|---|
| 四成员 Δ > 0 且 `best_epoch` 不在末轮 | 可构提交候选，按「每发回答一个 gap 问题」回填 |
| Δ ≤ 0 | 与 `122` 标定机制一致（弱成员在 OOD 稀释），通用预训练轴封死 |
| `best_epoch == 20` 且曲线仍升 | **仍欠拟合，不是判负证据**，需再给 epoch |

链条每阶段前检查 `runs/PAUSE`；每阶段收尾做产物存在性 + `history >= 20` 检查
（queue37 / chain41 教训：禁止拿未完训权重判决）。

---

## 四、合规清单（规则第 1、2 条）

| 项 | CLIP ViT-B/16 | DINOv2 ViT-B/14 |
|---|---|---|
| 主数据集 | LAION-2B 通用图文 | LVD-142M 自然图像 |
| 是否医学主数据集 | ❌ 否 | ❌ 否 |
| 许可证 | apache-2.0 | apache-2.0 |
| NC / gated | 否 / 否 | 否 / 否 |
| A2 公开链接 | `https://huggingface.co/timm/vit_base_patch16_clip_224.laion2b` | `https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m` |
| A5 SHA-256 | `6bb3abd4…1ab09`（全文见 §一） | `c8f07b5e…838e4d6`（全文见 §一） |

**红线**：规则第 1 条禁止主数据集为医学影像/医学数据库的权重（含 RETFound 及衍生），
第 2 条禁止外部医学数据续训 → CheXpert / MIMIC / NIH / PadChest 全部排除。

**若任一 run 真的进材料包**，还需补：A3 许可证全文（放进 `licenses/`）、
A4 model card（说明主数据集为通用自然图像）、依赖表补 `timm`（已在环境里）。
当前**材料包仍冻结，未改**。

---

## 五、当前状态与边界

- `chain43` **05:01:17 启动**，v104 训练中；预计两个 run 合计约 **7 小时**（B/16 ≈ 3.9h + DINOv2 ≈ 3.3h + 各 1min 缓存/判决）。
- 判决汇总落在 `runs/chain43_eval.log`，训练日志 `runs/v104_clip16.log` / `runs/v105_dino14.log`。
- ⚠️ 环境：E 盘有 0x154 蓝屏史；train.py 每轮写 `best.pt` / `meta.json`，最坏损失一轮；**机器勿睡眠**（历史曾致 CUDA context 失效且无法续跑）。
- **本次未做**：未构建提交、未改冻结材料包、未发线上。#17 = **0.7763** 仍为线上最优。
- 0.78 的账不变：需本地 **0.817091**，历史最高未发 0.813664，缺口 +0.0034。

---

## 六、判据演进记录（不改写原文）

| 文档 | 当时结论 | 后续订正 |
|---|---|---|
| `125` | 「LAION/DINOv2 权重不可达，放弃」 | `127`：只测了 `model.safetensors`（xet CDN），换 `pytorch_model.bin` 可达 |
| `127` | 「373KB/s，约 15min/份」 | 本文：并行全量实测 **3.0 / 2.6 MB/s，2m17s 两份** |
| `126` | 「CLIP 8ep 不能判死」 | `127`：20ep 峰值 ep13 < 0.79 → B/32 真判死 |
| 本文 | 通用预训练轴**未死**（B/16 / B/14 未测） | 待 `chain43` 数据 |
