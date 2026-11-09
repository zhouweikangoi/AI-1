#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""骨干网络构建与分类头替换 —— train.py / predict.py 共用的唯一实现

为什么单独拆出来：官方附录A要求提交材料包含 model.py，且 cost.py 必须与
predict.py 调用**相同的**模型加载逻辑。训练侧与推理侧共用本文件，
保证"训练时的头结构 == 推理时加载的头结构"，避免 state_dict 对不上。

预训练权重登记（规则第1条，随提交材料申报）：
    efficientnet_b0  IMAGENET1K_V1  BSD-3-Clause(torchvision)  ✅通用自然图像
    resnet50         IMAGENET1K_V2  BSD-3-Clause(torchvision)  ✅通用自然图像
    convnext_tiny    IMAGENET1K_V1  BSD-3-Clause(torchvision)  ✅通用自然图像
    convnext_small   IMAGENET1K_V1  BSD-3-Clause(torchvision)  ✅通用自然图像
    convnext_base    IMAGENET1K_V1  BSD-3-Clause(torchvision)  ✅通用自然图像
    densenet121      IMAGENET1K_V1  BSD-3-Clause(torchvision)  ✅通用自然图像
    resnetv2_50x1_bit  IN-21K      Apache-2.0(BiT/timm)        ✅通用自然图像（非医学）

关于 resnetv2_50x1_bit（BiT-M R50x1，2026-10-31 引入）：
    来源是 Google BiT 论文的 "BiT-M" 模型（Big Transfer, arXiv:1912.11370），
    预训练数据是 **ImageNet-21K**（1400 万张、21843 类通用自然图像），
    不含任何医学影像 → 合规（见 09 号规则解读 §4.7：禁止的是医学类数据，
    通用自然图像预训练一直允许，且我方从 v0 起就在用 IN-1K）。
    权重的原始发布形态是 .npz，这里走 timm 的移植版（同名模型、已转 safetensors）。
    两点与 torchvision 骨干不同，务必注意：
      1) 归一化：BiT 官方用 mean=std=0.5（即输入映射到 [-1,1]），
         而 data.py 全项目统一用 IMAGENET_MEAN/STD。**本项目仍保持 IMAGENET 归一化
         不变**，理由是让"换骨干"保持单变量；归一化差异留作后续单独一因子验证。
      2) 归一层：全部是 GroupNorm（0 个 BatchNorm）。因此 bs=1 / 小 batch
         不受批统计量影响，推断侧也不依赖训练集统计量（规则第6条更安全）。
"""
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import (convnext_base, convnext_small, convnext_tiny,
                                densenet121, efficientnet_b0, resnet50)

from data import NUM_CLASSES

HEADS = {"efficientnet_b0": 1280, "resnet50": 2048, "convnext_tiny": 768,
         "convnext_small": 768, "convnext_base": 1024, "densenet121": 1024,
         "resnetv2_50x1_bit": 2048, "vit_clip_b16": 768, "dinov2_b14": 768,
         "clip_b32": 768}

# 走 timm 的骨干：项目内名 → timm 模型名。
# 用延迟 import（在 build_model 里才 import timm），这样没装 timm 的机器
# 仍能跑 torchvision 骨干，不会因为一条 import 整个文件起不来。
TIMM_MODELS = {
    "resnetv2_50x1_bit": "resnetv2_50x1_bit.goog_in21k",
    # 2026-11-06 新增：规则第 1 条明确「ImageNet / COCO / LAION 等通用自然图像
    # 或公开文本预训练」合规。这两个都是 LAION / LVD-142M 自然图像，主数据集
    # 非医学，许可证 apache-2.0（timm 仓库 model card 标注，非 NC、非 gated）。
    # ⚠️ 禁止换成 RETFound / CheXpert / MIMIC 等医学权重（规则第 1、2 条）。
    "vit_clip_b16": "vit_base_patch16_clip_224.laion2b",
    "dinov2_b14": "vit_base_patch14_dinov2.lvd142m",
}

# ViT 类需要显式 img_size：timm 会自动把 224/518 的位置编码插值到本项目
# 统一的 320。训练侧与推理侧都走 build_model，参数必须硬编码一致，否则
# state_dict 的 pos_embed 形状对不上（这是加载失败最常见的原因）。
VIT_MODELS = {"vit_clip_b16", "dinov2_b14"}
VIT_IMG_SIZE = 320

# ---- 本地合规强预训练权重（2026-11-07，见 tools/dl_pretrained.sh / `127` §4）------
# 11-06 判「LAION/DINOv2 权重不可达」是错的：当时只测了 model.safetensors（xet CDN
# 限流 29KB/s + 429）。换 pytorch_model.bin 走 cas-bridge 直连，2 分钟下完两份。
# 两份都是通用自然图像/图文预训练（规则第 1 条 ✅），非医学主数据集、非 NC、非 gated。
#
# ★ 跨机复现边界（与 clip_b32 同一纪律）：
#   这两个 bin **只在 pretrained=True（训练首次）时读**。
#   predict.py / cost.py 永远走 build_model(name, False) + load_state_dict(best.pt)，
#   训练出的 ckpt 里已经含插值后的 pos_embed，因此评测机不需要这两个 345MB 文件。
#   bin 放在 data/pretrained/，被 .gitignore 的 `data/` 覆盖，不入库、不进材料包。
_PRETRAINED_ROOT = Path(__file__).resolve().parent.parent / "data/pretrained"
PRETRAINED_BIN = {
    "vit_clip_b16": _PRETRAINED_ROOT / "clip_b16_laion2b.bin",       # LAION-2B, apache-2.0
    "dinov2_b14": _PRETRAINED_ROOT / "dinov2_b14_lvd142m.bin",        # LVD-142M, apache-2.0
}

# ---- OpenAI CLIP ViT-B/32 视觉塔（2026-11-06）--------------------------------
# 合规性（规则第 1 条）：主数据集是 WIT-400M 公开图文对，属「通用自然图像 /
# 公开文本预训练」，非医学；权重 MIT 许可、非 gated。与 LAION-CLIP 相比只是
# 发布方不同，但本机已缓存完整权重、无需联网（hf-mirror 大文件实测 29KB/s
# 且 429 限流，timm 的 LAION/DINOv2 拉不下来）。
#
# 跨机复现边界：CLIP_B32_BLOB 只在 **pretrained=True（训练首次）** 时读；
# predict.py / cost.py 永远走 build_model(name, False) + load_state_dict(best.pt)，
# 不依赖该文件，只需要 transformers 能构造出同构网络。
CLIP_B32_CFG = dict(
    hidden_size=768, intermediate_size=3072, num_hidden_layers=12,
    num_attention_heads=12, image_size=224, patch_size=32,
    hidden_act="quick_gelu", layer_norm_eps=1e-5,
    attention_dropout=0.0, dropout=0.0, projection_dim=512,
)
CLIP_B32_BLOB = (Path.home() / ".cache/huggingface/hub"
                 / "models--openai--clip-vit-base-patch32/blobs"
                 / "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f")


class CLIPVisionBackbone(nn.Module):
    """CLIP 视觉塔 + 可替换的 10 类头。

    interpolate_pos_encoding=True 让 224 训练的 50 个位置编码插值到本项目
    320 输入（10×10+1=101 个 patch）。实测 2026-11-06：320 前向正常、
    vision 权重 load_state_dict missing_keys=0。
    """

    def __init__(self, pretrained: bool = False):
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModel
        self.v = CLIPVisionModel(CLIPVisionConfig(**CLIP_B32_CFG))
        self.num_features = CLIP_B32_CFG["hidden_size"]
        self.head = nn.Identity()
        if pretrained:
            if not CLIP_B32_BLOB.is_file():
                raise FileNotFoundError(
                    f"CLIP 预训练权重不在本机缓存：{CLIP_B32_BLOB}")
            sd = torch.load(CLIP_B32_BLOB, map_location="cpu", weights_only=True)
            vsd = {k[len("vision_model."):]: v for k, v in sd.items()
                   if k.startswith("vision_model.")}
            r = self.v.load_state_dict(vsd, strict=False)
            if r.missing_keys:
                raise RuntimeError(f"CLIP vision 权重缺 key: {r.missing_keys[:5]}")

    def forward(self, x):
        out = self.v(pixel_values=x, interpolate_pos_encoding=True)
        return self.head(out.pooler_output)

# 权重代号 → torchvision 下载 URL（登记 A2 用）；许可证均为 BSD-3-Clause（非NC✅）
WEIGHTS_URL = {
    "efficientnet_b0": "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth",
    "resnet50": "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
    "convnext_tiny": "https://download.pytorch.org/models/convnext_tiny-983f1562.pth",
    "convnext_small": "https://download.pytorch.org/models/convnext_small-0c510722.pth",
    "convnext_base": "https://download.pytorch.org/models/convnext_base-6075fbad.pth",
    "densenet121": "https://download.pytorch.org/models/densenet121-a639ec97.pth",
    # timm 移植版（HF Hub）：timm/resnetv2_50x1_bit.goog_in21k
    "resnetv2_50x1_bit": "https://huggingface.co/timm/resnetv2_50x1_bit.goog_in21k",
    # 2026-11-06 新增（申报 A2/A3 待补：SHA-256 + 许可证全文 + model card）
    "vit_clip_b16": "https://huggingface.co/timm/vit_base_patch16_clip_224.laion2b",
    "dinov2_b14": "https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m",
}


def build_model(name: str, pretrained: bool, drop_path_rate: float = None):
    """骨干 + 出厂头；10 类头在 replace_head 里替换

    timm 骨干用 num_classes=0 构建：本函数只负责"骨干"，头一律交给
    replace_head 建，这样训练/推理两边的 key 名与形状必然一致。

    drop_path_rate：随机深度（stochastic depth）的**最大** stage 概率。
      None = 用框架默认（torchvision convnext_tiny 默认 0.1，逐 stage 0.006→0.1）。
      传值则覆盖。已实测：StochasticDepth 无参数，所以改它不改变 state_dict 的
      key 集合与形状，strict=True 可交叉加载，eval 模式下输出逐位相同 →
      推理端与预测机不需要任何改动（2026-11-08 核对）。
    """
    if name == "clip_b32":
        return CLIPVisionBackbone(pretrained=pretrained)

    if name in TIMM_MODELS:
        try:
            import timm
        except ImportError as e:                      # pragma: no cover
            raise ImportError(
                f"{name} 需要 timm：pip install timm（本项目用 "
                f"E:/python/project/zhoujingzhaopian/.venv）") from e
        kw = {"img_size": VIT_IMG_SIZE} if name in VIT_MODELS else {}
        if drop_path_rate is not None:
            kw["drop_path_rate"] = drop_path_rate

        if pretrained and name in PRETRAINED_BIN:
            # 从本地 bin 加载（不去 HF）。权重是原始分辨率的 pos_embed：
            # CLIP-B/16 (1,197,768)@224 → 320 需 (1,401,768)；
            # DINOv2-B/14 (1,1370,768)@518 → 320 需 (1,485,768)。
            # 插值放在**权重侧**而不是让 timm 在 forward 里动态插值，是为了让
            # 训练侧 ckpt 与推理侧 build_model(name, False) 的 state_dict 完全同形，
            # 从而 strict=True 可加载、评测机不必带这两个 bin。
            model = timm.create_model(TIMM_MODELS[name], pretrained=False,
                                      num_classes=0, **kw)
            sd = torch.load(PRETRAINED_BIN[name], map_location="cpu",
                            weights_only=True)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
            from timm.layers import resample_abs_pos_embed
            sd["pos_embed"] = resample_abs_pos_embed(
                sd["pos_embed"], new_size=list(model.patch_embed.grid_size),
                num_prefix_tokens=1)
            model.load_state_dict(sd, strict=True)
            return model

        # 其余 timm 骨干（BiT）仍走 HF 首次下载；国内需 HF_ENDPOINT=hf-mirror
        return timm.create_model(TIMM_MODELS[name], pretrained=pretrained,
                                 num_classes=0, **kw)

    # torchvision 的 ConvNeXt 接受 stochastic_depth_prob（默认 0.1）；
    # EfficientNet/ResNet 不接受，所以只在 convnext 分支展开这个 kw。
    _dpk = {} if drop_path_rate is None else {"stochastic_depth_prob": drop_path_rate}

    if name == "efficientnet_b0":
        m = efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
    elif name == "resnet50":
        m = resnet50(weights="IMAGENET1K_V2" if pretrained else None)
    elif name == "convnext_tiny":
        m = convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None, **_dpk)
    elif name == "convnext_small":
        m = convnext_small(weights="IMAGENET1K_V1" if pretrained else None, **_dpk)
    elif name == "convnext_base":
        m = convnext_base(weights="IMAGENET1K_V1" if pretrained else None, **_dpk)
    elif name == "densenet121":
        m = densenet121(weights="IMAGENET1K_V1" if pretrained else None)
    else:
        raise ValueError(name)
    return m


def replace_head(model, name, dropout: float = 0.2):
    """替换 10 类头。dropout 只影响训练，无参数，故推理侧用任意值都能加载同一个
    state_dict —— predict.py / cost.py 保持默认调用即可。

    ⚠️ 各骨干的分类器结构不一样，不能一律取 classifier[1]：
        efficientnet_b0 : Sequential(Dropout, Linear)          → [1] 是 Linear
        convnext_tiny   : Sequential(LayerNorm2d, Flatten, Linear) → [1] 是 Flatten
        densenet121     : Linear（单层，不能 enumerate）        → 整体替换
        resnetv2_50x1_bit : timm ClassifierHead(global_pool, drop, fc)，
                            fc 是 **Conv2d(2048, N, 1x1)** 而不是 Linear
                            → 交给 timm 的 reset_classifier，别自己拼
    原先硬编码 [1] 导致 convnext_tiny 直接 AttributeError，现改为定位最后一个 Linear。
    """
    if name == "clip_b32":
        model.head = nn.Sequential(nn.Dropout(dropout),
                                   nn.Linear(model.num_features, NUM_CLASSES))
        return model

    if name in TIMM_MODELS:
        if name in VIT_MODELS:
            # timm ViT（CLIP / DINOv2）：head 是 Linear(768,10)，dropout 挂在
            # **head_drop**（不是 BiT 的 head.drop）。实测 2026-11-06：
            # reset_classifier(..., global_pool="token") 后 head_drop 仍是 Dropout，
            # 320 输入前向正常，pos_embed 由 timm 动态插值。
            model.reset_classifier(NUM_CLASSES, global_pool="token")
            model.head_drop = nn.Dropout(dropout)
            return model
        # reset_classifier 会把 head.fc 换成 Conv2d(in, NUM_CLASSES, 1)，key 仍是
        # head.fc.weight/bias —— 训练与推理两边同名同形。dropout 挂在 head.drop，
        # 位于 avgpool 之后、fc 之前，与 convnext 的 (Dropout, Linear) 语义等价。
        model.reset_classifier(NUM_CLASSES, global_pool="avg")
        model.head.drop = nn.Dropout(dropout)
        return model

    if name == "resnet50":
        model.fc = nn.Sequential(nn.Dropout(dropout),
                                 nn.Linear(model.fc.in_features, NUM_CLASSES))
        return model

    if name in ("efficientnet_b0", "densenet121"):
        # ⚠️ efficientnet_b0 必须保持"整体替换 classifier"的写法：v0/v1/v2 的权重是以
        # classifier.1.weight 这组 key 存的，改成原地替换会变成 classifier.1.1.weight
        # 导致已有 ckpt 全部加载失败。
        # densenet121 的 classifier 本身就是单层 Linear，也只能整体替换。
        in_f = model.classifier.in_features if name == "densenet121" \
            else model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout),
                                         nn.Linear(in_f, NUM_CLASSES))
        return model

    # convnext_tiny: Sequential(LayerNorm2d, Flatten, Linear)，只替换最后一层 Linear
    seq = model.classifier
    idx = max((i for i, m in enumerate(seq) if isinstance(m, nn.Linear)), default=None)
    if idx is None:
        raise ValueError(f"{name} 的 classifier 里找不到 Linear，结构变了？")
    seq[idx] = nn.Sequential(nn.Dropout(dropout),
                             nn.Linear(seq[idx].in_features, NUM_CLASSES))
    return model


# ======================= 体位条件化（FiLM） =======================
#
# 动机（2026-10-29 数据）：valid 上 AP 组 Study-AUC 0.7446、PA 组 0.8731，差 0.13；
# 而 test 的主导体位里 AP 占 62.6% —— 模型最弱的体位恰好是测试集的主位。
# 12 个模型（换骨干/损失/分辨率/EMA/soup/清洗）在 AP 组全部落在 0.719–0.745，
# 跨度仅 0.025，说明这不是容量或正则问题，而是"判据随投照体位漂移"：
# AP 是床旁仰卧片，心影因放大而普遍增大、肺底因膈肌抬高而模糊，
# 模型若不知道"这是 AP"，就会把正常的心影放大判成心影增大。
#
# 做法：把体位编码成 embedding，经线性层出 (γ, β) 做 FiLM 调制：
#       h' = h * (1 + γ(vp)) + β(vp)
# 为什么作用在 LayerNorm **之后**：LayerNorm 对整体缩放/平移不变（分子分母同时变），
# 放在它前面会被归一化抵消掉，等于没加。
# 为什么 γ/β 零初始化：初始化时 h' ≡ h，即**模型起点与不加体位时逐位相同**。
# 这样 ① 从 v7 权重热启动时起点就是 v7 本身，收益/损失可直接归因于条件化；
# ② 不会因为新参数随机初始化在早期破坏预训练特征。
class _GradReverse(torch.autograd.Function):
    """梯度反转层（Ganin & Lempitsky 2015）：前向恒等，反向乘 −coef。

    用途见 add_view_cond 的 adv 参数：把「体位预测头」的梯度反号回传到特征，
    迫使特征「看得出来病、但看不出体位」——即投影去偏置。
    参考文献：Pereira et al., MIDL 2023（PMLR v227）——他们实测基线模型
    **未训练过也能把投影分到 AUC 99.28**，加 label-conditional 梯度反转后降到 61.18。
    """

    @staticmethod
    def forward(ctx, x, coef):
        ctx.coef = float(coef)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.coef * g, None


class ViewCondNet(nn.Module):
    """给 convnext 系骨干加体位 FiLM 条件 + 可选体位辅助分类头。

    参数名刻意**保持与原模型一致**（features / avgpool / classifier），
    因此旧 ckpt（v2/v7/...）可以不改名直接 strict=False 载入。
    只支持 convnext 家族：它们的 forward 是 features→avgpool→classifier，
    结构清晰可拆；其他骨干一旦被误用会直接报错，不会静默走错路径。
    """

    def __init__(self, base, n_view: int = 5, emb: int = 64, aux_view: bool = False,
                 n_aux: int = None, adv: float = 0.0):
        super().__init__()
        if not hasattr(base, "features") or not hasattr(base, "avgpool"):
            raise NotImplementedError(
                f"体位条件化目前只实现 convnext 家族，收到 {type(base).__name__}")
        self.features = base.features
        self.avgpool = base.avgpool
        self.classifier = base.classifier        # Sequential(LayerNorm2d, Flatten, head)

        dim = self.classifier[0].normalized_shape[0]
        self.view_emb = nn.Embedding(n_view, emb)
        self.view_film = nn.Linear(emb, 2 * dim)
        nn.init.zeros_(self.view_film.weight)    # 恒等起点：见上方说明
        nn.init.zeros_(self.view_film.bias)
        self.aux_view = aux_view
        # n_aux 允许辅助头的类别数与体位编码数不同：T3 的朝向只有 3 类
        self.aux_head = nn.Linear(dim, n_aux or n_view) if aux_view else None
        # adv>0 时把同一个辅助头的梯度反转（对抗去偏置），而不是正向监督
        self.adv = float(adv)

    def forward(self, x, vp=None, return_aux: bool = False):
        h = self.avgpool(self.features(x))       # (B, C, 1, 1)
        aux = None
        if self.aux_head is not None:
            f = h.flatten(1).float()             # fp32：fp16 下 CE 不稳定
            if self.adv > 0:
                f = _GradReverse.apply(f, self.adv)
            aux = self.aux_head(f)
        h = self.classifier[0](h)                # LayerNorm2d（必须在 FiLM 之前）
        if vp is not None:
            g, b = self.view_film(self.view_emb(vp)).chunk(2, dim=1)
            # 用 fp32 做调制再转回：fp16 下 (1+γ) 与 β 相加容易丢精度
            h = (h.float() * (1.0 + g[:, :, None, None])
                 + b[:, :, None, None]).to(h.dtype)
        logits = self.classifier[1:](h)          # Flatten + (Dropout, Linear)
        return (logits, aux) if return_aux else logits


def add_view_cond(model, n_view: int = 5, emb: int = 64, aux_view: bool = False,
                  n_aux: int = None, adv: float = 0.0):
    """把已 replace_head 的骨干包成体位条件化版本（原地替换子模块，参数名不变）

    adv>0 时辅助头改为「对抗」用途：梯度经 _GradReverse 反号，特征被推向
    「看不出体位」。此时 aux_view 只决定是否建头，损失权重由 train.py 的
    AUX_W 给（与正向监督共用同一条 CE 通道）。
    """
    return ViewCondNet(model, n_view=n_view, emb=emb, aux_view=aux_view,
                       n_aux=n_aux, adv=adv)


# ======================= 类别关系层（残差共现） =======================
#
# 动机（2026-11-08）：valid 逐类诊断发现 c8 是唯一「既真弱、又测得准」的类
# （214 正样本，115 个成员全在 0.675~0.731，上限 0.7309，spread/SE = 3.0），
# 而 train 条件共现里 c4=1→c8=1 为 0.499（基线 0.244，2.0×）、c1=1→c8=1 为 0.373
# （11×，c1 基线仅 0.034）—— 半个 c8 的信息挂在别的类上。
# `124` 只在**后处理**端做过全局 α 传播（α=0.2 → −0.004973），没做训练侧建模。
#
# 做法：在 logits 上加一步概率空间的消息传递
#       logits' = logits + sigmoid(logits) @ W.T
# W 是 10×10（100 参数），**零初始化** → 起点与不加关系层逐位相同，
# 因此可以用 v72 权重热启动，收益/损失可直接归因于关系层。
# 为什么加在 logits 上而不是概率上：AUC 只依赖排序，在 logits 空间做线性残差
# 保持"一个 sigmoid 出口"；若在概率上直接加，sigmoid 的单调性会被破坏，
# 各类之间出现交叉，排序自己打自己。
# 为什么用 fp32 算这一步：fp16 下 sigmoid 与 logits 相加容易在 |logit|>8 处丢位。
class RelNet(nn.Module):
    """给已 replace_head 的骨干加类别关系层。参数名保持原样（features/avgpool/
    classifier），额外只有 rel_w 一项，ckpt key 与原模型兼容。"""

    def __init__(self, base, init_scale: float = 0.0):
        super().__init__()
        if not hasattr(base, "features") or not hasattr(base, "avgpool"):
            raise NotImplementedError(
                f"关系层目前只实现 convnext 家族，收到 {type(base).__name__}")
        if hasattr(base, "view_film"):
            raise NotImplementedError(
                "关系层与体位条件化（ViewCondNet）不能叠：ViewCondNet 只搬 "
                "features/avgpool/classifier，会把 rel_w 丢掉。需要时请改 ViewCondNet。")
        self.features = base.features
        self.avgpool = base.avgpool
        self.classifier = base.classifier
        self.rel_w = nn.Parameter(torch.zeros(NUM_CLASSES, NUM_CLASSES))
        if init_scale:
            with torch.no_grad():
                self.rel_w.add_(torch.randn_like(self.rel_w) * init_scale)

    def forward(self, x):
        logits = self.classifier(self.avgpool(self.features(x)))
        p = torch.sigmoid(logits.float())              # (B,10) fp32
        logits = logits + (p @ self.rel_w.T).to(logits.dtype)
        return logits


def add_rel_layer(model, init_scale: float = 0.0):
    """把已 replace_head 的骨干包成带类别关系层的版本（参数名不变）"""
    return RelNet(model, init_scale=init_scale)


# ========================= 重建辅助解码器 =========================
#
# 动机（2026-11-08，`136` 的文献调研第 4 条）：
# 在「只读官方 train、不碰 test 任何字段」的合规方法里，唯一报告了两位数增益的
# 是**重建辅助解码器**（DEEPNOID：AP +0.0179 / PA +0.0223）。机制是自监督：
# 让分类头看到的那层特征必须"还留得住解剖结构"，从而抑制模型走"体位捷径"
# —— AP 片的心影放大、肺底模糊是**体位伪影**，模型若只学体位→疾病的捷径，
# 换构成就崩；被要求同时能重建图像的表示，没法把解剖信息全丢掉。
#
# 为什么这条对我们特别对症：
# `135` 已定位瓶颈是 **AP 体位本身**（多图+纯 AP 组 AUC 仅 0.6957，而多图+非AP
# 0.8713），且 117 个成员里**没有 AP 特化成员**（corr(全,AP)=0.918 > corr(全,非AP)=0.873）。
# 体位辅助头/对抗/FiLM/过采样四条路都试过（+0.0039 / 负 / 负 / 负），
# 剩下的就是"不用体位标签、只让特征更解剖化"这条路。
#
# 设计取舍：
#   1) 只用**最后一层**特征（分类头唯一看到的表示）→ 辅助梯度必须落在这里才
#      能约束分类表示。多尺度解码要多接 3 个 tap，显存翻倍而收益未证。
#   2) 重建目标是**1/4 分辨率的灰度图**（320 → 80×80）。全分辨率重建要吃满显存
#      和算力，而 80×80 时一格对应 4×4 原像素，胸片的主要解剖结构（肋间隙、
#      心缘、膈面）尺度远大于此，足够充当"结构保持"的约束。
#   3) 用 interpolate + Conv 而不是固定 stride 的 ConvTranspose：
#      输入尺寸只要是 32 的倍数，输出自动 = H/4，换 384/448 不用改代码。
#   4) 解码器**不参与推理**：forward 不传 return_aux 时不算、不返回，
#      但参数仍在 state_dict 里 → predict.py 必须按 meta 的 rec_weight 重建结构。
class RecNet(nn.Module):
    """给 convnext 系骨干加重建辅助解码器。参数名保持原样（features/avgpool/
    classifier），额外只有 decoder.* 一项，旧 ckpt 可用 strict=False 载入。"""

    def __init__(self, base, channels: int = 128):
        super().__init__()
        if not hasattr(base, "features") or not hasattr(base, "avgpool"):
            raise NotImplementedError(
                f"重建解码器目前只实现 convnext 家族，收到 {type(base).__name__}")
        self.features = base.features
        self.avgpool = base.avgpool
        self.classifier = base.classifier
        dim = self.classifier[0].normalized_shape[0]
        c1, c2, c3 = channels, channels // 2, channels // 4
        self.decoder = nn.Sequential(
            nn.Conv2d(dim, c1, 1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c1, c2, 3, padding=1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c2, c3, 3, padding=1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c3, 16, 3, padding=1), nn.GELU(),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, x, vp=None, return_aux: bool = False):
        fm = self.features(x)
        logits = self.classifier(self.avgpool(fm))
        if not return_aux:
            return logits
        rec = self.decoder(fm)
        th, tw = x.shape[-2] // 4, x.shape[-1] // 4
        if rec.shape[-2] != th or rec.shape[-1] != tw:
            # 输入不是 32 的整数倍时（如 pad 变体）对齐到 H/4×W/4
            rec = nn.functional.interpolate(rec, size=(th, tw), mode="bilinear",
                                            align_corners=False)
        return logits, rec


def add_rec_decoder(model, channels: int = 128):
    """把已 replace_head 的骨干包成带重建辅助解码器的版本"""
    return RecNet(model, channels=channels)


def gray_target(x, size_div: int = 4):
    """把已归一化的输入张量算成 1/size_div 分辨率的灰度目标图。

    归一化是逐通道仿射，灰度化是这三通道的固定线性组合，两者可合并成一个
    等效线性组合（常数项恰好抵消），所以直接对**归一化后**的张量做加权和，
    不需要先去归一化：
        gray_norm = (0.0685·x0 + 0.1315·x1 + 0.0257·x2) / 0.1507
    系数来源：0.299/0.587/0.114 与 IMAGENET_MEAN/STD 相乘。
    目标图的意义只是"结构约束"，整体尺度/偏移可被解码器的线性层吸收，
    所以这里的归一化常数是否正确只影响收敛速度，不影响结论。
    """
    w = torch.tensor([0.0685, 0.1315, 0.0257], dtype=x.dtype, device=x.device)
    w = w / 0.1507
    g = (x * w[None, :, None, None]).sum(1, keepdim=True)
    if size_div > 1:
        g = nn.functional.avg_pool2d(g, size_div)
    return g
