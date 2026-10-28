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
"""
import torch.nn as nn
from torchvision.models import (convnext_base, convnext_small, convnext_tiny,
                                densenet121, efficientnet_b0, resnet50)

from data import NUM_CLASSES

HEADS = {"efficientnet_b0": 1280, "resnet50": 2048, "convnext_tiny": 768,
         "convnext_small": 768, "convnext_base": 1024, "densenet121": 1024}

# 权重代号 → torchvision 下载 URL（登记 A2 用）；许可证均为 BSD-3-Clause（非NC✅）
WEIGHTS_URL = {
    "efficientnet_b0": "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth",
    "resnet50": "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
    "convnext_tiny": "https://download.pytorch.org/models/convnext_tiny-983f1562.pth",
    "convnext_small": "https://download.pytorch.org/models/convnext_small-0c510722.pth",
    "convnext_base": "https://download.pytorch.org/models/convnext_base-6075fbad.pth",
    "densenet121": "https://download.pytorch.org/models/densenet121-a639ec97.pth",
}


def build_model(name: str, pretrained: bool):
    """骨干 + 出厂 ImageNet 头；10 类头在 replace_head 里替换"""
    if name == "efficientnet_b0":
        m = efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
    elif name == "resnet50":
        m = resnet50(weights="IMAGENET1K_V2" if pretrained else None)
    elif name == "convnext_tiny":
        m = convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None)
    elif name == "convnext_small":
        m = convnext_small(weights="IMAGENET1K_V1" if pretrained else None)
    elif name == "convnext_base":
        m = convnext_base(weights="IMAGENET1K_V1" if pretrained else None)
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
    原先硬编码 [1] 导致 convnext_tiny 直接 AttributeError，现改为定位最后一个 Linear。
    """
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
