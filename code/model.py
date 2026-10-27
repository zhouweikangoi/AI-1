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
"""
import torch.nn as nn
from torchvision.models import convnext_tiny, efficientnet_b0, resnet50

from data import NUM_CLASSES

HEADS = {"efficientnet_b0": 1280, "resnet50": 2048, "convnext_tiny": 768}

# 权重代号 → torchvision 下载 URL（登记 A2 用）；许可证均为 BSD-3-Clause（非NC✅）
WEIGHTS_URL = {
    "efficientnet_b0": "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth",
    "resnet50": "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
    "convnext_tiny": "https://download.pytorch.org/models/convnext_tiny-983f1562.pth",
}


def build_model(name: str, pretrained: bool):
    """骨干 + 出厂 ImageNet 头；10 类头在 replace_head 里替换"""
    if name == "efficientnet_b0":
        m = efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
    elif name == "resnet50":
        m = resnet50(weights="IMAGENET1K_V2" if pretrained else None)
    elif name == "convnext_tiny":
        m = convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None)
    else:
        raise ValueError(name)
    return m


def replace_head(model, name):
    out_dim = HEADS[name]
    if name == "resnet50":
        model.fc = nn.Linear(out_dim, NUM_CLASSES)
    else:
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_f, NUM_CLASSES))
    return model
