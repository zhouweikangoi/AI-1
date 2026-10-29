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
class ViewCondNet(nn.Module):
    """给 convnext 系骨干加体位 FiLM 条件 + 可选体位辅助分类头。

    参数名刻意**保持与原模型一致**（features / avgpool / classifier），
    因此旧 ckpt（v2/v7/...）可以不改名直接 strict=False 载入。
    只支持 convnext 家族：它们的 forward 是 features→avgpool→classifier，
    结构清晰可拆；其他骨干一旦被误用会直接报错，不会静默走错路径。
    """

    def __init__(self, base, n_view: int = 5, emb: int = 64, aux_view: bool = False):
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
        self.aux_head = nn.Linear(dim, n_view) if aux_view else None

    def forward(self, x, vp=None, return_aux: bool = False):
        h = self.avgpool(self.features(x))       # (B, C, 1, 1)
        aux = None
        if self.aux_head is not None:
            aux = self.aux_head(h.flatten(1).float())   # fp32：fp16 下 CE 不稳定
        h = self.classifier[0](h)                # LayerNorm2d（必须在 FiLM 之前）
        if vp is not None:
            g, b = self.view_film(self.view_emb(vp)).chunk(2, dim=1)
            # 用 fp32 做调制再转回：fp16 下 (1+γ) 与 β 相加容易丢精度
            h = (h.float() * (1.0 + g[:, :, None, None])
                 + b[:, :, None, None]).to(h.dtype)
        logits = self.classifier[1:](h)          # Flatten + (Dropout, Linear)
        return (logits, aux) if return_aux else logits


def add_view_cond(model, n_view: int = 5, emb: int = 64, aux_view: bool = False):
    """把已 replace_head 的骨干包成体位条件化版本（原地替换子模块，参数名不变）"""
    return ViewCondNet(model, n_view=n_view, emb=emb, aux_view=aux_view)
