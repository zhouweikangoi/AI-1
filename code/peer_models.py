"""Reviewed AI-1 architectures and fixed preprocessing, without remote imports."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import convnext_tiny, efficientnet_b0

MEAN = torch.tensor((.485, .456, .406)).reshape(3, 1, 1)
STD = torch.tensor((.229, .224, .225)).reshape(3, 1, 1)

# EVA-02 was trained with CLIP statistics and a bicubic resize; mixing it with
# the ConvNeXt branch's ImageNet statistics silently changes its input spectrum.
EVA_NAME = "eva02_small_patch14_336.mim_in22k_ft_in1k"
EVA_MEAN = torch.tensor((.48145466, .4578275, .40821073)).reshape(3, 1, 1)
EVA_STD = torch.tensor((.26862954, .26130258, .27577711)).reshape(3, 1, 1)


def load_peer(path, architecture="convnext_tiny", half=True):
    if architecture == "convnext_tiny":
        model = convnext_tiny(weights=None)
        model.classifier[2] = nn.Sequential(nn.Dropout(.15), nn.Linear(768, 10))
    elif architecture.startswith("eva02"):
        import timm
        model = timm.create_model(EVA_NAME, pretrained=False, num_classes=10,
                                  drop_rate=0.1, drop_path_rate=0.0)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model = model.cuda().eval()
        if half:
            model = model.half().to(memory_format=torch.channels_last)
        return model
    elif architecture == "efficientnet_b0":
        model = efficientnet_b0(weights=None)
        model.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(1280, 10))
    else:
        raise ValueError(architecture)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model = model.cuda().eval()
    if half:
        model = model.half().to(memory_format=torch.channels_last)
    return model


def peer_input(gray, size, half=True, clip=False):
    if gray.shape != (size, size):
        interp = cv2.INTER_CUBIC if clip else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (size, size), interpolation=interp)
    x = torch.from_numpy(np.ascontiguousarray(gray)).unsqueeze(0).repeat(3, 1, 1)
    mean, std = (EVA_MEAN, EVA_STD) if clip else (MEAN, STD)
    x = x.float().div_(255).sub_(mean).div_(std).unsqueeze(0).cuda()
    return x.half().to(memory_format=torch.channels_last) if half else x


def decode_gray(path, target):
    # Same JPEG reduction criterion as AI-1 and the current pipeline. Derive
    # both model inputs from the raw reduced image, before any square resize.
    from PIL import Image
    with Image.open(path) as im:
        side = min(im.size)
    flag = cv2.IMREAD_GRAYSCALE
    for factor, candidate in ((8, cv2.IMREAD_REDUCED_GRAYSCALE_8),
                              (4, cv2.IMREAD_REDUCED_GRAYSCALE_4),
                              (2, cv2.IMREAD_REDUCED_GRAYSCALE_2)):
        if side / factor >= target:
            flag = candidate
            break
    a = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flag)
    if a is None:
        raise RuntimeError(f"Cannot decode {path}")
    return a


def decode_gray_many(path, targets):
    """One file read; reuse decoded pixels only when JPEG reduction flags match.

    A 640 branch and a 320 branch often need different DCT reduction factors.
    Resizing the 640 decode into the 320 branch changes its predictions. Keep
    each model's own decoder scale instead of silently changing the input.
    """
    from io import BytesIO
    from PIL import Image
    encoded = np.fromfile(str(path), dtype=np.uint8)
    with Image.open(BytesIO(encoded)) as im:
        side = min(im.size)
    decoded, out = {}, {}
    for target in set(targets):
        flag = cv2.IMREAD_GRAYSCALE
        for factor, candidate in ((8, cv2.IMREAD_REDUCED_GRAYSCALE_8),
                                  (4, cv2.IMREAD_REDUCED_GRAYSCALE_4),
                                  (2, cv2.IMREAD_REDUCED_GRAYSCALE_2)):
            if side / factor >= target:
                flag = candidate
                break
        if flag not in decoded:
            decoded[flag] = cv2.imdecode(encoded, flag)
            if decoded[flag] is None:
                raise RuntimeError(f"Cannot decode {path}")
        out[target] = decoded[flag]
    return out


@torch.inference_mode()
def peer_forward(model, gray, size=384, half=True, features=False, clip=False):
    x = peer_input(gray, size, half=half, clip=clip)
    if clip:  # ViT branch: no stage-2 tap, no readout
        return model(x).float().sigmoid().cpu().numpy()[0]
    with torch.amp.autocast("cuda", enabled=not half):
        if not features:
            return model(x).float().sigmoid().cpu().numpy()[0]
        tap = {}
        hook = model.features[5].register_forward_hook(lambda _, __, v: tap.update(s2=v))
        try:
            last = model.features(x)
            pooled = model.avgpool(last)
            normalized = model.classifier[0](pooled)
            z = model.classifier[1:](normalized)
            s2 = tap["s2"].float()
            if features == "s2gap":
                descriptor = s2.mean((2, 3)).half().cpu().numpy()[0].astype(np.float64)
                return z.float().sigmoid().cpu().numpy()[0], descriptor
            h, w = s2.shape[-2:]
            regions = torch.stack([s2[:, :, :h//2, :w//2].mean((2, 3)),
                                   s2[:, :, :h//2, w//2:].mean((2, 3)),
                                   s2[:, :, h//2:, :w//2].mean((2, 3)),
                                   s2[:, :, h//2:, w//2:].mean((2, 3))], dim=1)
            desc = torch.cat([pooled.flatten(1).float(), normalized.flatten(1).float(),
                              s2.mean((2, 3)), regions.flatten(1)], dim=1)
            return z.float().sigmoid().cpu().numpy()[0], desc.cpu().numpy()[0]
        finally:
            hook.remove()
