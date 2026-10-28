"""把 timm 的 ImageNet-22k/12k 预训练权重搬到 torchvision 的 ConvNeXt 结构里。

为什么要搬：提交件只能依赖 torch torchvision（官方复测环境），不能引入 timm。
但 timm 有 torchvision 没有的 **ImageNet-12k/22k 预训练** 权重，迁移到医学影像
通常比 ImageNet-1k 更好。两者 ConvNeXt 结构参数完全相同（tiny 都是 28.59M），
所以可以按**参数顺序**逐张量搬运，再用前向输出比对来证明搬运正确。

校验：同一输入下 timm 模型与 torchvision 模型的输出最大绝对差应 < 1e-5。
不通过就报错，绝不静默产出一个错误的初始化。

用法：
    HF_ENDPOINT=https://hf-mirror.com python tools/convert_timm_init.py \
        --name convnext_tiny.in12k_ft_in1k_384 --arch convnext_tiny \
        --out runs/init/cnxT_in12k_ft_1k_384.pt
"""
import argparse
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="timm 模型名，如 convnext_tiny.in12k_ft_in1k_384")
    ap.add_argument("--arch", required=True, help="torchvision 架构名，如 convnext_tiny")
    ap.add_argument("--size", type=int, default=384, help="校验用输入边长（取预训练尺寸）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import timm
    from model import build_model

    src = timm.create_model(args.name, pretrained=True, num_classes=1000).eval()
    dst = build_model(args.arch, pretrained=False).eval()

    sp = list(src.state_dict().items())
    dp = list(dst.state_dict().items())
    print(f"[timm] {args.name} state_dict {len(sp)} 项 ｜ "
          f"[torchvision] {args.arch} {len(dp)} 项")
    if len(sp) != len(dp):
        raise SystemExit(f"项数不一致（{len(sp)} vs {len(dp)}），不能按顺序搬运")

    copied = 0
    for (kn, vn), (kd, vd) in zip(sp, dp):
        if vn.numel() != vd.numel():
            raise SystemExit(f"元素数不一致：timm {kn}{tuple(vn.shape)} vs "
                             f"tv {kd}{tuple(vd.shape)}（第 {copied} 项）")
        # 唯一差异是层缩放系数的形状：timm 存 (C,)，torchvision 存 (C,1,1)。
        # 语义相同，按元素数 reshape 后拷贝即可（前向校验会证明这一点）。
        vd.copy_(vn.reshape(vd.shape))
        copied += 1
    print(f"[搬运] 成功拷贝 {copied} 个张量")

    # 前向一致性校验：这是搬运正确性的唯一硬证据
    torch.manual_seed(0)
    x = torch.randn(2, 3, args.size, args.size)
    with torch.no_grad():
        a, b = src(x), dst(x)
    diff = (a - b).abs().max().item()
    print(f"[校验] 前向最大绝对差 = {diff:.3e}")
    if diff > 1e-5:
        raise SystemExit(f"前向不一致（{diff:.3e} > 1e-5），搬运有误，终止")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dst.state_dict(), out)
    print(f"[完成] 已写出 {out}（{out.stat().st_size/1e6:.1f} MB）")


if __name__ == "__main__":
    main()
