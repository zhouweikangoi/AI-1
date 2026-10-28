"""Model Soup：同架构不同训练配置的权重平均（零推理成本，可能白赚 AUC）。

与融合的区别：融合是**推理时**平均概率（每多一个模型 +10ms）；
soup 是**训练后**平均权重，推理时仍是一个模型，延迟不变。
代价是要求各模型在同一损失盆地附近——所以只对**同架构、同初始化**的模型尝试，
平均后必须重新评估，掉了就丢。

用法：python tools/model_soup.py --out runs/soup_v5v7 --ckpts runs/v5_cnxT_320_ap/best.pt runs/v7_cnxT_320_light/best.pt
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    args = ap.parse_args()
    ws = args.weights or [1.0 / len(args.ckpts)] * len(args.ckpts)
    assert len(ws) == len(args.ckpts)
    s = sum(ws)
    ws = [w / s for w in ws]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    soup = None
    for w, c in zip(ws, args.ckpts):
        sd = torch.load(c, map_location="cpu", weights_only=False)
        if soup is None:
            soup = {k: v.clone().float() * w for k, v in sd.items()}
            ref_keys = set(sd)
        else:
            assert set(sd) == ref_keys, f"{c} 的 key 集合不一致，不能 soup"
            for k in soup:
                soup[k] += sd[k].float() * w
        print(f"[累加] {c}  权重 {w:.3f}")
    soup = {k: v.to(torch.float32) for k, v in soup.items()}
    torch.save(soup, out / "best.pt")
    # meta 沿用最后一个模型（输入尺寸/骨干名必须一致，否则前面已报错）
    src_meta = Path(args.ckpts[-1]).parent / "meta.json"
    meta = json.loads(src_meta.read_text(encoding="utf-8"))
    meta["soup_of"] = [str(c) for c in args.ckpts]
    meta["soup_weights"] = ws
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    print(f"[保存] {out}/best.pt（{len(soup)} 个张量）")


if __name__ == "__main__":
    main()
