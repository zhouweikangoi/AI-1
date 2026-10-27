"""离线实验：TTA × 多模型融合的收益矩阵（不产生提交，只给决策依据）

为什么要单独做这个实验
----------------------
100ms 红线下的组合空间是有限的：解码只做一次（约 20ms），之后每多一次前向
约 +10~15ms。所以真正要回答的是「在剩余预算内，钱花在哪里最值」：
  - TTA（水平翻转）
  - 第 3 个模型
  - 更高分辨率

本脚本一次推理出「每模型 × 每 TTA 变体」的概率并缓存，之后离线暴力组合，
避免反复跑 GPU。缓存可复用。

用法
----
  python tools/exp_tta_fusion.py --ckpts runs/v2_b0_320_reg/best.pt runs/v3_cnxT_320/best.pt \
      --data-root data/raw/cxr_first --split valid
"""
import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from data import NUM_CLASSES, XrayDataset  # noqa: E402
from metrics import aggregate_study, macro_auc  # noqa: E402
from predict import get_val_fast, load_model  # noqa: E402
from xray_io import read_image_sized  # noqa: E402

CACHE = ROOT / "runs" / ".cache_tta"


def build_cache(ckpts, data_root, split, size=None):
    """对每张图，算【每模型 × 每种 TTA】的概率，存 npz"""
    CACHE.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, tags, sizes = [], [], []
    for c in ckpts:
        m, _, ma, _ = load_model(c, device)
        models.append(m)
        tags.append(Path(c).parent.name)
        sizes.append(ma["img_size"])
    if len(set(sizes)) != 1:
        raise SystemExit(f"分辨率不一致 {sizes}，本实验要求同尺寸")
    size = size or sizes[0]

    ds = XrayDataset(data_root, split=split, size=size, train=False)
    items = [(ds.img_root / rel, sid, y) for rel, sid, y in ds.rows]
    vf = get_val_fast(size)
    n, M = len(items), len(models)
    # 变体：0=原图 1=水平翻转
    probs = np.zeros((2, M, n, NUM_CLASSES), np.float32)
    ys = np.zeros((n, NUM_CLASSES), np.float32)
    sids = []
    x = torch.randn(1, 3, size, size, device=device)
    with torch.inference_mode():
        for m in models:
            for _ in range(10):
                m(x)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.inference_mode():
        for i, (path, sid, y) in enumerate(items):
            img = read_image_sized(Path(path), target=size)
            t = vf(img).unsqueeze(0).to(device)
            ys[i] = y
            sids.append(sid)
            for mi, m in enumerate(models):
                with torch.amp.autocast("cuda"):
                    p0 = torch.sigmoid(m(t).float())[0]
                    p1 = torch.sigmoid(m(torch.flip(t, [-1])).float())[0]
                probs[0, mi, i] = p0.cpu().numpy()
                probs[1, mi, i] = p1.cpu().numpy()
            if (i + 1) % 300 == 0:
                el = time.perf_counter() - t0
                print(f"  {i+1}/{n}  {el:.0f}s  ({(i+1)/el:.0f} 张/s)  含 2×{M} 次前向")

    tag = "+".join(tags)
    out = CACHE / f"{split}_{tag}.npz"
    np.savez_compressed(out, probs=probs, ys=ys, sids=np.array(sids), tags=np.array(tags))
    print(f"缓存 → {out}  ({out.stat().st_size/1e6:.1f} MB)")
    return probs, ys, sids, tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--topk", type=int, default=12, help="只打印最好的 N 个组合")
    args = ap.parse_args()

    tags = [Path(c).parent.name for c in args.ckpts]
    cache_file = CACHE / f"{args.split}_{'+'.join(tags)}.npz"
    if cache_file.exists() and not args.no_cache:
        z = np.load(cache_file, allow_pickle=True)
        probs, ys, sids, tags = z["probs"], z["ys"], list(z["sids"]), list(z["tags"])
        print(f"[缓存] {cache_file.name}  形状 {probs.shape}")
    else:
        probs, ys, sids, tags = build_cache(args.ckpts, args.data_root, args.split)

    M = len(tags)
    # Study 级聚合要在「每模型每变体的逐图概率」上做，之后组合才等价于
    # 「先在 Study 内 mean、再在模型/TTA 间加权」——这与逐图先融合后聚合
    # 在数学上可交换（都是线性运算），所以离线组合是准确的。
    stu, y_stu = {}, None
    for k in range(2):
        for mi in range(M):
            ys_stu, ps_stu = aggregate_study(ys, probs[k, mi], sids)
            if y_stu is None:
                y_stu = ys_stu
                stu_sids = list(dict.fromkeys(sids))
            stu[(k, mi)] = ps_stu

    results = []
    for use_tta in (False, True):
        vs = [0, 1] if use_tta else [0]
        for r in range(1, M + 1):
            for combo in itertools.combinations(range(M), r):
                # 该组合下所有 模型×变体 等权平均
                acc = np.zeros_like(stu[(0, 0)])
                for mi in combo:
                    for k in vs:
                        acc += stu[(k, mi)]
                acc /= (len(combo) * len(vs))
                a, _ = macro_auc(y_stu, acc)
                results.append((a, use_tta, [tags[i] for i in combo], len(combo) * len(vs)))

    results.sort(reverse=True, key=lambda t: t[0])
    print(f"\n{'Macro-AUC':>10}  {'TTA':>4}  {'前向次数':>6}  组合")
    for a, tta, names, nf in results[:args.topk]:
        print(f"{a:>10.4f}  {'是' if tta else '否':>4}  {nf:>6}  {'+'.join(names)}")

    # 单模型基线对照
    print("\n单模型（无 TTA 无融合）基线：")
    for mi, t in enumerate(tags):
        a0, _ = macro_auc(y_stu, stu[(0, mi)])
        a1, _ = macro_auc(y_stu, 0.5 * (stu[(0, mi)] + stu[(1, mi)]))
        print(f"  {t:<24} 无TTA {a0:.4f}  +TTA {a1:.4f}  ({a1-a0:+.4f})")


if __name__ == "__main__":
    main()
