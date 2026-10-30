"""把任意 checkpoint 组合的 valid 图级概率缓存成 npz（唯一通路，batch=1，原图）。

为什么需要这个脚本
------------------
`runs/.cache_valid_pred/*_valid_fp16.npz` 原来是用一次性 `python -c` 手工写的，
2026-10-30 发现其中 5 个的字节头是 `Subject_`——被 submission CSV 覆盖了，
直到跑融合评估才暴露（`np.load` 抛 UnpicklingError）。

所以这里把"生成缓存"变成一个正经工具，并且**拒绝往非 npz 路径写**，
从源头上堵掉那次污染。

键与顺序必须与历史缓存一致（`tools/eval_pool.py` 等依赖）：
    p     (n_img, 10) float32   图级 sigmoid 概率
    y     (n_img, 10) float32   图级标签
    sid   (n_img,)    <U..      Study_id
    vp    (n_img,)    int       体位索引（VIEW_POSITIONS 下标）

用法
----
    # 单模型
    python tools/cache_valid_pred.py --tag v23_full_v2 --ckpt runs/v23_full_v2/best.pt

    # 融合（sizes 各自取 meta 里的 img_size，混合分辨率也只解码一次）
    python tools/cache_valid_pred.py --tag v23v10 \
        --ckpt runs/v10_cnxT_384_ema/best.pt,runs/v23_full_v2/best.pt
"""
import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from data import XrayDataset                      # noqa: E402
from predict import load_models, predict_file_ens  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"


def assert_npz_target(path: Path):
    """输出路径必须是 .npz，且已存在时必须是能打开的 npz（不能是 CSV 占坑）。"""
    if path.suffix != ".npz":
        raise SystemExit(f"输出必须以 .npz 结尾，收到 {path}")
    if not path.exists():
        return
    if not zipfile.is_zipfile(path):
        with open(path, "rb") as f:
            head = f.read(8)
        raise SystemExit(
            f"{path} 已存在但不是 npz（字节头 {head!r}）。\n"
            f"这几乎肯定是误传的 submission CSV。先人工确认再删，本工具不覆盖。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="逗号分隔的多个 best.pt")
    ap.add_argument("--tag", required=True, help="缓存文件名前缀")
    ap.add_argument("--data-root", default=str(ROOT / "data/raw/cxr_first"))
    ap.add_argument("--split", default="valid")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    ap.add_argument("--force", action="store_true", help="覆盖已存在的合法 npz")
    ap.add_argument("--sizes", default=None,
                    help="覆盖推理尺寸，例如 '384' 或 '384,320'（按模型顺序对应）。"
                         "不传则用每个 meta.json 里的 img_size。"
                         "⚠️ 只改输入分辨率，不改权重——训练 320 的权重用 384 推理属于 FixRes 外推")
    args = ap.parse_args()

    out = CACHE / f"{args.tag}_{args.split}_fp16.npz"
    CACHE.mkdir(parents=True, exist_ok=True)
    if out.exists() and not args.force:
        print(f"[跳过] {out} 已存在（合法 npz）。要覆盖加 --force")
        return
    assert_npz_target(out)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, sizes, metas, device = load_models(args.ckpt, device, amp=args.amp)
    if args.sizes:
        want = [int(x) for x in str(args.sizes).replace(",", " ").split()]
        if len(want) == 1:
            want = want * len(models)
        if len(want) != len(models):
            raise SystemExit(f"--sizes 给了 {len(want)} 个，但模型有 {len(models)} 个")
        print(f"[覆盖] 推理尺寸 {sizes} → {want}（权重不变，属 FixRes 外推）")
        sizes = want
    print(f"[加载] {len(models)} 个模型  sizes={sizes}")
    for c, s in zip(str(args.ckpt).split(","), sizes):
        print(f"        {s:>4}px  {c.strip()}")

    ds = XrayDataset(args.data_root, split=args.split, size=max(sizes), train=False)
    items = [(ds.img_root / rel, sid, lab) for rel, sid, lab in ds.rows]
    if args.limit:
        items = items[: args.limit]
    n = len(items)
    print(f"[推理] {args.split}: {n} 张图 / {len({s for _, s, _ in items})} Study "
          f"｜ 唯一通路 ｜ precision={'fp16' if args.amp else 'fp32'}")

    p = np.zeros((n, 10), np.float32)
    y = np.zeros((n, 10), np.float32)
    sid = np.empty(n, dtype=object)
    vp = np.zeros(n, np.int64)
    t0 = time.perf_counter()
    for i, (path, s, lab) in enumerate(items):
        p[i] = predict_file_ens(models, device, path, sizes, amp=args.amp)
        y[i] = lab
        sid[i] = s
        vp[i] = ds.vps[i]
        if (i + 1) % 300 == 0 or i + 1 == n:
            el = time.perf_counter() - t0
            print(f"  {i+1}/{n}  {el:.0f}s  ({(i+1)/el:.0f} 张/s)")

    sid = sid.astype(str)
    np.savez_compressed(out, p=p, y=y, sid=sid, vp=vp)
    print(f"[写出] {out}  ({out.stat().st_size/1024:.0f} KB)")

    # 立刻回读校验，避免再出现"写完发现不是 npz"
    z = np.load(out, allow_pickle=True)
    assert {"p", "y", "sid", "vp"} <= set(z.files), f"写出的键不全：{z.files}"
    assert z["p"].shape == (n, 10), z["p"].shape
    print("[回读] 键与形状 OK")


if __name__ == "__main__":
    main()
