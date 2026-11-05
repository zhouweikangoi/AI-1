"""TTA 验证：在 valid 上量化「原图 + 水平翻转」平均的增益与延迟代价。

为什么要做这个
--------------
规则解读第 132 行白纸黑字写着「TTA（翻转/多裁剪多次前向取平均）：允许 ✅」，
但 `code/predict.py` 里连一个 `flip`/`tta` 都搜不到——我们从头到尾一次都没用过它。
这是合规手段里唯一「确定允许 + 完全没做」的一条。

测量设计
--------
同一批权重、同一批图片、同一次遍历里**同时**算 base（单次前向）和 TTA（原图+翻转平均），
两组结果配对到图级。因为模型和数据完全相同、只差推理次数，配对 SE 远小于
`103` 号测出的结构改动 SE（0.0059），真正的增益即使只有 +0.001 也能看出来。

同时记录两者的端到端单图耗时（含解码），用于判断是否触到 100ms 红线：
    ≤100ms      成绩正常认定
    100–150ms   暂不认定，限期优化后复测一次（仅可改实现，不得换权重/改结果）
    >150ms      不予认定

输出
----
    runs/.cache_valid_pred/tta_<tag>_valid_fp16.npz      base（用于自检，应复现历史分数）
    runs/.cache_valid_pred/tta_<tag>_hflip_valid_fp16.npz  TTA 版

用法
----
    python tools/tta_valid.py --tag tta3 --limit 200        # 先小样本试跑
    python tools/tta_valid.py --tag tta3                     # 全量
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from data import XrayDataset, get_val_fast            # noqa: E402
from metrics import aggregate_study, macro_auc       # noqa: E402
from predict import load_models, predict_file_ens    # noqa: E402
from xray_io import read_image_sized                 # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"


@torch.inference_mode()
def predict_tta(models, device, path, sizes, amp=True):
    """与 predict_file_ens 同一条通路，只是多做一次水平翻转前向并平均。

    解码只做一次（翻转在已解码数组上做），所以额外成本只有 GPU 前向，
    不含第二次 JPEG 解码——这决定了 TTA 是否还能待在 100ms 以内。
    """
    smax = max(sizes)
    img = read_image_sized(Path(path), target=smax)
    if img is None:
        raise RuntimeError(f"读不到 {path}")

    views = [img, np.ascontiguousarray(img[:, ::-1])]
    use_amp = amp and device.type == "cuda"
    acc, n = None, 0
    with torch.amp.autocast("cuda", enabled=use_amp):
        for v_img in views:
            for m, s in zip(models, sizes):
                im2 = v_img if s == smax else cv2.resize(
                    v_img, (s, s), interpolation=cv2.INTER_AREA)
                x = get_val_fast(s)(im2).unsqueeze(0).to(device, non_blocking=True)
                p = torch.sigmoid(m(x).float())
                acc = p if acc is None else acc + p
                n += 1
    return (acc / n)[0].cpu().numpy()


def score(p, y, sid):
    Y, P = aggregate_study(y, p, sid)
    return macro_auc(Y, P)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/v7_cnxT_320_light/best.pt,"
                                     "runs/v31_384ema_s22/best.pt,"
                                     "runs/v31_384ema_auc/best.pt")
    ap.add_argument("--tag", default="tta3")
    ap.add_argument("--sizes", default="320,384,512")
    ap.add_argument("--data-root", default=str(ROOT / "data/raw/cxr_first"))
    ap.add_argument("--split", default="valid")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    args = ap.parse_args()

    CACHE.mkdir(parents=True, exist_ok=True)
    out_base = CACHE / f"tta_{args.tag}_valid_fp16.npz"
    out_tta = CACHE / f"tta_{args.tag}_hflip_valid_fp16.npz"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, mm_sizes, metas, device = load_models(args.ckpt, device, amp=args.amp)
    sizes = [int(x) for x in args.sizes.replace(",", " ").split()]
    if len(sizes) != len(models):
        raise SystemExit(f"--sizes 给 {len(sizes)} 个，模型 {len(models)} 个")
    print(f"[加载] {len(models)} 个模型  sizes={sizes}  amp={args.amp}")

    ds = XrayDataset(args.data_root, split=args.split, size=max(sizes), train=False)
    items = [(ds.img_root / rel, sid, lab) for rel, sid, lab in ds.rows]
    if args.limit:
        items = items[: args.limit]
    n = len(items)
    print(f"[推理] {args.split}: {n} 张图 / {len({s for _, s, _ in items})} Study")

    pb = np.zeros((n, 10), np.float32)
    pt = np.zeros((n, 10), np.float32)
    y = np.zeros((n, 10), np.float32)
    sid = np.empty(n, dtype=object)

    tb = tt = 0.0
    t0 = time.perf_counter()
    for i, (path, s, lab) in enumerate(items):
        a = time.perf_counter()
        pb[i] = predict_file_ens(models, device, path, sizes, amp=args.amp)
        b = time.perf_counter()
        pt[i] = predict_tta(models, device, path, sizes, amp=args.amp)
        c = time.perf_counter()
        tb += b - a
        tt += c - b
        y[i] = lab
        sid[i] = s
        if (i + 1) % 200 == 0 or i + 1 == n:
            el = time.perf_counter() - t0
            print(f"  {i+1}/{n}  {el:.0f}s ｜ base {1000*tb/(i+1):.1f}ms "
                  f"｜ tta {1000*tt/(i+1):.1f}ms")
    sid = sid.astype(str)

    np.savez_compressed(out_base, p=pb, y=y, sid=sid)
    np.savez_compressed(out_tta, p=pt, y=y, sid=sid)
    print(f"[写出] {out_base.name} / {out_tta.name}")

    print()
    print("=== 逐成员（在 valid 上）===")
    for k, (name, ck) in enumerate(zip(["m1", "m2", "m3"], args.ckpt.split(","))):
        print(f"  {name}  {Path(ck).parent.name}")

    print()
    print("=== 分数 ===")
    sb, st = score(pb, y, sid), score(pt, y, sid)
    print(f"  三成员融合 base   {sb:.6f}")
    print(f"  三成员融合 +hflip {st:.6f}   Δ = {st - sb:+.6f}")

    # 配对 bootstrap：同一批 Study 重抽，量化 Δ 的不确定性
    rng = np.random.default_rng(42)
    ids, Y, _ = aggregate_study(y, pb, sid)
    _, Pb = aggregate_study(y, pb, sid)
    _, Pt = aggregate_study(y, pt, sid)
    N = 2000
    d = np.empty(N)
    for i in range(N):
        idx = rng.integers(0, len(Y), len(Y))
        d[i] = macro_auc(Y[idx], Pt[idx])[0] - macro_auc(Y[idx], Pb[idx])[0]
    se = d.std(ddof=1)
    print(f"  配对 SE {se:.6f} ｜ 95% CI [{np.percentile(d,2.5):+.6f}, "
          f"{np.percentile(d,97.5):+.6f}] ｜ 正号 {(d>0).mean()*100:.1f}%")

    print()
    print("=== 延迟（含解码，单图串行）===")
    mb, mt = 1000*tb/n, 1000*tt/n
    print(f"  base  {mb:.1f} ms")
    print(f"  tta   {mt:.1f} ms   （×{mt/mb:.2f}）")
    print(f"  100ms 红线：{'✅ 通过' if mt <= 100 else ('⚠️ 进入暂不认定区' if mt <= 150 else '❌ 不予认定')}")


if __name__ == "__main__":
    main()
