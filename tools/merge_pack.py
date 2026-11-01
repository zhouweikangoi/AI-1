"""把 valid 并进训练集：生成 data/pack448all（train = train+valid，valid = train 的留出片）。

为什么做这件事（2026-11-02）
  `16` §五 一直挂着一行「数据量是真瓶颈 / train+valid 全量重训 / +0.005？/ 并入后无干净
  评估集，只能靠 CV」——这是**唯一一条从来没有被执行过的方向**，而且它直接对着 gap：

  · 规则允许（`09` §三「训练集与验证集均可用于训练」）；
  · valid 与 train **不同批次**（`33.1` 实测：同配方在 CV 上 +0.0056、在官方 valid 上
    −0.0063，符号相反，说明官方 valid 的批次特性与 train 不同）；
  · test 与 valid 同属"官方"批次，所以让模型见过 valid 的批次特性，是**唯一一个
    "数据里天生带着 test 相邻分布"** 的机会。这正好是残余 gap −0.0237 的来源侧。

  代价：从此没有干净的评估集。缓解办法——从 **train 里**按 Study 留出 10%，
  作为新 pack 的 `valid.npy`。它只能单调监控、不能当绝对分（它与训练同分布，
  会比官方 valid 虚高），所以**不许拿它的峰值去做选择**，epoch 数按历史定死 6
  （v7/v10/v24/v31/v32 五个 run 的峰值全部落在 ep6–ep7）。

产物
  data/pack448all/train.npy        = pack448/train（去掉留出片）+ pack448/valid 全部
  data/pack448all/train_index.csv
  data/pack448all/valid.npy        = 留出的那 10% train
  data/pack448all/valid_index.csv

  于是 `--pack data/pack448all` 可以直接用**现有训练脚本**，不需要改一行代码。
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["Subject_id", "Study_id", "Predict_class"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data/pack448"))
    ap.add_argument("--dst", default=str(ROOT / "data/pack448all"))
    ap.add_argument("--holdout-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    tr_arr = np.load(src / "train.npy", mmap_mode="r")
    va_arr = np.load(src / "valid.npy", mmap_mode="r")
    tr_idx = pd.read_csv(src / "train_index.csv", encoding="utf-8-sig",
                         keep_default_na=False, dtype=str)
    va_idx = pd.read_csv(src / "valid_index.csv", encoding="utf-8-sig",
                         keep_default_na=False, dtype=str)
    assert len(tr_arr) == len(tr_idx) and len(va_arr) == len(va_idx)

    # 留出按 **Study** 抽，不能按图抽：同 Study 的多张图必须整体进出，
    # 否则监控集会因为"同一次检查的另一张图在训练里"而虚高。
    studies = np.array(list(dict.fromkeys(tr_idx.Study_id)))
    rng = np.random.default_rng(args.seed)
    n_hold = int(round(len(studies) * args.holdout_frac))
    hold = set(rng.choice(studies, n_hold, replace=False).tolist())
    is_hold = tr_idx.Study_id.isin(hold).to_numpy()

    keep_pos = np.where(~is_hold)[0]
    hold_pos = np.where(is_hold)[0]
    n_new = len(keep_pos) + len(va_idx)
    print(f"[源] train {len(tr_arr)} 图 / {len(studies)} Study ｜ valid {len(va_arr)} 图")
    print(f"[留出] {len(hold_pos)} 图 / {len(hold)} Study（{args.holdout_frac:.0%} 的 train Study）")
    print(f"[新] train = {len(keep_pos)} + {len(va_idx)} = {n_new} 图"
          f"（原 {len(tr_arr)}，+{100*(n_new-len(tr_arr))/len(tr_arr):.1f}%）")
    if args.dry_run:
        for name, n in (("train", n_new), ("valid", len(hold_pos))):
            print(f"  {name}.npy 预计 {n}×{tr_arr.shape[1]}×{tr_arr.shape[2]}×"
                  f"{tr_arr.shape[3]} ≈ {n*int(np.prod(tr_arr.shape[1:]))/2**30:.1f} GiB")
        print("dry-run，未写盘")
        return
    if not (tr_arr.shape[1:] == va_arr.shape[1:]):
        raise SystemExit(f"两张数组形状不一致：{tr_arr.shape} vs {va_arr.shape}")

    dst.mkdir(parents=True, exist_ok=True)
    shape = (n_new,) + tr_arr.shape[1:]
    out = np.lib.format.open_memmap(dst / "train.npy", mode="w+",
                                    dtype=tr_arr.dtype, shape=shape)
    CH = 2048                      # 分块拷贝：整段 concatenate 会吃掉 19GB 内存
    i = 0
    for pos in (keep_pos, np.arange(len(va_idx))):
        src_arr = tr_arr if pos is keep_pos else va_arr
        for s in range(0, len(pos), CH):
            chunk = pos[s:s + CH]
            out[i:i + len(chunk)] = src_arr[chunk]
            i += len(chunk)
            if i % (CH * 8) == 0 or i == n_new:
                print(f"  写 {i}/{n_new}", flush=True)
    out.flush()
    del out

    new_idx = pd.concat([tr_idx.iloc[keep_pos], va_idx], ignore_index=True)
    assert len(new_idx) == n_new
    new_idx[COLS].to_csv(dst / "train_index.csv", index=False, encoding="utf-8-sig")

    hv = va_arr[hold_pos] if False else tr_arr[hold_pos]   # 留出片来自 train
    np.save(dst / "valid.npy", np.asarray(hv))
    tr_idx.iloc[hold_pos][COLS].to_csv(dst / "valid_index.csv", index=False,
                                       encoding="utf-8-sig")
    print(f"[写出] {(dst/'train.npy').stat().st_size/2**30:.1f} GiB → {dst}")
    # 自检：随机抽 5 行逐元素比对，防止错位（拷贝错位的后果是"标签随机"，
    # 训练照样跑、分数照样出，属于最难查的静默 bug）
    chk = np.load(dst / "train.npy", mmap_mode="r")
    assert chk.shape == shape, (chk.shape, shape)
    bad = 0
    for r in rng.choice(n_new, 5, replace=False):
        if r < len(keep_pos):
            ok = np.array_equal(np.asarray(chk[r]), np.asarray(tr_arr[keep_pos[r]]))
        else:
            ok = np.array_equal(np.asarray(chk[r]), np.asarray(va_arr[r - len(keep_pos)]))
        bad += (not ok)
    print(f"[自检] 随机 5 行逐元素比对：{'✅ 全部一致' if bad == 0 else f'❌ {bad} 行不一致'}")
    if bad:
        raise SystemExit("拷贝错位，禁止使用")


if __name__ == "__main__":
    main()
