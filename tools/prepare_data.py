#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""数据集落盘后的第一道工序：不解压先看清结构，再决定怎么解压/怎么对齐。

背景：官方给的 cxr_first.zip 是 55GB 单包，解压前必须知道里面长什么样——
      目录层级、图像命名规则、标注文件在哪、类别列是什么，否则解压 110GB
      之后才发现标签列叫 `Atelectasis` 而不是 `c0`，等于白解。

用法：
    # 1) 只体检，不解压（秒级完成，安全）
    python tools/prepare_data.py --zip data/cxr_first.zip --probe

    # 2) 确认结构后解压到 data/raw（默认跳过已存在文件，可断点续跑）
    python tools/prepare_data.py --zip data/cxr_first.zip --extract --dest data/raw

    # 3) 解压完再做一次真实数据体检（交给 code/inspect_data.py）
    python code/inspect_data.py --root data/raw

⚠️ 中文/GBK 文件名：Windows 打的 zip 常用 GBK 存文件名且不置 UTF-8 标志位，
   zipfile 会按 cp437 解出来变成乱码。本脚本用 _fix_name() 统一修，
   解压时也用修好的名字，避免出现 "ÖÐÎÄ" 之类的目录。
"""
import argparse
import sys
import zipfile
from collections import Counter
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
LABEL_EXT = {".csv", ".xlsx", ".xls", ".txt", ".json"}


def _fix_name(info: zipfile.ZipInfo) -> str:
    """修复 zip 内 GBK 文件名乱码。

    zipfile 在 flag_bits 未设 0x800(UTF-8) 时会用 cp437 解码；
    中文 Windows 打包的 zip 实际是 GBK 字节，需按 cp437 还原字节再按 GBK 解。
    """
    name = info.filename
    if info.flag_bits & 0x800:
        return name
    try:
        raw = name.encode("cp437")
    except UnicodeEncodeError:
        return name
    for enc in ("gbk", "utf-8"):
        try:
            fixed = raw.decode(enc)
            # 解出汉字或纯 ASCII 才算成功，否则继续试下一个编码
            if fixed.isascii() or any("\u4e00" <= ch <= "\u9fff" for ch in fixed):
                return fixed
        except UnicodeDecodeError:
            continue
    return name


def probe(zpath: Path, show: int = 40):
    print("=" * 68)
    print(f"[文件] {zpath}   {zpath.stat().st_size / 1e9:.2f} GB")
    with zipfile.ZipFile(zpath) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        fixed = [(i, _fix_name(i)) for i in infos]
        print(f"[总量] 文件数 {len(infos)} ｜ 未压缩合计 "
              f"{sum(i.file_size for i in infos) / 1e9:.2f} GB")

        # 扩展名分布
        ext = Counter(Path(n).suffix.lower() for _, n in fixed)
        print(f"[类型] {ext.most_common(8)}")

        # 顶层结构
        tops = Counter(n.split("/")[0] for _, n in fixed if "/" in n)
        if tops:
            print("\n[顶层目录]")
            for k, v in tops.most_common(20):
                print(f"   {k:<40} {v:>7} files")
        top_files = [n for _, n in fixed if "/" not in n]
        if top_files:
            print(f"\n[根目录散文件] {len(top_files)} 个，示例: {top_files[:6]}")

        # 目录深度分布：判断是否 images/ 扁平 or 按 Study 分文件夹
        depth = Counter(n.count("/") for _, n in fixed)
        print(f"\n[路径深度] {dict(sorted(depth.items()))}  — "
              f"深度2=split/images/xxx.jpg（扁平）, 深度3=split/id/xxx.jpg（分文件夹）")

        # 标注类文件
        labs = [(i, n) for i, n in fixed if Path(n).suffix.lower() in LABEL_EXT]
        print(f"\n[标注类文件] {len(labs)} 个")
        for _, n in labs[:10]:
            print(f"   {n}")

        # 图像命名样例（决定 study_of() 怎么切）
        imgs = [n for _, n in fixed if Path(n).suffix.lower() in IMG_EXT]
        print(f"\n[图像命名样例] （共 {len(imgs)} 张）")
        for n in imgs[:8]:
            print(f"   {n}")

        # 按 split 统计图像数（对齐官方 18513/859/1414）
        print("\n[按目录统计图像数]")
        split_cnt = Counter()
        for _, n in fixed:
            if Path(n).suffix.lower() not in IMG_EXT:
                continue
            parts = n.split("/")
            key = "/".join(parts[:-1]) if len(parts) > 1 else "(root)"
            # 只按前两层聚合，避免每个 Study 目录一行
            k2 = "/".join(parts[:2]) if len(parts) > 2 else key
            split_cnt[k2] += 1
        for k, v in split_cnt.most_common(30):
            print(f"   {k:<50} {v:>7}")

        print("\n[前若干个条目原样]")
        for _, n in fixed[:show]:
            print(f"   {n}")

    print("=" * 68)
    print("下一步：确认 3 件事再解压——")
    print("  ① 图像命名规则（决定 data.py: study_of() 怎么切 Study_id）")
    print("  ② 标注文件路径与列名（决定 LABEL_COLS）")
    print("  ③ 图像总数是否 18513(train)+859(val)+1414(test) 全齐")


def extract(zpath: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        total = len(infos)
        print(f"[解压] {total} 个文件 → {dest}（已存在的跳过）")
        done = skipped = 0
        for idx, info in enumerate(infos, 1):
            name = _fix_name(info)
            out = dest / name
            if out.exists() and out.stat().st_size == info.file_size:
                skipped += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, out.open("wb") as dst:
                while True:
                    chunk = src.read(1 << 20)   # 1MB
                    if not chunk:
                        break
                    dst.write(chunk)
            done += 1
            if idx % 200 == 0 or idx == total:
                print(f"   {idx}/{total} 已写 {done} 跳过 {skipped}", flush=True)
    print(f"[完成] 解压 {done} 个，跳过 {skipped} 个 → {dest}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--dest", default="data/raw")
    ap.add_argument("--probe", action="store_true", help="只看结构，不解压")
    ap.add_argument("--extract", action="store_true", help="解压（跳过已存在）")
    args = ap.parse_args()

    zpath = Path(args.zip)
    if not zpath.exists():
        sys.exit(f"找不到 {zpath}")
    if args.probe:
        probe(zpath)
    if args.extract:
        extract(zpath, Path(args.dest))
    if not (args.probe or args.extract):
        ap.print_help()


if __name__ == "__main__":
    main()
