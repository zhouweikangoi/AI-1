"""pack_pkg.py — 把材料包目录打成 zip（替代不可用的 zip 命令）

用法：
    python tools/pack_pkg.py "打包/重邮317_最终提交材料"

要点：
  1. zip 内含顶层目录名（评委解压后直接得到一个文件夹）
  2. 文件名按 UTF-8 写入并置 flag，Windows 资源管理器 / 7z / unzip 都能正确显示中文
  3. 权重为已压缩的 .pt，用 deflate level 6 即可，再高只烧 CPU
"""
import sys
import os
import zipfile
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else "打包/重邮317_最终提交材料").resolve()
if not src.is_dir():
    sys.exit(f"!!! 不是目录：{src}")

dst = src.parent / (src.name + ".zip")
if dst.exists():
    dst.unlink()

n = 0
total = 0
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for root, dirs, files in os.walk(src):
        dirs.sort()
        for f in sorted(files):
            full = Path(root) / f
            arc = Path(src.name) / full.relative_to(src)
            z.write(full, arc.as_posix())
            n += 1
            total += full.stat().st_size

print(f"[完成] {dst}")
print(f"[条目] {n} 个文件")
print(f"[原始] {total:,} 字节（{total/1024/1024:.1f} MiB）")
print(f"[压缩] {dst.stat().st_size:,} 字节（{dst.stat().st_size/1024/1024:.1f} MiB）")
