"""pack_pkg.py — 把材料包目录打成 zip（替代不可用的 zip 命令）

用法：
    python tools/pack_pkg.py "打包/周伟康_最终提交材料"
    python tools/pack_pkg.py "打包/周伟康_最终提交材料" --nested   # 额外套一层同名目录

默认 **根层直放**（不加外层目录），对齐官方《规则》附录 A 示例树：
    code/  model/  pretrain_model/  licenses/  cost.py  submission.csv  README.md  xxx.xlsx

要点：
  1. 默认不加顶层目录；确需套壳时用 --nested
  2. 文件按相对路径字典序写入，重打结果可复现（同样的输入 → 同样的条目顺序）
  3. 权重为已压缩的 .pt，用 deflate level 6 即可，再高只烧 CPU
  4. 打完自动做 CRC 校验、打印体积与 1.5 GB 判定、以及关键文件的 sha256
"""
import sys
import os
import hashlib
import zipfile
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith("--")]
nested = "--nested" in sys.argv
src = Path(args[0] if args else "打包/周伟康_最终提交材料").resolve()
if not src.is_dir():
    sys.exit(f"!!! 不是目录：{src}")

dst = src.parent / (src.name + ".zip")
if dst.exists():
    dst.unlink()

prefix = (src.name + "/") if nested else ""
files = sorted(
    (p for p in src.rglob("*") if p.is_file()),
    key=lambda p: p.relative_to(src).as_posix(),
)
total = 0
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for f in files:
        z.write(f, prefix + f.relative_to(src).as_posix())
        total += f.stat().st_size

size = dst.stat().st_size
print(f"[完成] {dst}")
print(f"[结构] {'带外层目录 ' + src.name + '/' if nested else '根层直放（附录 A 示例树）'}")
print(f"[条目] {len(files)} 个文件 | 原始 {total:,} 字节（{total / 1024 / 1024:.1f} MiB）")
print(f"[压缩] {size:,} 字节（{size / 1024 / 1024:.2f} MiB）")
print(f"[上限] 1.5 GB -> {'合规' if size <= 1.5 * 1024 ** 3 else '★超限'}")
print(f"[sha256] {hashlib.sha256(dst.read_bytes()).hexdigest()}")

with zipfile.ZipFile(dst) as z:
    bad = z.testzip()
    print(f"[CRC] {'全部通过' if bad is None else '★失败：' + bad}")
    print("[关键文件回读]")
    for n in z.namelist():
        if n.endswith((".xlsx", "submission.csv", "README.md", "cost.py", "requirements.txt")):
            data = z.read(n)
            print(f"  {n:<48} {len(data):>9,} B  {hashlib.sha256(data).hexdigest()[:16]}")
