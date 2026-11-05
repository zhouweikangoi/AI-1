#!/usr/bin/env bash
# verify_pkg_bitwise.sh — 材料包逐位重建（换成员后必跑，03 号红线）
#
# 方法：把包内 code/ 复制到隔离目录，从隔离目录运行 predict.py，
#       权重指向包内 model/，全量跑 test，再与包内 submission.csv 逐位比对。
#
# 为什么要隔离：确保重建只依赖包内文件，不偷偷用到仓库 code/ 或仓库权重。
#
# 用法
#   bash tools/verify_pkg_bitwise.sh "打包/重邮317_最终提交材料"
set -u
cd "$(dirname "$0")/.." || exit 1
# Git Bash 的 pwd 给 /e/... 形态，Python 会当相对路径。统一用 Windows 形态绝对路径。
ROOT="$(pwd -W 2>/dev/null || pwd)"

PKG="${1:-打包/重邮317_最终提交材料}"
[ -d "$PKG/code" ] || { echo "!!! 找不到 $PKG/code"; exit 1; }
PKGABS="$(cd "$PKG" && { pwd -W 2>/dev/null || pwd; })"

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="$(command -v python)"

# 尺寸必须取自包内 README（申报口径），不从仓库猜
SIZES=$(grep -oE -- '--sizes "[0-9,]+"' "$PKGABS/README.md" | head -1 | grep -oE '[0-9,]+')
[ -n "$SIZES" ] || { echo "!!! 无法从包内 README 解析 --sizes"; exit 1; }

# 第三成员目录名也从 README 的 ckpt 行取，避免硬编码错
CKLINE=$(grep -oE -- '--ckpt "model/[^"]+"' "$PKGABS/README.md" | head -1 | sed 's/--ckpt "//; s/"$//')
[ -n "$CKLINE" ] || { echo "!!! 无法从包内 README 解析 --ckpt"; exit 1; }
CKPTS=""
IFS=',' read -ra ARR <<< "$CKLINE"
for c in "${ARR[@]}"; do
  [ -f "$PKGABS/$c" ] || { echo "!!! 缺权重 $PKGABS/$c"; exit 1; }
  CKPTS="${CKPTS}${CKPTS:+,}$PKGABS/$c"
done

echo "[包]     $PKGABS"
echo "[尺寸]   $SIZES   （取自包内 README）"
echo "[权重]   $CKPTS"
echo "[比对]   包内 submission.csv"

ISO="runs/_verify_iso"
rm -rf "$ISO"; mkdir -p "$ISO"
cp -r "$PKGABS/code/." "$ISO/"

cd "$ISO" || exit 1
t0=$(date +%s)
"$PY" -u predict.py \
  --ckpt "$CKPTS" \
  --sizes "$SIZES" \
  --data-root "$ROOT/data/raw/cxr_first" \
  --split test \
  --out "$ROOT/runs/_verify_repro.csv" \
  --amp
rc=$?
t1=$(date +%s)
cd "$ROOT" || exit 1
echo "[推理] 退出码 $rc，耗时 $((t1-t0)) s"
[ "$rc" -eq 0 ] || { echo "!!! 重建失败"; exit 1; }

"$PY" - <<EOF
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd

ref = Path(r"$PKGABS/submission.csv")
new = Path(r"$ROOT/runs/_verify_repro.csv")
if not new.exists():
    sys.exit("!!! 未产出重建文件")

def load(p):
    d = pd.read_csv(p, encoding="utf-8-sig", dtype={"Subject_id": str, "Study_id": str})
    return d

a, b = load(ref), load(new)
print(f"[形状] 包内 {a.shape}  重建 {b.shape}")
assert a.shape == b.shape, "形状不一致"

key = ["Study_id", "Predict_class"]
a = a.sort_values(key).reset_index(drop=True)
b = b.sort_values(key).reset_index(drop=True)
assert (a[key].values == b[key].values).all(), "键未对齐"

d = np.abs(a["Probability"].values.astype(np.float64) - b["Probability"].values.astype(np.float64))
n_over = int((d > 1e-3).sum())
bit_same = int((a["Probability"].values == b["Probability"].values).sum())
print(f"[差异] max|Δp| = {d.max():.3e}")
print(f"[差异] 超容差 1e-3 的格子 = {n_over}")
print(f"[逐位] 完全相同 = {bit_same} / {len(d)} ({100.0*bit_same/len(d):.2f}%)")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

sa, sb = sha(ref), sha(new)
print(f"[SHA] 包内 {sa[:16]}  重建 {sb[:16]}")
print(f"[大小] 包内 {ref.stat().st_size}  重建 {new.stat().st_size}")
ok = (n_over == 0) and d.max() == 0.0
print("")
print("[结论] " + ("★ 逐位重建通过（字节级一致）" if ok else
      "△ 容差内一致但非逐位（max|Δp|>0）" if n_over == 0 else
      "!!! 不一致，包不可交付"))
sys.exit(0 if n_over == 0 else 1)
EOF
