#!/usr/bin/env bash
# queue28_fixres_576_640.sh — 把 v31_384ema_auc 的 FixRes 外推阶梯补到 640
#
# 动机（2026-11-04 11:50，#16 出分 0.7757 之后）
# ----------
# 已有阶梯（单模 valid 859 Study，各自原尺寸解码）：
#   320 = 0.7990 / 384 = 0.8043 / 448 = 0.8050 / 512 = 0.7999
# 单模峰值在 **448**，512 掉 0.0051。
# 但三成员融合 512(0.8123) > 448(0.8121)，官方也 0.7757 > 0.7752。
# 这两个方向矛盾且量级都在噪声内（配对 SE 0.002），**不能据此外推 576 会更好**。
#
# 所以本脚本不预测结论，只补齐数据：576 / 640 两个点。
# 若单模继续下降到 0.79 以下 → 分辨率轴正式判死，不外推。
# 若单模回到 448 水平或以上 → 说明 512 是局部凹陷，融合上界要重算。
#
# 用法
#   bash tools/queue28_fixres_576_640.sh
set -u
cd "$(dirname "$0")/.." || exit 1

if [ -x "E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe" ]; then
  PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
elif command -v python >/dev/null 2>&1; then PY="$(command -v python)"
else echo "!!! 找不到解释器"; exit 1
fi

CKPT="runs/v31_384ema_auc/best.pt"
if [ ! -f "$CKPT" ]; then echo "!!! 缺 $CKPT —— 中止"; exit 1; fi

for S in 576 640; do
  OUT="runs/.cache_valid_pred/fixres_v31_${S}_valid_fp16.npz"
  echo ""
  echo "════════════════════════════════════════════════════"
  echo "  $(date '+%m-%d %H:%M')  FixRes 外推 ${S}px"
  echo "════════════════════════════════════════════════════"
  if [ -f "$OUT" ]; then
    echo "[跳过] $OUT 已存在"; continue
  fi
  "$PY" -u tools/cache_valid_pred.py --tag "fixres_v31_${S}" \
        --ckpt "$CKPT" --sizes "$S" 2>&1 | tee "runs/cache_fixres_${S}.log"
  echo "  → 退出码 ${PIPESTATUS[0]}"
done

echo ""
echo "[汇总] 单模 valid macro（859 Study）"
"$PY" - <<'EOF'
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, 'code')
from metrics import aggregate_study, macro_auc
C = Path('runs/.cache_valid_pred')
for s in [320, 384, 448, 512, 576, 640]:
    f = C / f'fixres_v31_{s}_valid_fp16.npz'
    if not f.exists():
        print(f'  {s:>4}px  (缺)'); continue
    z = np.load(f, allow_pickle=True)
    Y, P = aggregate_study(z['y'], z['p'], z['sid'])
    a, _ = macro_auc(Y, P)
    print(f'  {s:>4}px  macro = {a:.4f}')
EOF

echo ""
echo "════════════════════════════════════════════════════"
echo "  $(date '+%m-%d %H:%M')  queue28 结束"
echo "════════════════════════════════════════════════════"
