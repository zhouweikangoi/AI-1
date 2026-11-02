#!/usr/bin/env bash
# 新成员缓存生成（queue18 的 4 个 run）
# 目的：让 fuse_search 自动发现它们，做一次 44+ 成员枚举
#
# 为什么 v72 要额外算 448：它是 320 原生 0.8063（已追平 v31 的 0.8063），
# `51` §4 记录 448 外推通常 +0.0011 —— 若成立就是全仓首个 0.807+ 单模。
set -u
cd "$(dirname "$0")/.." || exit 1

if [ -n "${PY:-}" ] && [ -x "${PY}" ]; then :
elif [ -x "E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe" ]; then
  PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
elif command -v python >/dev/null 2>&1; then PY="$(command -v python)"
else echo "!!! 找不到解释器"; exit 1
fi
echo "[解释器] $PY"

run () {  # $1=权重 tag  $2=推理尺寸  $3=缓存名
  local w="runs/$1/best.pt" c="$3"
  if [ ! -f "$w" ]; then echo "!! 缺 $w，跳过"; return 1; fi
  echo ""
  echo "══════ $(date '+%H:%M')  $c  (权重 $1 @ $2) ══════"
  "$PY" -u tools/cache_valid_pred.py --ckpt "$w" --sizes "$2" --tag "$c" 2>&1 | tail -4
}

# 原生尺寸
run v71_cnxT_448_ema_auc_s32 448 v71_cnxT_448_ema_auc_s32
run v72_cnxT_320_ema_auc_s33 320 v72_cnxT_320_ema_auc_s33
run v73_cnxT_384_ema_auc_s34 384 v73_cnxT_384_ema_auc_s34
run v70_cnxT_384_ema_auc_s31 384 v70_cnxT_384_ema_auc_s31

# 外推：320 → 448（v72 是唯一有望冲 0.807 的）
run v72_cnxT_320_ema_auc_s33 448 "v72_cnxT_320_ema_auc_s33@448"

echo ""
echo "══════ $(date '+%H:%M')  缓存生成结束 ══════"
echo "下一步：$PY tools/fuse_search.py --top 8"
