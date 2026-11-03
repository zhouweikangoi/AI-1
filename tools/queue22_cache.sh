#!/usr/bin/env bash
# queue21 五个「跑满 12 轮」的新 320 seed → valid 缓存
#
# 目的：v72@320 在缓存口径下是 0.8075（队列表里 meta 口径写 0.8063，两个口径差 0.0012）。
#       要判断「v72 是平台还是 seed 运气」，必须把这 8 个 seed 统一到**同一个口径**再比。
#       融合与候选表用的都是缓存口径，所以这里也只建缓存口径。
#
# 不进池的：v79/v80/v81（被沙箱 safe-delete 打断，分别只跑到 ep8/ep4/ep4，轮数不够）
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
  "$PY" -u tools/cache_valid_pred.py --ckpt "$w" --sizes "$2" --tag "$c" 2>&1 | tail -3
}

run v74_cnxT_320_ema_auc_s35 320 v74_cnxT_320_ema_auc_s35
run v75_cnxT_320_ema_auc_s36 320 v75_cnxT_320_ema_auc_s36
run v76_cnxT_320_ema_auc_s37 320 v76_cnxT_320_ema_auc_s37
run v77_cnxT_320_ema_auc_s38 320 v77_cnxT_320_ema_auc_s38
run v78_cnxT_320_ema_auc_s39 320 v78_cnxT_320_ema_auc_s39

echo ""
echo "══════ $(date '+%H:%M')  缓存生成结束 ══════"
