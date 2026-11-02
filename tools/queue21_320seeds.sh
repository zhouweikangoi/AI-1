#!/usr/bin/env bash
# queue21_320seeds.sh — 320 原生 × 8 seed（2026-11-03 05:35 起）
#
# 为什么是 320
# ----------
# queue18 的四个 run 跑满 12 轮后，出现一个反直觉的结果：
#   v70 @384 = 0.8012   v71 @448 = 0.8051   v72 @320 = 0.8075 ★   v73 @384 = 0.8003
# **320 训练反而最高**，而且 v72 的 0.8075 打破了全仓单模天花板（前最高 v31@448 = 0.8050）。
#
# v7@320 只有 0.8043，差在配方：v7 是 8 轮 / select_by=view / 无 12 轮跑满。
# v72 是 12 轮 / select_by=auc / EMA / cap 5.0 —— 变量是「轮数 + 选点口径」，不是尺寸。
#
# 所以：固定 v72 配方（唯一变量 = seed），验证 0.8075 是"配方红利"还是"seed 运气"。
# 若 8 个 seed 里有 ≥2 个过 0.807，说明这是可复现的平台，不是抽中一次。
#
# 每个 46 分钟（227s/轮 × 12），8 个约 6.1 小时 → 11:45 左右收尾。
set -u
cd "$(dirname "$0")/.." || exit 1

if [ -n "${PY:-}" ] && [ -x "${PY}" ]; then :
elif [ -x "E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe" ]; then
  PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
elif command -v python >/dev/null 2>&1; then PY="$(command -v python)"
else echo "!!! 找不到解释器"; exit 1
fi
echo "[解释器] $PY"

LINE=0.8054   # 进融合池的线（v7 基线）
HIT=0
SUMMARY="runs/queue21_summary.tsv"
printf "标签\tsize\tbest_auc\t轮数\t过线\n" > "$SUMMARY"

run () {  # $1=seed
  local tag="v$1_cnxT_320_ema_auc_s$2"
  echo ""
  echo "════════════════════════════════════════════════════"
  echo "  $(date '+%m-%d %H:%M')  START  $tag"
  echo "  --model convnext_tiny --img-size 320 --batch-size 16 --epochs 12 --lr 2e-4 --pack data/pack320 --seed $2"
  echo "════════════════════════════════════════════════════"
  if "$PY" -u code/train.py \
        --model convnext_tiny --img-size 320 --batch-size 16 --epochs 12 --lr 2e-4 \
        --pack data/pack320 --seed "$2" --ema --select-by auc --pos-weight-cap 5.0 \
        --tag "$tag" 2>&1; then
    local r
    r=$("$PY" -c "
import json
d=json.load(open(r'runs/$tag/meta.json'))
print('%.4f\t%d'%(d.get('best_auc') or 0, len(d.get('history',[]))))
")
    local auc ep
    auc=$(echo "$r" | cut -f1); ep=$(echo "$r" | cut -f2)
    local ok="❌"
    "$PY" -c "import sys; sys.exit(0 if float('$auc')>=$LINE else 1)" && { ok="✅"; HIT=$((HIT+1)); }
    printf "%s\t320\t%s\t%s\t%s\n" "$tag" "$auc" "$ep" "$ok" >> "$SUMMARY"
    echo "  [结果] $tag  best_auc=$auc  轮数=$ep  $ok"
  else
    printf "%s\t320\tFAIL\t-\t❌\n" "$tag" >> "$SUMMARY"
    echo "  !!! $tag 训练失败"
  fi
}

# v74..v81 ← seed 35..42（v72 已用 seed 33，v7 用的是 42 但我方 320 配方不同，可重跑对照）
run 74 35
run 75 36
run 76 37
run 77 38
run 78 39
run 79 40
run 80 41
run 81 42

echo ""
echo "════════════════════════════════════════════════════"
echo "  $(date '+%m-%d %H:%M')  queue21 全部结束"
echo "════════════════════════════════════════════════════"
column -t -s $'\t' "$SUMMARY"
echo ""
echo "下一步：过线的跑 cache_valid_pred.py，再 fuse_search.py 看新天花板"
echo "判据：单模 ≥0.8075（追平 v72）才算「配方红利」；≥0.8054 即可进池"
