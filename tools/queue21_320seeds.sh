#!/usr/bin/env bash
# queue21_320seeds.sh — 320 原生 × 8 seed（2026-11-03 05:40 起）
#
# 为什么是 320
# ----------
# queue18 四个 run 跑满 12 轮后出现反直觉结果：
#   v70 @384 = 0.8012   v71 @448 = 0.8051   v72 @320 = 0.8075 ★   v73 @384 = 0.8003
# **320 训练反而最高**，v72 的 0.8075 打破了全仓单模天花板（前最高 v31@448 = 0.8050）。
# v7@320 只有 0.8043，差在配方：v7 是 8 轮 / select_by=view / 无 EMA。
# → 固定 v72 配方（唯一变量 = seed），验证 0.8075 是"配方红利"还是"seed 运气"。
#
# ★ 教训（本次第一版就踩了）
# ----------
# 第一版只传了 --ema/--select-by/--pos-weight-cap，漏掉 COMMON 里的
#   --data-root（默认退回 data/mock → FileNotFoundError: data/mock/valid.csv）
#   --weight-decay 1e-3 / --dropout 0.15 / --pos-weight auto / --ema-decay 0.999
#   --amp-dtype fp16 / --save-last / --workers
# 8 个 run 在 1 分钟内全部失败。**训练脚本的参数必须整块复用 queue18 的 COMMON，
# 不许手抄子集** —— 漏一个正则项就等于换了配方，跑出来的数不可比。
set -u
cd "$(dirname "$0")/.." || exit 1

if [ -n "${PY:-}" ] && [ -x "${PY}" ]; then :
elif [ -x "E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe" ]; then
  PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
elif command -v python >/dev/null 2>&1; then PY="$(command -v python)"
else echo "!!! 找不到解释器"; exit 1
fi
echo "[解释器] $PY"
"$PY" -c "import torch;print('[torch]',torch.__version__, torch.cuda.is_available())" || { echo "[致命] torch 不可用"; exit 1; }

# 与 queue18 逐字相同（不许删项）
COMMON=(--data-root data/raw/cxr_first --weight-decay 1e-3 --dropout 0.15
        --pos-weight auto --pos-weight-cap 5.0
        --select-by auc --ema --ema-decay 0.999
        --amp-dtype fp16 --save-last 3 --workers 0)

LINE=0.8054
SUMMARY="runs/queue21_summary.tsv"
printf "标签\tsize\tbest_auc\t轮数\t过线\n" > "$SUMMARY"

run () {  # $1=tag  $2=seed
  local tag="$1" seed="$2"
  echo ""
  echo "════════════════════════════════════════════════════"
  echo "  $(date '+%m-%d %H:%M')  START  $tag  (seed=$seed)"
  echo "════════════════════════════════════════════════════"
  if [ -f "runs/$tag/best.pt" ]; then echo "[跳过] 已存在 best.pt"; return 0; fi
  if ! "$PY" -u code/train.py "${COMMON[@]}" \
        --model convnext_tiny --img-size 320 --batch-size 16 --epochs 12 --lr 2e-4 \
        --pack data/pack320 --seed "$seed" --tag "$tag" 2>&1; then
    printf "%s\t320\tFAIL\t-\t❌\n" "$tag" >> "$SUMMARY"
    echo "  !!! $tag 训练失败"
    return 1
  fi
  local auc ep
  read -r auc ep < <("$PY" -c "
import json
d=json.load(open(r'runs/$tag/meta.json'))
print('%.4f %d'%(d.get('best_auc') or 0, len(d.get('history',[]))))
")
  local ok="❌"
  if "$PY" -c "import sys;sys.exit(0 if float('$auc')>=$LINE else 1)"; then ok="✅"; fi
  printf "%s\t320\t%s\t%s\t%s\n" "$tag" "$auc" "$ep" "$ok" >> "$SUMMARY"
  echo "  [结果] $tag  best_auc=$auc  ep=$ep  轮数=$ep  $ok"
}

run v74_cnxT_320_ema_auc_s35 35
run v75_cnxT_320_ema_auc_s36 36
run v76_cnxT_320_ema_auc_s37 37
run v77_cnxT_320_ema_auc_s38 38
run v78_cnxT_320_ema_auc_s39 39
run v79_cnxT_320_ema_auc_s40 40
run v80_cnxT_320_ema_auc_s41 41
run v81_cnxT_320_ema_auc_s42 42

echo ""
echo "════════════════════════════════════════════════════"
echo "  $(date '+%m-%d %H:%M')  queue21 全部结束"
echo "════════════════════════════════════════════════════"
column -t -s $'\t' "$SUMMARY"
echo ""
echo "判据：≥0.8075（追平 v72）出现 ≥2 个 = 可复现平台；只有 0~1 个 = seed 运气"
