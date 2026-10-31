#!/usr/bin/env bash
# 2026-11-01 夜间队列：把 v10 洗成合规版 + 补两个 384+EMA 种子
#
# 为什么跑这个（见 `39` §7）：
#   v10_cnxT_384_ema 是全项目唯一一个"按 test 体位选 checkpoint"的成员
#   （--select-by view 选到 ep5，study 选到 ep6），而它是线上最高分 #03(0.7722) 的一员。
#   ep6 权重没保存，只能重训。本脚本三个 run 全部 --select-by auc（合口径）。
#
# 配方 = v10 的 meta.json 逐字照抄（384 / bs16 / 10ep / lr2e-4 / wd1e-3 / dropout0.15 /
#        pos_weight cap5 / EMA decay0.999 / warmup1 / pack448 / seed 42），
#        唯一改动是 --select-by auc。
#   → run 1 与 v10 的训练轨迹应逐位相同，只是 best.pt 从 ep5 变成 ep6。
set -u
cd "E:/python/project/人工智能挑战赛" || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"

COMMON="--data-root data/raw/cxr_first --model convnext_tiny --img-size 384 \
--batch-size 16 --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
--pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --ema --ema-decay 0.999 \
--pack data/pack448 --select-by auc"

run() {
  tag=$1; shift
  echo "=== START $tag $(date '+%m-%d %H:%M:%S') ==="
  if $PY -u code/train.py $COMMON --tag "$tag" "$@" > "runs/$tag.log" 2>&1; then
    best=$(grep -o '"best_auc": [0-9.]*' "runs/$tag/meta.json" | tail -1)
    ep=$(grep -o '"best_epoch": [0-9]*' "runs/$tag/meta.json" | tail -1)
    echo "=== OK    $tag $(date '+%H:%M:%S')  $best  $ep"
  else
    echo "!!! FAIL  $tag --- 尾部日志 ---"
    tail -12 "runs/$tag.log"
    return 1
  fi
}

# run 1：v10 的合规等价物（seed 42 与 v10 相同 → 轨迹应完全一致，只有选出的 ep 不同）
run "v31_384ema_auc" --seed 42 || exit 1

# run 2/3：同配方另外两个种子，供"全 384+EMA 三模融合"
# 队友 B 在跑 seed 11/12，这边用 21/22 避免重复
for s in 21 22; do run "v31_384ema_s$s" --seed "$s" || exit 1; done

echo "=== 队列完成 $(date '+%m-%d %H:%M:%S') ==="
