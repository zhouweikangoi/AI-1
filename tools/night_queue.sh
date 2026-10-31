#!/usr/bin/env bash
# 2026-10-31 夜间队列：A 组纯 seed（4 个）+ B 组 Mixup（4 个）
# 配方 = v7 逐字照抄，唯一改动是 --select-by auc（合规口径，原 view 已禁用）
set -u
cd "E:/python/project/人工智能挑战赛" || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"

COMMON="--data-root data/raw/cxr_first --model convnext_tiny --img-size 320 \
--batch-size 16 --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
--pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --pack data/pack320 --select-by auc"

run() {
  tag=$1; shift
  echo "=== START $tag $(date '+%m-%d %H:%M:%S') ==="
  if $PY -u code/train.py $COMMON --tag "$tag" "$@" > "runs/$tag.log" 2>&1; then
    best=$(grep -o '"best_auc": [0-9.]*' "runs/$tag/meta.json" | tail -1)
    echo "=== OK    $tag $(date '+%H:%M:%S')  $best"
  else
    echo "!!! FAIL  $tag --- 尾部日志 ---"
    tail -12 "runs/$tag.log"
    return 1
  fi
}

# A 组：纯 seed，与 v22_v7seed1..3 同配方同口径 → 可逐 seed 配对求 Δ
for s in 4 5 6 7; do run "v22_v7seed$s" --seed "$s" || exit 1; done

# B 组：Mixup（规则第 4 条明确允许；台账第 1151 行标注"从未做过"）
# alpha=0.4：实现里 lam 取 max(lam,1-lam)，0.2 会让平均混入量降到 5%，效应测不出
for s in 42 1 2 3; do run "v29_mixup_s$s" --seed "$s" --mixup 0.4 || exit 1; done

echo "=== 队列完成 $(date '+%m-%d %H:%M:%S') ==="
