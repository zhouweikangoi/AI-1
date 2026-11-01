#!/usr/bin/env bash
# 2026-11-01 19:20 恢复队列2 的最后一个 run（s22）+ 自动收尾
# 15:00 那次跑到 ep1 被手动中断，产物已隔离到 runs/v31_384ema_s22_aborted_ep1/
# 本脚本串行：训练 -> 建缓存 -> 融合核算，不依赖"meta.json 出现"这种假信号
set -u
cd "E:/python/project/人工智能挑战赛" || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
TAG="v31_384ema_s22"

COMMON="--data-root data/raw/cxr_first --model convnext_tiny --img-size 384 \
--batch-size 16 --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
--pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --ema --ema-decay 0.999 \
--pack data/pack448 --select-by auc"

echo "=== START $TAG $(date '+%m-%d %H:%M:%S') ==="
if ! $PY -u code/train.py $COMMON --tag "$TAG" --seed 22 > "runs/$TAG.log" 2>&1; then
  echo "!!! FAIL $TAG --- tail ---"
  tail -12 "runs/$TAG.log"
  exit 1
fi
grep -o '"best_auc": [0-9.]*' "runs/$TAG/meta.json" | tail -1
echo "=== 训练完成 $(date '+%H:%M:%S') ==="

echo "--- cache $TAG $(date '+%H:%M:%S')"
$PY -u tools/cache_valid_pred.py --tag "$TAG" --ckpt "runs/$TAG/best.pt" || { echo "!!! 缓存失败"; exit 1; }

echo "=== 融合核算 $(date '+%H:%M:%S') ==="
$PY -u tools/v31_fusion.py
echo "=== 全部完成 $(date '+%m-%d %H:%M:%S') ==="
