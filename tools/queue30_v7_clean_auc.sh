#!/usr/bin/env bash
# queue30 · v7 配方 + select_by=auc 重训（合规替代品）
#
# 背景：v7_cnxT_320_light/best.pt 是提交三成员之一，其 meta.select_by=view，
# 旧实现用 test.csv 的 Study 级体位构成给 valid AUC 加权来选 checkpoint
# （runs/v7_cnxT_320_light.log 第 2 行有 "[选优] 按 test 体位构成加权"），
# 违反规则第 5 条「不得用于 checkpoint 选择」。
#
# 缓和事实：逐轮表里 auc_study 与 auc_view 的最优轮次都是第 7 轮，
# 两种判据选出同一 checkpoint。所以训练过程本身没有受污染（view 只影响挑轮），
# 用同配方 + select_by=auc 重训，权重应当与 v7 极接近。
#
# 参数逐项抄自 runs/v7_cnxT_320_light/meta.json，唯一改动 select_by: view -> auc。
# 不设 --seed（默认 42）与 --ema（默认 False），与 v7 一致。
#
# 产物：runs/v7_clean_auc/best.pt  →  再跑 cache_valid_pred 评估三成员融合。

set -u
cd "$(dirname "$0")/.." || exit 1

TAG=v7_clean_auc
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"

echo "[queue30] $(date '+%m-%d %H:%M') 启动 $TAG  (v7 配方, select_by=auc)"
echo "[queue30] 预期 10 轮 × ~220s ≈ 40 分钟"

if [ -d "runs/$TAG" ]; then
  echo "[queue30] !!! runs/$TAG 已存在，train.py 不覆盖旧 best.pt，先手动清理"; exit 1
fi
[ -f data/pack320/train.npy ] || { echo "[queue30] !!! 缺 pack320"; exit 1; }

"$PY" code/train.py \
  --tag "$TAG" \
  --model convnext_tiny \
  --img-size 320 \
  --batch-size 16 \
  --epochs 10 \
  --lr 2e-4 \
  --weight-decay 1e-3 \
  --dropout 0.15 \
  --pos-weight auto \
  --pos-weight-cap 5.0 \
  --warmup-epochs 1 \
  --pack data/pack320 \
  --data-root data/raw/cxr_first \
  --select-by auc \
  --workers 0

echo "[queue30] $(date '+%m-%d %H:%M') 训练结束 EXIT=$?"
echo "[queue30] 下一步：python tools/cache_valid_pred.py --tag $TAG --ckpt runs/$TAG/best.pt"
