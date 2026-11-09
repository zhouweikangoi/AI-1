#!/usr/bin/env bash
# chain51：给 384 训练的成员补 @512 推理缓存
#
# 为什么做这件事
# --------------
# #15 → #16 → #17 三发线上单调上升（0.7752 → 0.7757 → 0.7763），
# 而这三发的第二/三成员都是「384 训练 + 448/512 外推推理」。
# 本地分在这条轴上几乎不动（±0.0005），线上却在动 → 这是典型的
# 「本地平、线上有」的轴，也正是 #21 教训的反面（本地 +0.0014 却线上 −0.0018）。
#
# 现在只有 v31_384ema_auc 有 @512 缓存，其余 3 个 384 成员只有 @448。
# 补上 @512 之后，就能在不改动任何结构（3 成员、320+320+512）的前提下，
# 只换「第三成员是谁」，得到结构完全同构、gap 残差独立的新候选。
#
# 关键：这不是「在 valid 上挑成员」。结构固定、成员同构、本地差 <0.002 的
# 候选之间互换，本地排序没有分辨力（#16 与本发同分、#18/#19 本地更高却更低）。
# 目的是拿独立的 gap 观测，而不是选本地最优。
set -u
cd "$(dirname "$0")/.." || exit 1
PY=E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe

one () {  # tag  ckpt
  local tag="$1" ck="$2"
  if [ ! -f "$ck" ]; then echo "[跳过] $tag 缺 $ck"; return; fi
  echo "=================== $tag @512 ==================="
  "$PY" -u tools/cache_valid_pred.py --tag "$tag" --ckpt "$ck" --sizes 512 \
      2>&1 | tail -6
}

one "v40_384ema_s12@512" runs/v40_384ema_s12/best.pt
one "v40_384ema_s21@512" runs/v40_384ema_s21/best.pt
one "v40_384ema_s22@512" runs/v40_384ema_s22/best.pt
one "v31_384ema_s22@512" runs/v31_384ema_s22/best.pt

echo "[chain51] 完成"
