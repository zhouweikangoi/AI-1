#!/usr/bin/env bash
# queue35_kd320.sh — 蒸馏学生的第二次尝试：换到 320
#
# 为什么换分辨率（不是改配方救场，是有明确对照才换的）：
#   448 上 v90(EMA+KD) 单模 = 0.8050，与 96 号文档的 v31_auc@448 = 0.8050 **完全相同**。
#   两个独立方法（EMA、蒸馏）叠在一起一分没涨 → 448 这天花板是真的，
#   在 448 上再调任何配方都是往墙上撞。
#
#   而 320 上 v72(仅 EMA，无 KD) = 0.8063(raw)/0.8075(fp16)，是当前最好单模。
#   所以问题变成：KD 在**最优分辨率**上到底有没有值？
#     - 若 320+EMA+KD ≥ 0.809 → KD 有效，进池有望
#     - 若 ≈ 0.8063          → KD 中性，A 方案正式关闭
#     - 若 < 0.804          → KD 有害，同上关闭且记入结论
#
# 配方与 v72 逐项相同（除 seed 与 KD 两项），否则与 0.8063 的对照不成立：
#   img_size 320 / batch 16 / 12ep / lr 2e-4 / wd 1e-3 / dropout 0.15 /
#   warmup 1ep / pos_weight auto cap 5.0 / ema decay 0.999 / bce / imagenet norm
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd -W 2>/dev/null || pwd)"

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="$(command -v python)"

NPZ="$ROOT/runs/soft_labels_train.npz"
LOG="$ROOT/runs/queue35_kd320_$(date '+%m%d_%H%M').log"

note() { echo "$@" | tee -a "$LOG"; }

note "=== 蒸馏学生 320 版 $(date '+%F %T') ==="

if [ ! -f "$NPZ" ]; then
  note "!!! 缺软标签 $NPZ"; exit 1
fi

# GPU 真空闲才启动，避免和别的任务抢显存（历史上踩过静默 OOM）
for _ in $(seq 1 20); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${USED:-99999}" -lt 2500 ]; then break; fi
  note "[等待] GPU 占 ${USED} MiB，30s 后重试"
  sleep 30
done
note "[GPU] $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"

note ""
note "=== 学生训练开始 $(date '+%F %T') ｜ 320 / 12ep / EMA / seed44 / kd-alpha 0.5 ==="
"$PY" -u code/train.py \
  --data-root "$ROOT/data/raw/cxr_first" \
  --model convnext_tiny \
  --img-size 320 \
  --batch-size 16 \
  --epochs 12 \
  --warmup-epochs 1 \
  --lr 2e-4 \
  --weight-decay 1e-3 \
  --dropout 0.15 \
  --pos-weight auto \
  --pos-weight-cap 5.0 \
  --pack "$ROOT/data/pack320" \
  --select-by auc \
  --ema \
  --seed 44 \
  --soft-label "$NPZ" \
  --kd-alpha 0.5 \
  --workers 0 \
  --tag v91_kd320_s44 >> "$LOG" 2>&1
rc=$?
note ""
note "=== 训练结束 $(date '+%F %T') rc=$rc ==="
[ "$rc" -eq 0 ] || exit "$rc"

"$PY" -u tools/cache_valid_pred.py --tag v91_kd320_s44 \
  --ckpt "$ROOT/runs/v91_kd320_s44/best.pt" >> "$LOG" 2>&1
note "[评测] cache_valid_pred rc=$?"

"$PY" -u tools/kd_eval.py --student v91_kd320_s44_valid_fp16.npz >> "$LOG" 2>&1
note "[判决] 见上方表格"
