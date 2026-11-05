#!/usr/bin/env bash
# queue34_kd.sh — 蒸馏学生训练（A 方案）
#
# 前置：tools/gen_soft_labels.py 已产出 runs/soft_labels_train.npz
#       （教师 = #17 三成员融合 v7@320 + v72@320 + v31@512，走 predict_file_ens 唯一通路）
#
# 学生配方：ConvNeXt-T @448 / 12ep / EMA / seed44 / auc 选点 / KD α=0.5
#   为什么 @448：单模峰值尺寸（v31 在 448 单模 0.8050 vs 384 的 0.8043、512 的 0.7999），
#   且与包里两个 320 成员分辨率错开，多样性最好。
#   为什么 12ep EMA：v72 用 12ep+EMA 在 320 上拿到 0.8075，是当前单模最高，
#   配方直接照抄，只加蒸馏项。
#   为什么 seed44：v70=s31 / v71=s32 / v72=s33 / v73=s34 已用，44 与它们无重叠，
#   也避开 v7 的 42。
#
# 判据（写在 queue35 里）：学生单模 ≥ 0.8075（= 当前最好单模 v72）才值得进池；
# 若单模在 0.800~0.8075，还要看它与现有三成员的融合是否 > 0.8134。
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd -W 2>/dev/null || pwd)"

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="$(command -v python)"

NPZ="$ROOT/runs/soft_labels_train.npz"
GENLOG="$ROOT/runs/gen_soft_1105.log"
LOG="$ROOT/runs/queue34_kd_1105.log"

note() { echo "$@" | tee -a "$LOG"; }

: > "$LOG"
note "=== queue34 蒸馏学生 $(date '+%F %T') ==="

# 1) 等软标签产出。判据用生成日志的收尾行，而不是文件存在——
#    npz 在 np.savez 过程中就会创建，只判存在会读到半截文件。
if [ ! -f "$NPZ" ]; then
  note "[等待] 软标签未就绪，盯 $GENLOG 的 [保存] 行…"
  for _ in $(seq 1 240); do
    if grep -q "^\[保存\]" "$GENLOG" 2>/dev/null; then break; fi
    sleep 15
  done
fi
if ! grep -q "^\[保存\]" "$GENLOG" 2>/dev/null; then
  note "!!! 软标签生成未完成，中止"; exit 1
fi
note "[就绪] $(grep '^\[保存\]' "$GENLOG")"
sleep 10

# 2) 等 GPU 真空闲（防抢显存）
for _ in $(seq 1 20); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${USED:-99999}" -lt 2500 ]; then break; fi
  note "[等待] GPU 仍占 ${USED} MiB，30s 后重试"
  sleep 30
done

# 3) 训练
note ""
note "=== 学生训练开始 $(date '+%F %T') ==="
note "  448 / 12ep / EMA / seed44 / kd-alpha 0.5"
"$PY" -u code/train.py \
  --data-root "$ROOT/data/raw/cxr_first" \
  --model convnext_tiny \
  --img-size 448 \
  --batch-size 16 \
  --epochs 12 \
  --warmup-epochs 1 \
  --lr 2e-4 \
  --weight-decay 1e-3 \
  --dropout 0.15 \
  --pos-weight auto \
  --pos-weight-cap 5.0 \
  --pack "$ROOT/data/pack448" \
  --select-by auc \
  --ema \
  --seed 44 \
  --soft-label "$NPZ" \
  --kd-alpha 0.5 \
  --workers 0 \
  --tag v90_kd448_s44 >> "$LOG" 2>&1
rc=$?
note ""
note "=== 学生训练结束 $(date '+%F %T') rc=$rc ==="
[ "$rc" -eq 0 ] || exit "$rc"

# 4) 单模 valid 评测（缓存 npz，供后续融合）
"$PY" -u tools/cache_valid_pred.py --tag v90_kd448_s44 \
  --ckpt "$ROOT/runs/v90_kd448_s44/best.pt" >> "$LOG" 2>&1
note "[评测] cache_valid_pred rc=$?"
note "[完成] 下一步：bash tools/queue35_kd_eval.sh"
