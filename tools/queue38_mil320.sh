#!/usr/bin/env bash
# queue38_mil320.sh — Study 级训练（--study-mil）@320，ConvNeXt-T
#
# 为什么这条不是「又一个调参」：
#   官方标签是 Study 级的（train 18513 个 Study 内标签 100% 一致，已验证）。
#   图级训练把这份标签复制到该 Study 的每一张图上 —— 侧位片上根本看不到的病变
#   也被标成阳性。train 里 40% 的 Study 是多图，这是**结构性的标签噪声**，
#   不是超参问题。Study 级损失把「一个 Study = 一个训练样本」，与评分单位对齐。
#
#   实现已于 2026-10-29 写完（StudyBatchSampler + study_mil_loss），
#   但**从未跑过任何一次训练** —— 所有 Run 的 meta 里都没有 study_mil 字段。
#   这是七个方向判死之后唯一没被验证过的机制。
#
# 关键性质（由代码保证，不是我的判断）：
#   study_mil_loss 的聚合方式与 metrics.aggregate_study 一致（概率算术平均），
#   所以训练目标 == 评分目标，不是它的近似。
#   推理侧不变（still 图级前向 + Study 平均），所以**不改 predict.py / 不改提交通路**。
#
# 配方：与 v72 逐项相同，只加 --study-mil。否则与 0.8075 的对照不成立。
#   320 / 12ep / lr 2e-4 / wd 1e-3 / dropout 0.15 / warmup 1
#   / pos_weight auto cap 5.0 / ema 0.999 / bce / imagenet / select auc
#   --study-batch 16 → 约 26 图/batch
#
# 判据（写死，避免事后调标准）：
#   >= 0.8100  -> 机制兑现，立刻做 5 折确认（单跑不足以定论，SE 0.0015~0.0059）
#   0.8075~0.8100 -> 打平最好单模，看融合是否互补
#   < 0.8075   -> 图级标签复制噪声不是瓶颈，机制方向关闭
#
# 收尾必做：产物存在性检查（116 §八② 的教训：链尾静默失败时日志看起来完全正常）
set -u
ROOT="E:/python/project/人工智能挑战赛"
cd "$ROOT" || exit 1

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
SEED="${1:-66}"
TAG="v94_mil320_s${SEED}"
LOG="$ROOT/runs/queue38_mil_${SEED}_$(date '+%m%d_%H%M').log"

note() { echo "$@" | tee -a "$LOG"; }

note "=== Study-MIL @320  seed=${SEED}  $(date '+%F %T') ==="

for _ in $(seq 1 20); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${USED:-99999}" -lt 2500 ]; then break; fi
  note "[等待] GPU 占 ${USED} MiB，30s 后重试"
  sleep 30
done
note "[GPU] $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
note ""
note "=== 训练开始 $(date '+%F %T') ==="

"$PY" -u "$ROOT/code/train.py" \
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
  --seed "$SEED" \
  --study-mil \
  --study-batch 16 \
  --workers 0 \
  --tag "$TAG" >> "$LOG" 2>&1
RC=$?
note "[训练] rc=$RC"
if [ "$RC" -ne 0 ]; then
  note "!!! 训练失败，不再往下走"
  exit "$RC"
fi

# ---- 收尾：先查产物存在，再评测（116 §八② 的教训）----
if [ ! -f "$ROOT/runs/$TAG/best.pt" ]; then
  note "!!! 训练 rc=0 但 runs/$TAG/best.pt 不存在 —— 静默失败，停在这里"
  exit 2
fi
note "[产物] runs/$TAG/best.pt 存在，$(stat -c%s "$ROOT/runs/$TAG/best.pt" 2>/dev/null || echo '?') 字节"

note "[评测] cache_valid_pred ..."
"$PY" -u "$ROOT/tools/cache_valid_pred.py" --tag "$TAG" \
  --ckpt "$ROOT/runs/$TAG/best.pt" --sizes 320 >> "$LOG" 2>&1
note "[评测] rc=$?"

NPZ="$ROOT/runs/.cache_valid_pred/${TAG}_valid_fp16.npz"
if [ ! -f "$NPZ" ]; then
  note "!!! valid 缓存没生成（$NPZ）—— 补跑：cache_valid_pred --tag $TAG --sizes 320"
else
  note "[判决]"
  "$PY" -u "$ROOT/tools/kd_eval.py" --student "${TAG}_valid_fp16.npz" >> "$LOG" 2>&1
  note "[判决] 见上方表格"
fi
note ""
note "=== 结束 $(date '+%F %T') ==="
