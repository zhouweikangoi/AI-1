#!/usr/bin/env bash
# queue39_loss.sh — 换训练目标（--loss auc / focal），最后一个未试过的轴
#
# 为什么是这个（118 之后唯一还站得住的方向）：
#   118 把聚合轴封死（mean 最优，max 差 0.0027），MIL 也判死了。
#   查 train.py 时发现两个**已实现但从未跑过**的训练目标：
#     --loss focal   FocalLoss(gamma)                历史 run 全是 bce
#     --loss auc     BCE + λ·pairwise_auc_loss       RankNet 成对排序
#   全部 20+ 个 run 的 meta 里 loss 字段都是 "bce"。
#
# 为什么理论上比超参扫描更值：
#   评分指标是 macro-AUC —— 一个**纯排序**指标。BCE 优化的是逐元素似然，
#   两者只在"完全校准"时才等价，而多标签 9 类阳性率 5~20% 下远不等价。
#   pairwise_auc_loss 直接优化「正样本打分应高于负样本」，与指标同构。
#   这是唯一"训练目标 = 评分目标"的选项，比调 lr 有依据得多。
#
# 参数说明：
#   λ 默认 1.0（代码里的设计默认）。量级核对：batch16 下 BCE≈0.5，
#   softplus(-d) 在 d≈0 时 0.693，λ=1 时两项同量级，不会单边压死。
#   成对矩阵规模：每类 pos~1-5 × neg~11-15，矩阵 < 100 元素，显存/耗时近零。
#   fp16 已在实现里强制转 fp32（softplus 在 fp16 下会下溢到 0 梯度）。
#
# 配方与 v72 逐项相同，唯一变量是 --loss（否则与 0.8075 的对照不成立）：
#   320 / bs16 / 12ep / lr 2e-4 / wd 1e-3 / dropout 0.15 / warmup 1
#   / pos_weight auto cap 5.0 / ema 0.999 / imagenet norm / select auc
#
# 判据（与 116 同一把尺子）：
#   >=0.8100            -> 兑现，值得第二 seed 确认
#   0.8075~0.8100       -> 打平 v72（0.807530），看融合是否互补
#   <0.8075             -> 该损失无益，关闭
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd -W 2>/dev/null || pwd)"

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="$(command -v python)"

KIND="${1:-auc}"          # auc | focal
SEED="${2:-77}"
LAM="${3:-1.0}"

case "$KIND" in
  auc)   TAG="v95_auc320_s${SEED}";   EXTRA=(--loss auc   --auc-lambda "$LAM") ;;
  focal) TAG="v96_focal320_s${SEED}"; EXTRA=(--loss focal --focal-gamma 2.0) ;;
  *) echo "用法: $0 [auc|focal] [seed] [lambda]"; exit 2 ;;
esac
LOG="$ROOT/runs/queue39_${KIND}_${SEED}_$(date '+%m%d_%H%M').log"

note() { echo "$@" | tee -a "$LOG"; }

note "=== --loss ${KIND} @320  seed=${SEED}  λ=${LAM}  $(date '+%F %T') ==="

for _ in $(seq 1 20); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${USED:-99999}" -lt 2500 ]; then break; fi
  note "[等待] GPU 占 ${USED} MiB，30s 后重试"
  sleep 30
done
note "[GPU] $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"

note ""
note "=== 训练开始 $(date '+%F %T') ==="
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
  --seed "$SEED" \
  --workers 0 \
  --tag "$TAG" \
  "${EXTRA[@]}" >> "$LOG" 2>&1
rc=$?
note ""
note "=== 训练结束 $(date '+%F %T') rc=$rc ==="
[ "$rc" -eq 0 ] || exit "$rc"

"$PY" -u tools/cache_valid_pred.py --tag "$TAG" \
  --ckpt "$ROOT/runs/$TAG/best.pt" --sizes 320 >> "$LOG" 2>&1
note "[评测] cache_valid_pred rc=$?"

# 产物存在性检查（116 §八② 的教训：链尾断掉时训练日志完整、只有 npz 缺失）
NPZ="$ROOT/runs/.cache_valid_pred/${TAG}_valid_fp16.npz"
if [ -f "$NPZ" ]; then
  note "[产物] $NPZ 存在 ($(stat -c%s "$NPZ" 2>/dev/null || echo '?') B)"
else
  note "[产物] !! 缺失 $NPZ —— 判决不可信，需手工补跑 cache_valid_pred"
fi

"$PY" -u tools/kd_eval.py --student "${TAG}_valid_fp16.npz" >> "$LOG" 2>&1
note "[判决] 见上方表格"
note ""
note "=== 结束 $(date '+%F %T') ==="
