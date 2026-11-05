#!/usr/bin/env bash
# queue36_cnxS320.sh — ConvNeXt-Small @320（结构层最后一个方向）
#
# 为什么是这个：
#   114 号把配方层全部封死了（分辨率轴、组合搜索、折集成、融合后处理、TTA、蒸馏，
#   六条全判死）。剩下的只有「换更大骨干」——它治的不是 KD，是单模上限本身。
#
# 体积账（规则第 7 条 500MB，pretrain 不参与推理不计）：
#   S = 49.5M 参数 / 198 MB fp32
#   2S      = 396 MB  ✓
#   1S + 2T = 198 + 222 = 420 MB ✓   <- 若 S 有效，这是最可能采用的形态
#   3S      = 594 MB  ✗
#
# 显存：冒烟实测 5306 / 8188 MiB，2.8GB 余量，bs16@320 安全
#
# 配方与 v72 逐项相同（唯一变量是骨干），否则与 0.8075 的对照不成立：
#   320 / bs16 / 12ep / lr 2e-4 / wd 1e-3 / dropout 0.15 / warmup 1
#   / pos_weight auto cap 5.0 / ema 0.999 / bce / imagenet norm / select auc
#
# 判据：
#   S 单模 >= 0.8120  -> 有戏，1S+2T 融合值得试（本地有望 0.818+，能碰 0.78 线）
#   S 单模 0.808~0.812 -> 略优于 T，融合增益未知，需要第二个 seed 确认
#   S 单模 < 0.8075    -> 大模型在 18.5k Study 上过拟合，方向关闭
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd -W 2>/dev/null || pwd)"

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="$(command -v python)"

SEED="${1:-55}"
TAG="v92_cnxS320_s${SEED}"
LOG="$ROOT/runs/queue36_cnxS_${SEED}_$(date '+%m%d_%H%M').log"

note() { echo "$@" | tee -a "$LOG"; }

note "=== ConvNeXt-Small @320  seed=${SEED}  $(date '+%F %T') ==="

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
  --model convnext_small \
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
  --tag "$TAG" >> "$LOG" 2>&1
rc=$?
note ""
note "=== 训练结束 $(date '+%F %T') rc=$rc ==="
[ "$rc" -eq 0 ] || exit "$rc"

"$PY" -u tools/cache_valid_pred.py --tag "$TAG" \
  --ckpt "$ROOT/runs/$TAG/best.pt" >> "$LOG" 2>&1
note "[评测] cache_valid_pred rc=$?"

# 与三成员融合（复用 kd_eval 的组合逻辑，把 S 当「学生」位看）
"$PY" -u tools/kd_eval.py --student "${TAG}_valid_fp16.npz" >> "$LOG" 2>&1
note "[判决] 见上方表格"
