#!/usr/bin/env bash
# queue34b_kd_restart.sh — 唤醒后重启蒸馏学生训练（跳过软标签等待）
#
# 为什么需要它：`train.py` 只存 `model.state_dict()`，不存 optimizer / scheduler / epoch，
# 所以没有断点续跑。笔记本合盖睡眠会让 CUDA context 失效（唤醒后 device lost），
# 2026-11-05 21:22 因此主动停掉 ep2 之后的训练，本脚本是"回来一条命令重来"的入口。
#
# 与 queue34_kd.sh 的差别：
#   1. 不等软标签（runs/soft_labels_train.npz 已就绪，30344×10，33.7min 产出）
#   2. 日志带时间戳，不覆盖上一轮（上一轮的 ep1/ep2 是配方正常性的证据，要留）
#   3. 起来后先打印 GPU 与软标签校验，便于确认不是"静默用了坏文件"
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd -W 2>/dev/null || pwd)"

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="$(command -v python)"

NPZ="$ROOT/runs/soft_labels_train.npz"
LOG="$ROOT/runs/queue34b_kd_$(date '+%m%d_%H%M').log"

note() { echo "$@" | tee -a "$LOG"; }

note "=== 蒸馏学生重启 $(date '+%F %T') ==="

# 1) 软标签校验：必须存在且形状对。不给"文件在但内容是半截"的机会。
if [ ! -f "$NPZ" ]; then
  note "!!! 缺软标签 $NPZ，先跑 tools/gen_soft_labels.py"; exit 1
fi
note "[软标签] $(ls -lh "$NPZ" | awk '{print $5}')  $NPZ"
"$PY" - <<EOF | tee -a "$LOG"
import numpy as np
z = np.load(r"$NPZ")
p = z["probs"]
print(f"[校验] shape={p.shape} 均值={p.mean():.4f} 范围[{p.min():.4f}, {p.max():.4f}]")
assert p.shape == (30344, 10), f"形状异常 {p.shape}，应为 (30344, 10)"
print("[校验] 通过")
EOF

# 2) 等 GPU 真空闲（唤醒后可能还有别的进程占着）
for _ in $(seq 1 20); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${USED:-99999}" -lt 2500 ]; then break; fi
  note "[等待] GPU 仍占 ${USED} MiB，30s 后重试"
  sleep 30
done
note "[GPU] $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"

# 3) 训练（配方与 queue34 完全一致，不要在这里改，否则与 ep1/ep2 的轨迹不可比）
note ""
note "=== 学生训练开始 $(date '+%F %T') ｜ 448 / 12ep / EMA / seed44 / kd-alpha 0.5 ==="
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

"$PY" -u tools/cache_valid_pred.py --tag v90_kd448_s44 \
  --ckpt "$ROOT/runs/v90_kd448_s44/best.pt" >> "$LOG" 2>&1
note "[评测] cache_valid_pred rc=$?"

"$PY" -u tools/kd_eval.py >> "$LOG" 2>&1
note "[判决] kd_eval 完成，见上方表格"
