#!/usr/bin/env bash
# queue23：MIL 的配对实验（11/3 12:20）
#
# 为什么跑这两个：
#   v82_mil_fold0 = 0.8075，但我拿它比的 0.7977 是 oof_fold0（旧配方、10轮、无EMA）。
#   配方不同，这个 +0.0098 里混了配方红利 —— 与队友 80 号批评我的那个错完全同型。
#   所以先补一个"同 config、同 fold0、只少 --study-mil"的基线，才谈得上 MIL 的增量。
#
#   v84 跑 fold1 的 MIL：判 fold0 的增益是 fold0 运气还是 MIL 系统性。
#
# 判据（写死）：
#   v83 vs v82（同 fold0、同 seed、只差 --study-mil）
#       Δ_fold0 = 0.8075 - v83  → 这才是 MIL 的干净增量
#   v84 vs fold1 基线（oof 旧配方 0.7997 只是参考，先看绝对值）
#       Δ_fold1 < 0        → T1 关闭，省下 fold2-4 的 2.2h
#       Δ_fold1 ≥ +0.0050  → 续跑 fold2-4
#
# 全部参数复用 v82 的命令行（整块照抄，不手抄子集 —— 68 号 §8 的教训）

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="python"

# ---- 与 v82 完全一致的一组参数（唯一允许的差异：--fold / --study-mil / --tag）----
COMMON=(
  --data-root data/raw/cxr_first
  --model convnext_tiny
  --img-size 320
  --epochs 10
  --warmup-epochs 1
  --batch-size 16
  --study-batch 16
  --lr 2e-4
  --weight-decay 1e-3
  --dropout 0.15
  --pos-weight auto
  --pos-weight-cap 5.0
  --ema
  --ema-decay 0.999
  --select-by auc
  --amp-dtype fp16
  --pack data/pack320
  --seed 42
)

run () {
  local tag="$1"; shift
  echo ""
  echo "════════════════════════════════════════════════════"
  echo "▶ START $(date '+%H:%M:%S')  $tag"
  echo "════════════════════════════════════════════════════"
  "$PY" -u code/train.py "${COMMON[@]}" "$@" --tag "$tag" 2>&1 | tee "runs/${tag}.log" | tail -3
  local rc=${PIPESTATUS[0]}
  echo "▶ END   $(date '+%H:%M:%S')  $tag  rc=$rc"
}

# ① 配对基线：同 fold0、同 seed，只去掉 --study-mil
run v83_base_fold0 --fold runs/cv/fold0.npz

# ② fold1 的 MIL：判 fold0 的增益能否复现
run v84_mil_fold1 --fold runs/cv/fold1.npz --study-mil

echo ""
echo "════════════════════════════════════════════════════"
echo "汇总 $(date '+%H:%M:%S')"
for t in v82_mil_fold0 v83_base_fold0 v84_mil_fold1; do
  "$PY" -c "
import json,os
p='runs/$t/meta.json'
if os.path.exists(p):
    d=json.load(open(p))
    print('  %-18s best=%.4f  ep=%s  轮数=%d' % ('$t', d.get('best_auc') or 0, d.get('best_epoch'), len(d.get('history',[]))))
else:
    print('  %-18s 无 meta' % '$t')
"
done
echo "════════════════════════════════════════════════════"
