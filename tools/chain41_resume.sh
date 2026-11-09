#!/usr/bin/env bash
# 恢复链（2026-11-07 01:07 用户「继续」）
#
# 与 chain40.sh 的差别：chain40 是给「v99 已经在跑」设计的（只等待 + 判决 + 队列）；
# 11-06 16:09 用户停训练后 v99 停在 ep4 且不可续跑，所以本链条把 **v99 从头 12ep**
# 也纳入，并在每个阶段前检查 runs/PAUSE —— 用户随时可再次暂停。
#
# 阶段：
#   1  v99_cnxT_320_ls05_s33 从头 12ep（原配方逐项复刻，见台账 §70）
#   2  唯一通路 valid 缓存 + kd_eval 单模/融合判决
#   3  queue40：v100 / v101 / v102 三个 CLIP 通用图文预训练 run
#   4  对三个 CLIP run 各跑一次 kd_eval，汇总 Δ
#
# queue37 教训：每个阶段收尾都做产物存在性检查；v99 必须满 12ep 才允许进判决，
# 绝不拿未完训的 best.pt 与 v72 的 12ep 0.807530 比较。
set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
V99=runs/v99_cnxT_320_ls05_s33
TAG=v99_cnxT_320_ls05_s33
CACHE=runs/.cache_valid_pred

[ -x "$PY" ] || { echo "!!! 找不到解释器 $PY"; exit 1; }

gate() {
  if [ -f runs/PAUSE ]; then
    echo "=== PAUSE 命中，链条在阶段 [$1] 停止 $(date '+%m-%d %H:%M:%S') ==="
    exit 0
  fi
}

echo "=== RESUME41 START $(date '+%m-%d %H:%M:%S') ==="
gate start

# ---------------- 阶段 1：v99 从头 12ep ----------------
echo "=== STAGE1 v99 12ep START $(date '+%m-%d %H:%M:%S') ==="
"$PY" -u code/train.py \
  --data-root data/raw/cxr_first --model convnext_tiny --img-size 320 \
  --batch-size 16 --epochs 12 --warmup-epochs 1 --lr 2e-4 \
  --weight-decay 1e-3 --pos-weight auto --pos-weight-cap 5.0 \
  --dropout 0.15 --select-by auc --ema --ema-decay 0.999 \
  --pack data/pack320 --seed 33 --label-smoothing 0.05 \
  --tag "$TAG" --save-last 6 > runs/v99_ls05.log 2>&1
echo "=== STAGE1 exit=$? $(date '+%m-%d %H:%M:%S') ==="
tail -4 runs/v99_ls05.log

[ -f "$V99/best.pt" ] || { echo "!!! 缺 best.pt，中止"; exit 2; }
"$PY" -c "
import json, sys
d = json.load(open('$V99/meta.json', encoding='utf-8'))
n = len(d.get('history', []))
print('v99 history epochs =', n, 'best_auc =', d.get('best_auc'), 'best_epoch =', d.get('best_epoch'))
sys.exit(0 if n >= 12 else 3)
" || { echo "!!! v99 未满 12ep，中止（禁止用未完训结果做判决）"; exit 3; }

# ---------------- 阶段 2：v99 判决 ----------------
gate stage2
echo "=== STAGE2 EVAL START $(date '+%m-%d %H:%M:%S') ==="
"$PY" -u tools/cache_valid_pred.py --ckpt "$V99/best.pt" --tag "$TAG" \
  >> runs/chain41_eval.log 2>&1
[ -f "$CACHE/${TAG}_valid_fp16.npz" ] || { echo "!!! 缺 v99 valid 缓存，中止"; exit 4; }
"$PY" -u tools/kd_eval.py --student "${TAG}_valid_fp16.npz" \
  >> runs/chain41_eval.log 2>&1
echo "=== STAGE2 DONE $(date '+%m-%d %H:%M:%S') ==="
tail -18 runs/chain41_eval.log

# ---------------- 阶段 3：CLIP 三个 run ----------------
gate stage3
echo "=== STAGE3 QUEUE40 START $(date '+%m-%d %H:%M:%S') ==="
bash tools/queue40_pretrain.sh >> runs/chain41_queue.log 2>&1
echo "=== STAGE3 exit=$? $(date '+%m-%d %H:%M:%S') ==="
tail -12 runs/chain41_queue.log

# ---------------- 阶段 4：三个 CLIP run 的融合 Δ ----------------
gate stage4
echo "=== STAGE4 CLIP EVAL START $(date '+%m-%d %H:%M:%S') ===" | tee -a runs/chain41_eval.log
echo "⚠️ v101 用 CLIP 归一化，predict_file_ens 会拒绝与 imagenet 成员混融；" \
     "此处 kd_eval 是缓存概率平均，仅作本地诊断，不可直接构提交。" \
     | tee -a runs/chain41_eval.log
for t in v100_clip_b32_s33 v101_clip_b32_clipnorm_s33 v102_clip_b32_ls05_s42; do
  echo "--- kd_eval $t ---" >> runs/chain41_eval.log
  if [ -f "$CACHE/${t}_valid_fp16.npz" ]; then
    "$PY" -u tools/kd_eval.py --student "${t}_valid_fp16.npz" >> runs/chain41_eval.log 2>&1
  else
    echo "缺缓存，跳过" >> runs/chain41_eval.log
  fi
done
echo "=== RESUME41 ALL_DONE $(date '+%m-%d %H:%M:%S') ==="
echo "判决汇总见 runs/chain41_eval.log；训练日志 runs/chain41_queue.log / runs/v99_ls05.log"
