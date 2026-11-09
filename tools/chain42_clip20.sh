#!/usr/bin/env bash
# chain42：排除「8ep 欠拟合」混杂（见 `126` §4）
#
# chain41 的三个 CLIP run best 全部落在最后一轮 ep8、loss 仍降、AUC 仍升，
# 因此「CLIP 通用图文预训练无效」不成立。8ep 是照抄 27.8M ConvNeXt-T 的配方，
# 而 CLIP vision tower 是 87.5M 且无 CNN 归纳偏置，全量微调收敛更慢。
#
# ★ 单因子纪律：只把 epochs 8 → 20，其余逐项复刻 v101。
#   绝不顺手改 lr —— `116` 里「train loss 降得慢 ⇒ lr 太小 ⇒ 提 lr」已被证伪，
#   同时改两个变量会让判决重新变成混杂实验。
#
# 判据（跑完看曲线，不预设结论）：
#   ① best 仍在 ep20 且曲线上升 → 训练仍不足，继续追配方
#   ② 峰值停在中途且 <0.79 → CLIP 轴才算真判死
#   ③ kd_eval 的 Δ 转正 → 但 clip norm 不能与 #17 混融，须用 imagenet norm 复训才能进包
set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
TAG=v103_clip_b32_clipnorm_20ep_s33
RUN=runs/$TAG
CACHE=runs/.cache_valid_pred

[ -x "$PY" ] || { echo "!!! 找不到解释器 $PY"; exit 1; }

gate() {
  if [ -f runs/PAUSE ]; then
    echo "=== PAUSE 命中，链条在阶段 [$1] 停止 $(date '+%m-%d %H:%M:%S') ==="
    exit 0
  fi
}

echo "=== CHAIN42 START $(date '+%m-%d %H:%M:%S') ==="
gate start
echo "=== STAGE1 $TAG 20ep START $(date '+%m-%d %H:%M:%S') ==="
"$PY" -u code/train.py \
  --data-root data/raw/cxr_first --model clip_b32 --img-size 320 \
  --batch-size 16 --epochs 20 --warmup-epochs 1 --lr 5e-5 \
  --weight-decay 0.05 --pos-weight auto --pos-weight-cap 5.0 \
  --dropout 0.15 --select-by auc --ema --ema-decay 0.999 \
  --save-last 2 --pack data/pack320 --seed 33 --norm clip \
  --tag "$TAG" > runs/v103_clip20.log 2>&1
echo "=== STAGE1 exit=$? $(date '+%m-%d %H:%M:%S') ==="
tail -6 runs/v103_clip20.log

# 产物存在性 + 完训检查（queue37 / chain41 纪律）
[ -f "$RUN/best.pt" ] || { echo "!!! 缺 best.pt，中止"; exit 2; }
"$PY" -c "
import json, sys
d = json.load(open('$RUN/meta.json', encoding='utf-8'))
h = d.get('history', [])
print('history epochs =', len(h), 'best_auc =', d.get('best_auc'), 'best_epoch =', d.get('best_epoch'))
print('AUCStudy 曲线:', [round(float(x.get('auc_study', x.get('auc', 0))), 4) for x in h] if h and isinstance(h[0], dict) else h)
sys.exit(0 if len(h) >= 20 else 3)
" || { echo "!!! 未满 20ep，中止（禁止用未完训结果判决）"; exit 3; }

gate stage2
echo "=== STAGE2 EVAL START $(date '+%m-%d %H:%M:%S') ==="
"$PY" -u tools/cache_valid_pred.py --ckpt "$RUN/best.pt" --tag "$TAG" \
  >> runs/chain42_eval.log 2>&1
[ -f "$CACHE/${TAG}_valid_fp16.npz" ] || { echo "!!! 缺 valid 缓存，中止"; exit 4; }
echo "⚠️ clip norm 不能与 #17 的 imagenet 成员混融；kd_eval 仅本地诊断。" \
  >> runs/chain42_eval.log
"$PY" -u tools/kd_eval.py --student "${TAG}_valid_fp16.npz" \
  >> runs/chain42_eval.log 2>&1
tail -18 runs/chain42_eval.log
echo "=== CHAIN42 ALL_DONE $(date '+%m-%d %H:%M:%S') ==="
