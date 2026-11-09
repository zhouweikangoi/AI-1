#!/usr/bin/env bash
# chain44：类别关系层单因子对照（v106）
#
# 设计：完全复制 v72 的配方，唯一差异是 --rel-layer。
#   v72 = convnext_tiny / 320 / bs16 / 12ep / lr2e-4 / wd1e-3 / dropout0.15
#         / pos_weight auto cap5.0 / bce / ema0.999 / seed 33 / pack320
# 所以 v106 − v72 的差值可以干净归因到关系层本身（单因子）。
# W 零初始化 → 第 0 步的模型与前向输出与 v72 起点逐位相同。
# 判据（cf42 纪律）：best_epoch 落在末轮且曲线仍在升 → 欠拟合，不作判负证据。
set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
TAG="v106_cnxT_320_rel_s33"
RUN="runs/$TAG"
CACHE="runs/.cache_valid_pred"

gate() {
  if [ -f runs/PAUSE ]; then
    echo "=== PAUSE 命中，链条在阶段 [$1] 停止 $(date '+%m-%d %H:%M:%S') ==="
    exit 0
  fi
}

echo "=== CHAIN44 START $(date '+%m-%d %H:%M:%S') ==="
gate start

echo "=== STAGE1 TRAIN $TAG START $(date '+%m-%d %H:%M:%S') ==="
"$PY" -u code/train.py \
  --data-root data/raw/cxr_first --model convnext_tiny --img-size 320 \
  --batch-size 16 --epochs 12 --warmup-epochs 1 --lr 2e-4 \
  --weight-decay 1e-3 --pos-weight auto --pos-weight-cap 5.0 \
  --dropout 0.15 --select-by auc --ema --ema-decay 0.999 \
  --pack data/pack320 --seed 33 --rel-layer \
  --tag "$TAG" > runs/${TAG}.log 2>&1
echo "=== STAGE1 exit=$? $(date '+%m-%d %H:%M:%S') ==="
tail -8 runs/${TAG}.log

[ -f "$RUN/best.pt" ] || { echo "!!! 缺 best.pt，中止"; exit 2; }
"$PY" -c "
import json, sys
d = json.load(open('$RUN/meta.json', encoding='utf-8'))
h = d.get('history', [])
print('history epochs =', len(h), 'best_auc =', d.get('best_auc'), 'best_epoch =', d.get('best_epoch'))
print('AUCStudy 曲线:', [round(float(x.get('auc_study', x.get('auc', 0))), 4) for x in h] if h and isinstance(h[0], dict) else h)
sys.exit(0 if len(h) >= 12 else 3)
" || { echo "!!! 未满 12ep，中止（禁止用未完训结果判决）"; exit 3; }

gate eval
echo "=== STAGE2 EVAL START $(date '+%m-%d %H:%M:%S') ==="
"$PY" -u tools/cache_valid_pred.py --ckpt "$RUN/best.pt" --tag "$TAG" \
  >> runs/chain44_eval.log 2>&1
[ -f "$CACHE/${TAG}_valid_fp16.npz" ] || { echo "!!! 缺 valid 缓存，中止"; exit 4; }

echo "=== REL_W 学到的结构 ==="
"$PY" -c "
import torch
sd = torch.load('$RUN/best.pt', map_location='cpu', weights_only=True)
W = sd['rel_w'].float()
print('rel_w |max| = %.4f  |mean| = %.4f  Frobenius = %.4f' % (W.abs().max(), W.abs().mean(), W.norm()))
NC = 10
print('       ' + ''.join(f'  c{j+1:<5d}' for j in range(NC)))
for i in range(NC):
    print(f'c{i+1:<3d}-> ' + ''.join(f'{W[i,j]:+7.3f} ' for j in range(NC)))
import numpy as np
flat = [(abs(W[i,j]), i+1, j+1, W[i,j]) for i in range(NC) for j in range(NC) if i != j]
flat.sort(reverse=True)
print('最强的 5 条边（源类 -> 目标类）:')
for a,i,j,v in flat[:5]:
    print(f'  c{j} -> c{i} : {v:+.4f}')
print('c4 -> c8 =', float(W[7,3]), '（这是 132 里条件共现 0.499 的那条）')
"
echo "=== CHAIN44 DONE $(date '+%m-%d %H:%M:%S') ==="
