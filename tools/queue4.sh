#!/usr/bin/env bash
# v7 的合规重训：完全复刻 v7 配方（含 seed 42），唯一改动 --select-by view → auc
# 目的：给 #12 一个可在代码层面自证的权重来源（v7 的历史 run 用了旧代码的 test 体位加权选优，
#       虽然两口径在 v7 上选中同一轮 ep7、权重等价，但记录上有瑕疵）
set -u
cd "E:/python/project/人工智能挑战赛" || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
TAG="v32_v7_auc42"

echo "=== START $TAG $(date '+%m-%d %H:%M:%S') ==="
$PY -u code/train.py \
  --data-root data/raw/cxr_first --model convnext_tiny --img-size 320 \
  --batch-size 16 --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
  --pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 \
  --pack data/pack320 --select-by auc --seed 42 \
  --tag "$TAG" > "runs/$TAG.log" 2>&1

if [ $? -ne 0 ]; then
  echo "!!! FAIL $TAG --- 尾部日志 ---"; tail -12 "runs/$TAG.log"; exit 1
fi

echo "=== OK $TAG $(date '+%H:%M:%S') ==="
grep -o '"best_auc": [0-9.]*' "runs/$TAG/meta.json" | tail -1
grep -o '"best_epoch": [0-9]*' "runs/$TAG/meta.json" | tail -1

echo
echo "=== 逐轮对照 v7（旧 run, select_by=view）==="
$PY - <<'EOF'
import json
old = json.load(open('runs/v7_cnxT_320_light/meta.json'))
new = json.load(open('runs/v32_v7_auc42/meta.json'))
print(f"{'ep':>3}{'v7(旧) auc_study':>20}{'v32(新) auc_study':>20}{'Δ':>10}")
for a, b in zip(old['history'], new['history']):
    print(f"{a['epoch']:>3}{a['auc_study']:>20.4f}{b['auc_study']:>20.4f}{b['auc_study']-a['auc_study']:>+10.4f}")
print(f"\nv7  best_ep={old['best_epoch']} ({old['best_auc']:.4f})   select_by=view")
print(f"v32 best_ep={new['best_epoch']} ({new['best_auc']:.4f})   select_by=auc")
EOF
echo "=== DONE $(date '+%m-%d %H:%M:%S') ==="
