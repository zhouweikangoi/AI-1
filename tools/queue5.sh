#!/usr/bin/env bash
# 2026-11-01 21:00 冲 79 分队列（第一夜）
# 逻辑见 46-冲79分-只剩gap这条路.md
# 三个 run 都只改"本地测不出、但机制上针对域偏移"的变量：
#   v33  448 分辨率 + EMA   —— 唯一有线上因果链的 gap 杠杆（384 已 +0.0146），继续往上推
#   v34  384 + 强增强 + EMA —— 正则类改动，本地会降，看 gap
#   v35  320 + 20 轮 cosine —— 训练日程从未动过（33 §2 末条）
set -u
cd "E:/python/project/人工智能挑战赛" || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"

run_one () {
  local TAG="$1"; shift
  echo ""
  echo "=== START $TAG $(date '+%m-%d %H:%M:%S') ==="
  if ! $PY -u code/train.py "$@" --tag "$TAG" > "runs/$TAG.log" 2>&1; then
    echo "!!! FAIL $TAG --- tail ---"
    tail -15 "runs/$TAG.log"
    return 1
  fi
  grep -o '"best_auc": [0-9.]*' "runs/$TAG/meta.json" | tail -1
  grep -o '"best_epoch": [0-9]*'  "runs/$TAG/meta.json" | tail -1
  echo "=== OK $TAG $(date '+%H:%M:%S') ==="
}

BASE="--data-root data/raw/cxr_first --model convnext_tiny --epochs 10 \
--warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 --pos-weight auto --pos-weight-cap 5.0 \
--dropout 0.15 --select-by auc --seed 42 --save-last 3"

# 1) 448 分辨率 + EMA：gap 杠杆
run_one v33_cnxT_448_ema $BASE --img-size 448 --batch-size 12 --pack data/pack448 \
  --ema --ema-decay 0.999

# 2) 384 + 强增强 + EMA：正则类，本地预期降
run_one v34_cnxT_384_strong_ema $BASE --img-size 384 --batch-size 16 --pack data/pack448 \
  --strong-aug --ema --ema-decay 0.999

# 3) 320 + 20 轮 cosine：训练日程
run_one v35_cnxT_320_e20 --data-root data/raw/cxr_first --model convnext_tiny --img-size 320 \
  --batch-size 16 --epochs 20 --warmup-epochs 2 --lr 2e-4 --weight-decay 1e-3 \
  --pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --pack data/pack320 \
  --select-by auc --seed 42 --save-last 3

echo ""
echo "=== 队列结束 $(date '+%m-%d %H:%M:%S') ==="
$PY - <<'EOF'
import json, glob, os
rows = []
for d in sorted(glob.glob('runs/v3[3-5]_*')):
    m = os.path.join(d, 'meta.json')
    if not os.path.exists(m):
        continue
    j = json.load(open(m))
    rows.append((os.path.basename(d), j.get('best_auc'), j.get('best_epoch'),
                 j.get('best_weights', 'raw')))
print(f"{'tag':<28}{'best_auc':>10}{'ep':>5}  weights")
for r in rows:
    print(f"{r[0]:<28}{r[1]:>10.4f}{r[2]:>5}  {r[3]}")
EOF
