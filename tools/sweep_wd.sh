#!/usr/bin/env bash
# weight_decay 扫描：v7 配置（cnxT@320, lr2e-4, dropout0.15, 无强增强）
# 唯一变量 = weight_decay。v7 用 1e-3 在 ep7 后过拟合，故试 1e-2 / 5e-2。
set -u
cd /e/python/project/人工智能挑战赛 || exit 1
PY=/e/python/project/zhoujingzhaopian/.venv/Scripts/python.exe

run() {
  tag=$1; wd=$2; ep=$3
  if [ -f "runs/${tag}/meta.json" ]; then
    echo "[skip] ${tag} 已完成"
    return 0
  fi
  echo "=== 开始 ${tag} wd=${wd} ep=${ep} $(date +%H:%M) ==="
  PYTHONUNBUFFERED=1 "$PY" -u code/train.py \
    --data-root data/raw/cxr_first --model convnext_tiny --img-size 320 \
    --batch-size 16 --epochs "$ep" --lr 2e-4 --weight-decay "$wd" \
    --dropout 0.15 --pos-weight-cap 5 --select-by view \
    --pack data/pack320 --tag "$tag" > "runs/${tag}.log" 2>&1
  echo "=== 结束 ${tag} 退出码 $? ==="
  grep "完成" "runs/${tag}.log" | tail -1
}

run v14_cnxT_320_wd1e2 0.01 10
run v15_cnxT_320_wd5e2 0.05 10
echo "全部完成 $(date +%H:%M)"
