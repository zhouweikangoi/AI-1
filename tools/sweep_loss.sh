#!/usr/bin/env bash
# 损失函数对照：v7 配置（cnxT@320, lr2e-4, wd1e-3, dropout0.15, 无强增强, 10轮）
# 唯一变量 = 训练目标。v7 用 bce 得 view 0.7778 / study 0.8054。
set -u
cd /e/python/project/人工智能挑战赛 || exit 1
PY=/e/python/project/zhoujingzhaopian/.venv/Scripts/python.exe

run() {
  tag=$1; loss=$2
  if [ -f "runs/${tag}/meta.json" ]; then
    echo "[skip] ${tag} 已完成"
    return 0
  fi
  echo "=== 开始 ${tag} loss=${loss} $(date +%H:%M) ==="
  PYTHONUNBUFFERED=1 "$PY" -u code/train.py \
    --data-root data/raw/cxr_first --model convnext_tiny --img-size 320 \
    --batch-size 16 --epochs 10 --lr 2e-4 --weight-decay 1e-3 \
    --dropout 0.15 --pos-weight-cap 5 --select-by view \
    --pack data/pack320 --loss "$loss" --tag "$tag" > "runs/${tag}.log" 2>&1
  echo "=== 结束 ${tag} 退出码 $? ==="
  grep "完成" "runs/${tag}.log" | tail -1
}

run v17_cnxT_320_focal focal
run v18_cnxT_320_aucmargin auc
echo "全部完成 $(date +%H:%M)"
