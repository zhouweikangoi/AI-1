#!/usr/bin/env bash
# v10 跑完后自动接力 v11(B0@384) → v12(cnxS@384)
# 之前用 kill -0 判进程在 Bash(Git Bash) 下认不了 Windows PID，改用日志判据：
# 出现 [ep10/10] 才算该训练真的结束。
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/e/python/project/zhoujingzhaopian/.venv/Scripts/python.exe
COMMON="--data-root data/raw/cxr_first --img-size 384 --epochs 10 --lr 2e-4 --weight-decay 1e-3 --pos-weight-cap 5 --select-by view --pack data/pack448 --ema"

wait_epochs () {          # $1=日志 $2=总轮数
  for _ in $(seq 1 240); do
    if grep -q "\[ep${2}/${2}\]" "$1" 2>/dev/null; then echo "[接力] $1 已完成"; return 0; fi
    sleep 45
  done
  echo "[接力] 等 $1 超时"; return 1
}

wait_epochs runs/v10_cnxT_384_ema.log 10 || exit 1

echo "=== 启动 v11 B0@384 ==="
PYTHONUNBUFFERED=1 $PY -u code/train.py $COMMON --model efficientnet_b0 \
  --batch-size 16 --dropout 0.35 --strong-aug --tag v11_b0_384_ema \
  > runs/v11_b0_384_ema.log 2>&1
tail -2 runs/v11_b0_384_ema.log

echo "=== 启动 v12 cnxS@384 ==="
PYTHONUNBUFFERED=1 $PY -u code/train.py $COMMON --model convnext_small \
  --batch-size 10 --dropout 0.2 --tag v12_cnxS_384_ema \
  > runs/v12_cnxS_384_ema.log 2>&1
tail -2 runs/v12_cnxS_384_ema.log
echo "=== 接力全部结束 ==="
