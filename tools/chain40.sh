#!/usr/bin/env bash
# 自动链条：等 v99（标签平滑单因子）→ 判决 → 队列 40（CLIP 通用图文预训练）
#
# GPU 单卡，两个训练不能并行，所以用「等 meta.json 的 history 到 12」作为
# v99 结束信号（train.py 每轮都写 meta.json，这是最可靠的完成标志）。
# 超时 2.5h 后无论 v99 是否结束都继续，避免单点失败把整条链挂死。
set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
V99=runs/v99_cnxT_320_ls05_s33

echo "=== CHAIN40 START $(date '+%m-%d %H:%M:%S') ==="
"$PY" -u -c "
import json, time
p = r'$V99/meta.json'
t0 = time.time()
while time.time() - t0 < 9000:
    try:
        d = json.load(open(p, encoding='utf-8'))
        if len(d.get('history', [])) >= 12:
            print('v99 finished, epochs =', len(d['history']), flush=True)
            break
    except Exception:
        pass
    time.sleep(60)
else:
    print('v99 TIMEOUT 2.5h -> proceed anyway', flush=True)
"

# v99 判决：唯一通路 valid 缓存 + 单模/融合 Δ
if [ -f "$V99/best.pt" ]; then
  "$PY" -u tools/cache_valid_pred.py --ckpt "$V99/best.pt" \
      --tag v99_cnxT_320_ls05_s33 >> runs/chain40_eval.log 2>&1
  "$PY" -u tools/kd_eval.py \
      --student v99_cnxT_320_ls05_s33_valid_fp16.npz \
      >> runs/chain40_eval.log 2>&1
  echo "=== v99 EVAL DONE $(date '+%m-%d %H:%M:%S') ==="
else
  echo "!!! v99 缺 best.pt，跳过判决，仍继续队列 40"
fi

bash tools/queue40_pretrain.sh >> runs/chain40.log 2>&1
echo "=== CHAIN40 END $(date '+%m-%d %H:%M:%S') queue_exit=$? ==="
