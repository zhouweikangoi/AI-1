#!/usr/bin/env bash
# 等 v32（合规重训）跑完再接手 queue5，避免两个训练抢 8GB 显存
set -u
cd "E:/python/project/人工智能挑战赛" || exit 1

echo "[wait] 等待 v32_v7_auc42 结束 $(date '+%H:%M:%S')"
for i in $(seq 1 90); do
  if grep -q "\[完成\]" runs/v32_v7_auc42.log 2>/dev/null; then
    echo "[wait] v32 完成 $(date '+%H:%M:%S')"
    break
  fi
  sleep 20
done

if ! grep -q "\[完成\]" runs/v32_v7_auc42.log 2>/dev/null; then
  echo "[wait] !! v32 30 分钟未完成，检查后再决定"; exit 1
fi

# 逐轮对照（45 §55.3 的验收条件）
"E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe" - <<'EOF'
import json, os
try:
    old = json.load(open('runs/v7_cnxT_320_light/meta.json'))
    new = json.load(open('runs/v32_v7_auc42/meta.json'))
    print(f"{'ep':>3}{'v7(旧)':>10}{'v32(新)':>10}{'Δ':>9}")
    for a, b in zip(old['history'], new['history']):
        print(f"{a['epoch']:>3}{a['auc_study']:>10.4f}{b['auc_study']:>10.4f}{b['auc_study']-a['auc_study']:>+9.4f}")
    print(f"v7  best_ep={old['best_epoch']} {old['best_auc']:.4f}")
    print(f"v32 best_ep={new['best_epoch']} {new['best_auc']:.4f}")
except Exception as e:
    print("对照失败:", e)
EOF

bash tools/queue5.sh
