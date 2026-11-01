#!/usr/bin/env bash
# 2026-11-01 23:30 队列 8：pad 在**最强配方**上的读数
#
# 为什么必须有这一条：
#   v36（queue6）是 320 + pack320，与 v32(0.8033) 配对 —— 干净，但那不是我们的最强模型。
#   v31_384ema_auc = 0.8063 才是当前最强单模（384 + pack448 + EMA + seed42）。
#   v37 = 与 v31 **逐字同配方**，唯一变量 --pad-aug。
#   → 如果 pad 有效，v37 就是新纪录；如果无效，直接砍掉这个方向，省下 11 月剩下的配额。
#
# 为什么是 pack448 而不是 pack384：
#   队友的 s11/s12/s21/s22 用的是 pack384，v31 用的是 pack448（448 源降到 384）。
#   两者不是同一把尺子（v31 0.8063 vs s12 0.8038）。要与 v31 配对，必须用 pack448。
#
# 等待策略：等 v36 的日志出现 [完成]，再等 90 秒让显存释放。
#   不能用"轮询显存"——queue6 也在这个时刻等同一个条件，两边会同时触发互相抢 GPU。
set -u
cd "E:/python/project/人工智能挑战赛" || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"

echo "=== WAIT_V36 $(date '+%m-%d %H:%M:%S') ==="
waited=0
while true; do
  if grep -q "\[完成\]" runs/v36_cnxT_320_pad.log 2>/dev/null; then
    break
  fi
  sleep 60
  waited=$((waited + 60))
  if [ "$waited" -gt 21600 ]; then
    echo "!!! 等 v36 超时 6 小时，放弃"; exit 1
  fi
done
echo "=== v36 完成 $(date '+%H:%M:%S')，等 90s 释放显存 ==="
sleep 90

TAG="v37_cnxT_384_pad_p448"
echo "=== START $TAG $(date '+%m-%d %H:%M:%S') ==="
$PY -u code/train.py \
  --data-root data/raw/cxr_first --model convnext_tiny --img-size 384 \
  --batch-size 16 --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
  --pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 \
  --pack data/pack448 --select-by auc --seed 42 --ema --ema-decay 0.999 \
  --save-last 2 --pad-aug --tag "$TAG" > "runs/$TAG.log" 2>&1 || {
    echo "!!! FAIL $TAG"; tail -15 "runs/$TAG.log"; exit 1; }

# 校验 pad 真的生效
grep -q '"pad_aug": true' "runs/$TAG/meta.json" || echo "!!! pad_aug 不是 true，作废"

echo ""
echo "=== 结果 $(date '+%m-%d %H:%M:%S') ==="
$PY - <<'EOF'
import json, os
rows = [("v31_384ema_auc", "crop / 384 / pack448 / EMA / s42"),
        ("v37_cnxT_384_pad_p448", "pad  / 384 / pack448 / EMA / s42")]
print(f"{'tag':<24}{'best_auc':>10}{'ep':>5}  {'weights':<6} 说明")
for t, d in rows:
    m = f"runs/{t}/meta.json"
    if not os.path.exists(m):
        print(f"{t:<24}{'---':>10}")
        continue
    j = json.load(open(m))
    print(f"{t:<24}{j['best_auc']:>10.4f}{j['best_epoch']:>5}  "
          f"{j.get('best_weights','raw'):<6} {d}")
a = json.load(open("runs/v31_384ema_auc/meta.json"))["best_auc"]
m2 = "runs/v37_cnxT_384_pad_p448/meta.json"
if os.path.exists(m2):
    b = json.load(open(m2))["best_auc"]
    print(f"\nΔ = {b-a:+.4f}   配对门槛 2sd ≈ 0.012（44 号 §4）")
    print("判读：|Δ| < 0.012 读不出；Δ ≥ +0.012 才算真变化")
EOF
