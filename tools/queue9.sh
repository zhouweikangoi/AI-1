#!/usr/bin/env bash
# ============================================================================
# queue9：v36（320 pad）→ v37（384+pack448 pad）串行
#
# 为什么另起一个：queue6（等 GPU）和 queue8（等 v36）两个等待脚本都是
# "轮询 + 3 分钟确认"的实现，2026-11-02 00:35 排查时它们的日志时间戳与
# 实际时间对不上，无法确认是否还在正常轮询。与其猜，不如杀掉等待、直接串行跑。
# 两个 run 本来就是严格前后依赖，不需要两个独立等待进程。
#
# v35（320/20轮）已于 00:32 止损：峰值在 ep6 = 0.8041，ep7~ep14 单调下滑到 0.7716，
# 目录已改名 runs/v35_cnxT_320_e20_aborted_proven_useless_ep14 隔离。
# ============================================================================
set -u
cd "$(dirname "$0")/.." || exit 1

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
"$PY" -c "import torch" || { echo "!!! 解释器无 torch"; exit 1; }

run_one () {
  local TAG="$1"; shift
  local LOG="runs/$TAG.log"
  echo ""
  echo "=== START $TAG $(date '+%m-%d %H:%M:%S') ==="
  if ! "$PY" -u code/train.py "$@" --tag "$TAG" > "$LOG" 2>&1; then
    echo "!!! FAIL $TAG --- tail ---"
    tail -15 "$LOG"
    return 1
  fi
  # 硬校验：pad 必须真的生效，否则这个 run 作废（防"参数没接上"类静默 bug）
  grep -q '"pad_aug": true' "runs/$TAG/meta.json" || {
    echo "!!! $TAG 的 meta 里 pad_aug 不是 true —— 增强没生效，作废"; return 1; }
  grep -o '"best_auc": [0-9.]*'  "runs/$TAG/meta.json" | tail -1
  grep -o '"best_epoch": [0-9]*' "runs/$TAG/meta.json" | tail -1
  echo "=== OK $TAG $(date '+%H:%M:%S') ==="
}

# ---- v36：320 + pack320 + pad，与 v32_v7_auc42（0.8033）逐字配对，唯一变量 pad ----
run_one v36_cnxT_320_pad \
  --data-root data/raw/cxr_first --model convnext_tiny --img-size 320 \
  --batch-size 16 --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
  --pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 \
  --pack data/pack320 --select-by auc --seed 42 --pad-aug

# ---- v37：384 + pack448 + EMA + pad，与 v31_384ema_auc（0.8063）逐字配对 ----
run_one v37_cnxT_384_pad_p448 \
  --data-root data/raw/cxr_first --model convnext_tiny --img-size 384 \
  --batch-size 16 --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
  --pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 \
  --pack data/pack448 --select-by auc --seed 42 --ema --ema-decay 0.999 \
  --save-last 2 --pad-aug

# ============================================================================
# 汇总
# ============================================================================
echo ""
echo "=== 队列结束 $(date '+%m-%d %H:%M:%S') ==="
"$PY" - <<'EOF'
import json, os
rows = [
    ("v32_v7_auc42",          "320 / pack320 / 无EMA / s42", "crop"),
    ("v36_cnxT_320_pad",      "320 / pack320 / 无EMA / s42", "pad "),
    ("v31_384ema_auc",        "384 / pack448 / EMA   / s42", "crop"),
    ("v37_cnxT_384_pad_p448", "384 / pack448 / EMA   / s42", "pad "),
]
vals = {}
print(f"{'tag':<26}{'aug':<5}{'best_auc':>10}{'ep':>5}  配方")
for t, d, aug in rows:
    m = f"runs/{t}/meta.json"
    if not os.path.exists(m):
        print(f"{t:<26}{aug:<5}{'---':>10}")
        continue
    j = json.load(open(m))
    vals[(d, aug.strip())] = j["best_auc"]
    print(f"{t:<26}{aug:<5}{j['best_auc']:>10.4f}{j['best_epoch']:>5}  {d}")

print("\n=== pad vs crop（严格单因子配对）===")
for d in ("320 / pack320 / 无EMA / s42", "384 / pack448 / EMA   / s42"):
    c, p = vals.get((d, "crop")), vals.get((d, "pad"))
    if c is None or p is None:
        print(f"  {d}: 数据不全（crop={c} pad={p}）")
        continue
    print(f"  {d}:  crop {c:.4f} → pad {p:.4f}   Δ {p - c:+.4f}")
print("\n判读门槛：配对 Δ 的 2sd ≈ 0.012（44 号 §4）。|Δ| < 0.006 视为读不出。")
EOF
