#!/usr/bin/env bash
# ============================================================================
# queue10：放大强度（--crop-lo）单因子扫描
#
# 依据（台账 §59，2026-11-02 02:10）：
#   pad  = 完全不放大（zoom 1.00）        320: 0.7919  vs crop 0.8033  → −0.0114
#                                        384: 0.8015  vs crop 0.8063  → −0.0048
#   且逐轮曲线显示 pad 在 ep1 领先 +0.009、ep5 后被反超 →
#   **不是"修好了一致性缺陷"，而是删掉了一个真在起作用的正则项。**
#
# 推论：放大（zoom-in）提高上限 → 上限可能随放大强度单调上升。
# 本队列就是去测这条梯度。三个 run 全部与 v31_384ema_auc（0.8063@ep6）配对，
# 唯一变量 = --crop-lo（其余配方逐字相同）。
#
#   crop_lo  放大倍数      含义
#   1.00     1.000         完全不裁（对照：验证"放大就是活性成分"）
#   0.85     1.000~1.085   ← 现行，基线
#   0.75     1.000~1.155   更多放大（下注）
#   0.70     1.000~1.195   更多放大（下注）
#
# 判读：配对 2sd ≈ 0.012（44 号 §4）。|Δ| < 0.006 视为读不出。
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
  # 硬校验：crop_lo 必须真的写进 meta（防"参数没接上"类静默 bug，本机已犯三次）
  local got
  got=$(grep -o '"crop_lo": [0-9.]*' "runs/$TAG/meta.json" | head -1)
  echo "  meta $got"
  grep -o '"best_auc": [0-9.]*'  "runs/$TAG/meta.json" | tail -1
  grep -o '"best_epoch": [0-9]*' "runs/$TAG/meta.json" | tail -1
  echo "=== OK $TAG $(date '+%H:%M:%S') ==="
}

BASE="--data-root data/raw/cxr_first --model convnext_tiny --img-size 384 \
--batch-size 16 --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
--pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 \
--pack data/pack448 --select-by auc --seed 42 --ema --ema-decay 0.999 --save-last 2"

# ---- 主赌注：更多放大 ----
run_one v38_crop75 $BASE --crop-lo 0.75

# ---- 对照：完全不裁（应为负，用来确认"放大"就是活性成分） ----
run_one v40_crop100 $BASE --crop-lo 1.00

# ---- 第二赌注：再往极端一点 ----
run_one v39_crop70 $BASE --crop-lo 0.70

# ============================================================================
# 汇总
# ============================================================================
echo ""
echo "=== 队列结束 $(date '+%m-%d %H:%M:%S') ==="
"$PY" - <<'EOF'
import json, os
rows = [
    ("v31_384ema_auc", 0.85, "现行基线"),
    ("v37_cnxT_384_pad_p448", None, "pad（不放大，另一实现）"),
    ("v40_crop100", 1.00, "不裁剪对照"),
    ("v38_crop75",  0.75, "更多放大"),
    ("v39_crop70",  0.70, "更多放大"),
]
base = None
print(f"{'tag':<26}{'crop_lo':>8}{'最佳放大':>9}{'best_auc':>10}{'ep':>5}  {'Δ vs 0.85':>10}")
out = {}
for t, cl, d in rows:
    m = f"runs/{t}/meta.json"
    if not os.path.exists(m):
        print(f"{t:<26}{'---' if cl is None else '%.2f' % cl:>8}{'':>9}{'---':>10}")
        continue
    j = json.load(open(m))
    out[t] = j["best_auc"]
    if t == "v31_384ema_auc":
        base = j["best_auc"]
    z = "" if cl is None else "%.3f" % (1 / cl ** 0.5)
    dlt = "" if base is None else "%+.4f" % (j["best_auc"] - base)
    print(f"{t:<26}{'---' if cl is None else '%.2f' % cl:>8}{z:>9}{j['best_auc']:>10.4f}{j['best_epoch']:>5}  {dlt:>10}  {d}")
print("\n判读门槛：配对 2sd ≈ 0.012（44 号 §4）。|Δ| < 0.006 视为读不出。")
EOF
