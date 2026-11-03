#!/usr/bin/env bash
# queue25：T4 SAM/ASAM 的 5 折配对网格（队长 2026-11-03 14:45 起）
#
# 为什么这么排
# ------------
# 79 号把 T4 列为「唯一有机制类比支撑」的方向（EMA 线上 +0.0057 = 权重平均→更平坦极小值，
# SAM 同源）。但 84 号又证明「改机制时内部折不可信」，所以判据必须是 5 折配对、同批同 config，
# 不许跨批比较（59.3/60.1 连犯两次的错）。
#
# 对照从哪来
# ----------
#   fold0 有现成的 v83_base_fold0 = 0.8073（ep10 + EMA + 无 MIL，与 SAM 组逐字相同）
#   fold1–4 **没有**同 config 对照：cv2_fold* 是 ep15（0.8053）、cv_v7_fold* 无 EMA（0.7989）
#   → 本次补 v87_base_fold1..4，与 SAM 交替跑
#
# 交替跑的理由：fold0 那一对在 ~16:00 就出来，若 SAM 发散/不收敛可以立刻停掉后面 7 个 run。
#
# 判据（68b 写死，不放宽）
# ------------------------
#   Δ_OOF ≥ +0.0020 且 ≥4/5 折同号  → 通过，进融合池试上界
#   +0.0010 ~ +0.0020               → 只记录，不占日历
#   < +0.0010 或符号乱              → 关闭
#
# 成本：SAM 单折约 72min（v83 的 36min × 1.9x），基线单折 36min
#       5 SAM + 4 基线 = 约 8.5h

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="python"
[ -f data/pack320/train_index.csv ] || { echo "!! 缺 data/pack320/train_index.csv"; exit 1; }

# ---- 与 v83_base_fold0 逐字相同（唯一允许的差异：--fold / --sam-rho / --tag）----
COMMON=(
  --data-root data/raw/cxr_first
  --model convnext_tiny
  --img-size 320
  --epochs 10
  --warmup-epochs 1
  --batch-size 16
  --study-batch 16
  --lr 2e-4
  --weight-decay 1e-3
  --dropout 0.15
  --pos-weight auto
  --pos-weight-cap 5.0
  --ema
  --ema-decay 0.999
  --select-by auc
  --amp-dtype fp16
  --pack data/pack320
  --seed 42
)

run () {
  local tag="$1"; shift
  echo ""
  echo "════════════════════════════════════════════════════"
  echo "▶ START $(date '+%m-%d %H:%M:%S')  $tag"
  echo "════════════════════════════════════════════════════"
  "$PY" -u code/train.py "${COMMON[@]}" "$@" --tag "$tag" 2>&1 \
    | tee "runs/${tag}.log" | tail -3
  local rc=${PIPESTATUS[0]}
  echo "▶ END   $(date '+%m-%d %H:%M:%S')  $tag  rc=$rc"
  # 发散的快速刹车：NaN/Inf 或 AUC 崩到 0.5 以下就停掉整个网格
  if grep -qE "loss=(nan|inf)|AUCStudy=0\.[0-4]" "runs/${tag}.log" 2>/dev/null; then
    echo "!!! $tag 出现发散迹象，中止整个网格（不要跑完 9 个才知道）"
    exit 9
  fi
}

# fold0：SAM（对照用现成的 v83_base_fold0 = 0.8073）
run v86_sam_fold0  --fold runs/cv/fold0.npz --sam-rho 0.05

# fold1..4：基线 + SAM 交替
for f in 1 2 3 4; do
  run "v87_base_fold${f}" --fold "runs/cv/fold${f}.npz"
  run "v86_sam_fold${f}"  --fold "runs/cv/fold${f}.npz" --sam-rho 0.05
done

echo ""
echo "════════════════════════════════════════════════════"
echo "T4 SAM 配对汇总 $(date '+%m-%d %H:%M:%S')"
"$PY" - <<'EOF'
import json, os
rows = [("fold0", "v83_base_fold0", "v86_sam_fold0")]
rows += [(f"fold{f}", f"v87_base_fold{f}", f"v86_sam_fold{f}") for f in range(1, 5)]
print(f"{'折':<7}{'基线':>10}{'SAM':>10}{'Δ':>10}")
print("-" * 38)
ds = []
for fold, bt, st in rows:
    v = []
    for t in (bt, st):
        p = f"runs/{t}/meta.json"
        v.append(json.load(open(p, encoding="utf-8")).get("best_auc") if os.path.exists(p) else None)
    if None in v:
        print(f"{fold:<7}{'缺':>10}{'缺':>10}{'—':>10}")
        continue
    d = v[1] - v[0]
    ds.append(d)
    print(f"{fold:<7}{v[0]:>10.4f}{v[1]:>10.4f}{d:>+10.4f}")
if ds:
    pos = sum(1 for d in ds if d > 0)
    print("-" * 38)
    print(f"  均值 Δ = {sum(ds)/len(ds):+.4f}   正号 {pos}/{len(ds)}")
    import statistics as st
    if len(ds) > 1:
        print(f"  sd = {st.stdev(ds):.4f}   SE = {st.stdev(ds)/len(ds)**0.5:.4f}")
    m = sum(ds) / len(ds)
    if m >= 0.0020 and pos >= 4:
        print("  → 通过（Δ≥+0.0020 且 ≥4/5 同号）：进融合池试上界")
    elif m >= 0.0010:
        print("  → 只记录，不占日历")
    else:
        print("  → 关闭 T4")
EOF
echo "════════════════════════════════════════════════════"
