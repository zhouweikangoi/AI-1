#!/usr/bin/env bash
# queue24：补 2×2 缺格 —— fold1 的「无 MIL」基线（队长 2026-11-03 14:10 批准）
#
# 为什么要这一格
# --------------
# 84 号用 n=3 得出「内部折偏移随改动幅度放大」（−0.0076 → −0.0145 → −0.0201），
# 队员B 在 85 号指出这个推断在 n=3 条件下分不开「改动」与「折」：
#   · MIL 两折的偏移差 0.0056
#   · v7 同 config 五折 sd=0.0058、极差 0.0128
#   · 且 v84 内部 0.8112 正好落在五折最高那档（v7 fold1=0.8056 也是最高）
# → 换成「常数 −0.012 ± 0.006」同样能解释这三个点。
#
# 补上这格后，2×2 齐了，可以把「折」与「改动」分开：
#
#              | fold0        | fold1
#   无 MIL     | v83 ✅ 0.8073 | ★ 本脚本 v85
#   有 MIL     | v82 ✅ 0.8075 | v84 ✅ 0.8112
#
# 判据（写死，跑完直接套）
# ------------------------
#   Δ_改动(fold1) = v84 − v85        ← fold1 上的 MIL 增量
#   Δ_折(MIL)     = v84 − v82        ← 同一 MIL 下 fold1 比 fold0 高多少
#   Δ_折(无MIL)   = v85 − v83        ← 同一无 MIL 下 fold1 比 fold0 高多少
#
#   · 若 Δ_折(无MIL) ≈ Δ_折(MIL) ≈ +0.004  → **折效应**，84 号的「偏移随改动放大」不成立
#   · 若 Δ_折(MIL) − Δ_折(无MIL) ≥ +0.003  → **改动效应**，84 号成立
#   · 若 Δ_改动(fold1) ≈ +0.000（同 fold0 的 +0.0002）→ MIL 在两折都无增益，T1 判死更硬
#
# 参数整块复用 queue23 的 COMMON，唯一差异：去掉 --study-mil、--fold 换 fold1、tag 换 v85。
# 88 分钟（v84 实测 10 轮 2160s）。

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="python"
[ -f data/pack320/manifest.json ] || { echo "!! 缺 data/pack320，先确认 pack 在位"; exit 1; }
[ -f runs/cv/fold1.npz ] || { echo "!! 缺 runs/cv/fold1.npz"; exit 1; }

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

TAG=v85_base_fold1
echo "════════════════════════════════════════════════════"
echo "▶ START $(date '+%m-%d %H:%M:%S')  $TAG（fold1，无 --study-mil）"
echo "════════════════════════════════════════════════════"
"$PY" -u code/train.py "${COMMON[@]}" --fold runs/cv/fold1.npz --tag "$TAG" 2>&1 \
  | tee "runs/${TAG}.log" | tail -3
RC=${PIPESTATUS[0]}
echo "▶ END   $(date '+%m-%d %H:%M:%S')  $TAG  rc=$RC"

echo ""
echo "════════════════════════════════════════════════════"
echo "2×2 汇总 $(date '+%m-%d %H:%M:%S')"
"$PY" - <<'EOF'
import json, os
cell = [("无 MIL", "fold0", "v83_base_fold0"), ("无 MIL", "fold1", "v85_base_fold1"),
        ("有 MIL", "fold0", "v82_mil_fold0"), ("有 MIL", "fold1", "v84_mil_fold1")]
d = {}
for kind, fold, tag in cell:
    p = f"runs/{tag}/meta.json"
    if os.path.exists(p):
        m = json.load(open(p, encoding="utf-8"))
        d[(kind, fold)] = m.get("best_auc")
        print(f"  {kind:<7}{fold}  {tag:<18} 内部折 {m.get('best_auc'):.4f}  ep{m.get('best_epoch')}  {m.get('best_weights')}")
    else:
        print(f"  {kind:<7}{fold}  {tag:<18} —— 缺")
print()
try:
    d_f1 = d[("有 MIL", "fold1")] - d[("无 MIL", "fold1")]
    d_f0 = d[("有 MIL", "fold0")] - d[("无 MIL", "fold0")]
    dk_mil = d[("有 MIL", "fold1")] - d[("有 MIL", "fold0")]
    dk_no = d[("无 MIL", "fold1")] - d[("无 MIL", "fold0")]
    print(f"  Δ_改动(fold0) = {d_f0:+.4f}   Δ_改动(fold1) = {d_f1:+.4f}")
    print(f"  Δ_折(无MIL)   = {dk_no:+.4f}   Δ_折(MIL)     = {dk_mil:+.4f}")
    print(f"  Δ_折(MIL) − Δ_折(无MIL) = {dk_mil - dk_no:+.4f}")
    print()
    if abs(dk_mil - dk_no) < 0.003:
        print("  → 折效应主导：84 号『偏移随改动放大』在 n=4 下不成立")
    else:
        print("  → 改动效应确实存在，84 号成立")
except KeyError:
    print("  2×2 未齐，无法算 Δ")
EOF
echo "════════════════════════════════════════════════════"
