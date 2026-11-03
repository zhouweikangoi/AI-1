#!/usr/bin/env bash
# queue26：T3 朝向辅助头（PatientOrientation）的 5 折配对网格
#
# 前提
# ----
# T2（体位辅助头 --aux-view 0.2）只能算"记录档"：OOF +0.0012、正号 3/5，
# 且只有内部折一把尺子（84 号已证改机制时内部折不可信）。
# T3 换了标签：ViewPosition（AP/PA/LATERAL/LL）→ PatientOrientation（Recumbent/Erect）。
#   · 两者相关但不等价：床旁 AP 多为卧位、体检 PA 多为立位，但 LATERAL 立卧都有
#   · 分布（train）：Erect 23651 / Recumbent 3386 / 空 3307
#   · 代码：data.py 一直解析这列却从未进模型，本脚本是它第一次进模型
#   · 头推理时丢弃，部署不需要外部输入 → 零合规风险
#
# 对照
# ----
#   fold0 → v83_base_fold0 = 0.8073（已存在）
#   fold1–4 → v87_base_fold1..4（由 queue25 产出，与 T4 共用，不重复跑）
#
# 判据（68b，不放宽）
#   Δ_OOF ≥ +0.0020 且 ≥4/5 折同号 → 通过，进融合池试上界
#   +0.0010 ~ +0.0020              → 只记录
#   < +0.0010 或符号乱             → 关闭 T3
#
# 成本：单折 36min × 5 = 3h（辅助头不增加前向，墙钟与 v83 一致）
# 启动条件：等 queue25（T4 SAM 网格）跑完 —— 8GB 卡跑不了两个训练

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="python"
[ -f data/pack320/train_index.csv ] || { echo "!! 缺 data/pack320"; exit 1; }

# ---- 等 T4 结束（最多 12h）。只认日志收尾行，不看进程 ----
# ⚠️ 2026-11-03 14:26 事故：第一版用 `pgrep -f queue25_sam_grid` 判活，
# 但 queue25 是由上层任务管理器启动的，本 shell 的 pgrep 看不到它 →
# 判定"进程已不在" → T3 在 T4 还跑着（GPU 88%、3.5GB）时就开跑，两个训练抢同一张 8GB 卡。
# 已 kill 干净（exit 137）。教训：**跨任务启动的子进程不能靠 pgrep 判活，只认产物/日志**。
echo "[等待] queue25（T4 SAM 网格）收尾… $(date '+%H:%M:%S')"
WAITED=0
for i in $(seq 1 144); do
  if grep -q "T4 SAM 配对汇总" runs/queue25.log 2>/dev/null; then
    echo "[等待] queue25 已收尾（第 ${i} 次检查，等了 ${WAITED} 分钟）"
    break
  fi
  # 卡死保护：queue25.log 40 分钟没更新且没写收尾行 → 明确报出来，别装没事
  if [ $((i % 8)) -eq 0 ] && [ ! -z "$(find runs/queue25.log -mmin +40 2>/dev/null)" ]; then
    echo "  [警告 $(date '+%H:%M')] queue25.log 已 40min 无更新且无收尾行 —— 可能卡死，人工检查"
  fi
  if [ $((i % 6)) -eq 0 ]; then echo "  [心跳 $(date '+%H:%M')] 仍在等 T4，已等 ${WAITED} 分钟"; fi
  sleep 300
  WAITED=$((WAITED + 5))
done
if ! grep -q "T4 SAM 配对汇总" runs/queue25.log 2>/dev/null; then
  echo "!!! 等满 12h 仍无收尾行 —— 中止，不冒险并发占卡"
  exit 8
fi

# ---- 与 v83 逐字相同，唯一差异：--aux-orient / --fold / --tag ----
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
  --aux-orient 0.2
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
  if grep -qE "loss=(nan|inf)|AUCStudy=0\.[0-4]" "runs/${tag}.log" 2>/dev/null; then
    echo "!!! $tag 发散，中止网格"
    exit 9
  fi
}

for f in 0 1 2 3 4; do
  run "v88_orient_fold${f}" --fold "runs/cv/fold${f}.npz"
done

echo ""
echo "════════════════════════════════════════════════════"
echo "T3 朝向辅助头 配对汇总 $(date '+%m-%d %H:%M:%S')"
"$PY" - <<'EOF'
import json, os, statistics as st
rows = [("fold0", "v83_base_fold0", "v88_orient_fold0")]
rows += [(f"fold{f}", f"v87_base_fold{f}", f"v88_orient_fold{f}") for f in range(1, 5)]
print(f"{'折':<7}{'基线':>10}{'朝向头':>10}{'Δ':>10}")
print("-" * 40)
ds = []
for fold, bt, tt in rows:
    v = []
    for t in (bt, tt):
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
    m = sum(ds) / len(ds)
    print("-" * 40)
    print(f"  均值 Δ = {m:+.4f}   正号 {pos}/{len(ds)}")
    if len(ds) > 1:
        print(f"  sd = {st.stdev(ds):.4f}   SE = {st.stdev(ds)/len(ds)**0.5:.4f}")
    if m >= 0.0020 and pos >= 4:
        print("  → 通过：进融合池试上界（≥0.8125 才算有信号）")
    elif m >= 0.0010:
        print("  → 只记录，不占日历")
    else:
        print("  → 关闭 T3")
EOF
echo "════════════════════════════════════════════════════"
