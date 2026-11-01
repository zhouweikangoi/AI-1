#!/usr/bin/env bash
# ============================================================================
# queue11：容量轴（唯一没测过的方向）
#
# 背景：到 2026-11-02 06:30，单模型侧 7 条腿全部判死
#   （448 分辨率 / 强度增强 / Mixup / 超参 / 轮数 / pad / crop_lo），
#   融合侧也被"100ms 一条、2~3 前向"卡死：41 个成员两两/三三枚举，
#   最强 2 前向 0.8104、最强 3 前向 0.8115（+0.0011，读不出）。
#
# 于是只剩一条没动过的轴：**骨干容量**。
# 全项目 41 个 run 的骨干只有 convnext_tiny(28M) / r50 / b0 / BiT-R50，
# convnext_small(50M) 与 convnext_base(89M) 的代码路径存在（code/model.py）
# 但**一次都没训过**。预训练是 torchvision IMAGENET1K_V1，通用自然图像，
# 规则第 1 条合规（已登记在 model.py 文件头与 09 号 §4.7）。
#
# 先验：不确定。数据集只有 18513 图 / 10 轮，我们本来就过拟合
#   （v7 loss 0.72→0.36，AUC 在第 6 轮就掉头），加大容量可能更糟；
#   但 EMA + dropout 0.15 + 裁剪增强都在，仍有"更强的特征"这一可能。
#   期望值我按 ±0.005 计，不是"救命牌"，是"把最后一条轴量掉"。
#
# 配方与 v31_384ema_auc（0.8063，现役最强单模）逐字相同，**唯一变量 = 骨干**。
# batch 按显存折半（8GB：cnxT@384 用 bs16 占 4.9GB，small 参数量 1.8x）。
# ============================================================================
set -u
cd "$(dirname "$0")/.." || exit 1

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
"$PY" -c "import torch" || { echo "!!! 解释器无 torch"; exit 1; }

run_one () {
  local TAG="$1"; local MODEL="$2"; shift 2
  local LOG="runs/$TAG.log"
  echo ""
  echo "=== START $TAG ($MODEL) $(date '+%m-%d %H:%M:%S') ==="
  if ! "$PY" -u code/train.py "$@" --model "$MODEL" --tag "$TAG" > "$LOG" 2>&1; then
    echo "!!! FAIL $TAG --- tail ---"
    tail -20 "$LOG"
    return 1
  fi
  # 硬校验：meta 里的 model 必须真的是新骨干，否则等于又训了一个 cnxT
  grep -q "\"model\": \"$MODEL\"" "runs/$TAG/meta.json" || {
    echo "!!! $TAG 的 meta.model 不是 $MODEL —— 骨干没换，作废"; return 1; }
  grep -o '"best_auc": [0-9.]*'  "runs/$TAG/meta.json" | tail -1
  grep -o '"best_epoch": [0-9]*' "runs/$TAG/meta.json" | tail -1
  echo "=== OK $TAG $(date '+%H:%M:%S') ==="
}

COMMON="--data-root data/raw/cxr_first --epochs 10 --warmup-epochs 1 --lr 2e-4 \
--weight-decay 1e-3 --pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 \
--pack data/pack448 --select-by auc --seed 42 --ema --ema-decay 0.999 --save-last 2"

# ---- v41：convnext_small @384，与 v31_384ema_auc 逐字配对 ----
run_one v41_cnxS_384_ema convnext_small --img-size 384 --batch-size 8 $COMMON

# ---- v42：同一骨干换 seed，给融合提供"同族不同 basin"的第二个点 ----
#   （soup 已证同族不同 seed 不能平均权重，但**概率**融合可以，且这是唯一还在涨的东西）
run_one v42_cnxS_384_ema_s7 convnext_small --img-size 384 --batch-size 8 \
  $(echo "$COMMON" | sed 's/--seed 42/--seed 7/')

# ============================================================================
echo ""
echo "=== 汇总 $(date '+%m-%d %H:%M:%S') ==="
"$PY" - <<'EOF'
import json, os
rows = []
for t in ("v31_384ema_auc", "v41_cnxS_384_ema", "v42_cnxS_384_ema_s7"):
    p = "runs/%s/meta.json" % t
    if not os.path.exists(p):
        print("%-24s (无)" % t); continue
    j = json.load(open(p))
    rows.append((j["best_auc"], t, j.get("args", {}).get("model"), j["best_epoch"]))
for a, t, m, e in sorted(rows, reverse=True):
    print("%-24s %-16s best=%.4f@ep%d" % (t, m, a, e))
if len(rows) > 1:
    base = [r for r in rows if r[1] == "v31_384ema_auc"]
    if base:
        for a, t, m, e in rows:
            if t != "v31_384ema_auc":
                print("  Δ(%s - cnxT) = %+.4f" % (t, a - base[0][0]))
print("\n门槛：配对 2sd ≈ 0.012（44 §4）。|Δ|<0.006 读不出。")
EOF
echo "=== 队列结束 $(date '+%m-%d %H:%M:%S') ==="
