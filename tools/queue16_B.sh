#!/usr/bin/env bash
# 队列 16-B：队员 B 的夜间队列（384 口径，19h 窗口，现在就能开跑）
#
# 派发：2026-11-02 18:40 ｜ 依据 `56-队员B-今晚启动指令.md`
#
# 单变量纪律：除 --model 外，逐字照抄你的 `v40_384ema_s21`（= 0.7997@ep7）
#   pack384 / 384px / bs16 / 10ep / warmup1 / lr2e-4 / wd1e-3 / dropout0.15 /
#   **EMA 0.999** / norm imagenet / select-by auc
#   → 单模分可与 **0.7989 (s21) / 0.7997 (s22)** 直接比
#
# 两条主线（与我方 @320 互补，不重复）
#   A. BN 族 @384（effb0、r50）+ AdaBN —— 与我方 @320 门禁做**跨机跨尺寸双确认**
#   B. BiT-R50x1 IN-21K @384 两 seed —— 这个模型历史上**只跑过 1~2 轮**（0.7475/0.7581），
#      **从未收敛**。GroupNorm + IN-21K（14M 预训练图），是最可能抬均值的一条。
#
# 硬约束
#   · **到点自停**：按"启动时刻 + 17h"设 deadline，每 run 前检查，14:00 前一定空出机器
#   · 单 run 失败不中断，进度写 runs/night_progress_B.md
#   · 全部 --save-last 10（可按中间轮次取权重）
#
# 用法
#   bash tools/queue16_B.sh

set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="python"
command -v "$PY" >/dev/null 2>&1 || { echo "!!! 找不到 python，改第 24 行"; exit 1; }

START_TS=$(date +%s)
END_TS=$(( START_TS + 17*3600 ))          # 启动 + 17h
PROG=runs/night_progress_B.md
[ -f "$PROG" ] || echo "# 队员B 夜间队列进度（queue16-B）" > "$PROG"

for f in data/pack384/train.npy data/pack384/valid.npy; do
  [ -f "$f" ] || { echo "!!! 缺 $f —— 你的 pack384 路径不同就先改第 51 行"; exit 1; }
done

sec_left() { echo $(( END_TS - $(date +%s) )); }
note() { echo "$*" | tee -a "$PROG" >&2; }
ok_time() { [ "$(sec_left)" -ge 900 ] || { echo "!!! 剩余不足 15min，停止排新任务" >&2; return 1; }; }

run() {
  local tag="$1" model="$2" size="$3" seed="$4"
  ok_time || return 1
  note ""
  note "### START \`$tag\` ($model @${size} s${seed}) $(date '+%m-%d %H:%M') ｜ 剩余 $(( $(sec_left)/60 ))min"
  "$PY" -u code/train.py \
    --data-root data/raw/cxr_first --pack "data/pack${size}" \
    --model "$model" --img-size "$size" --batch-size 16 \
    --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
    --pos-weight auto --dropout 0.15 --select-by auc --norm imagenet \
    --ema --ema-decay 0.999 --seed "$seed" --save-last 10 --tag "$tag" 2>&1 \
    | tee "runs/$tag.log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then note "!!! \`$tag\` 退出码 $rc —— 跳过"; return 1; fi
  "$PY" - "$tag" >> "$PROG" 2>&1 <<'PYEOF'
import json, sys
tag = sys.argv[1]
j = json.load(open(f"runs/{tag}/meta.json"))
h = [x.get("auc_study") for x in j.get("history", [])]
print(f"- best **{j.get('best_auc',0):.4f}@ep{j.get('best_epoch')}** ｜ 曲线 "
      + " ".join("%.4f" % v for v in h if v is not None))
print("- 对照你的 v40 基线：s21=0.7989 / s22=0.7997")
PYEOF
  note "### OK \`$tag\` $(date '+%m-%d %H:%M') ｜ 剩余 $(( $(sec_left)/60 ))min"
}

adabn() {
  local tag="$1" size="$2"
  ok_time || return 1
  note "### AdaBN \`$tag\` @${size}"
  "$PY" -u tools/bn_adapt.py --tag "$tag" --size "$size" \
    --out "runs/adabn_${tag}_valid.npz" 2>&1 | tee -a "runs/$tag.log" \
    | grep -E "基线|AdaBN|结论|失败" | tee -a "$PROG"
}

# ---------------------------------------------------------------- 阶段 A：BN 族 @384
# 与我方 @320 同一假设、不同尺寸不同机器 → 双向确认
run v60_B_effb0_384 efficientnet_b0 384 21 && adabn v60_B_effb0_384 384
run v61_B_r50_384   resnet50        384 21 && adabn v61_B_r50_384   384

# ---------------------------------------------------------------- 阶段 B：BiT @384
run v62_B_bit384_s21 resnetv2_50x1_bit 384 21
run v63_B_bit384_s22 resnetv2_50x1_bit 384 22

# ---------------------------------------------------------------- 阶段 C：分叉
note ""
note "## 分叉决策 $(date '+%m-%d %H:%M') ｜ 剩余 $(( $(sec_left)/60 ))min"
DECISION=$("$PY" - 2>/dev/null <<'PYEOF'
import json, os, numpy as np
def best(t):
    p=f"runs/{t}/meta.json"
    return json.load(open(p)).get("best_auc") if os.path.exists(p) else None
def d(t):
    p=f"runs/adabn_{t}_valid.npz"
    if not os.path.exists(p): return None
    z=np.load(p,allow_pickle=True); return float(z["auc_adabn"])-float(z["auc_base"])
bits=[v for v in [best("v62_B_bit384_s21"),best("v63_B_bit384_s22")] if v]
bmax=max(bits) if bits else 0.0
ads=[v for v in [d("v60_B_effb0_384"),d("v61_B_r50_384")] if v is not None]
amax=max(ads) if ads else -9.0
import sys; print(f"bit_max={bmax:.4f} ada_max={amax:+.4f}",file=sys.stderr)
if bmax>=0.803: print("BIT_STRONG")
elif bmax>=0.790: print("BIT_MID")
elif amax>=0.010: print("ADABN_STRONG")
else: print("FALLBACK")
PYEOF
)
note "- BiT 最好 / AdaBN 最大 Δ → 分支 **$DECISION**"

case "$DECISION" in
  BIT_STRONG)
    note "- 执行：BiT@384 补 2 seed + BiT@320 补 1 seed"
    run v64_B_bit384_s7  resnetv2_50x1_bit 384 7
    run v65_B_bit384_s99 resnetv2_50x1_bit 384 99
    run v66_B_bit320_s21 resnetv2_50x1_bit 320 21
    ;;
  BIT_MID)
    note "- 执行：BiT 补 3 seed（先确认收敛点，再谈融合）"
    run v64_B_bit384_s7  resnetv2_50x1_bit 384 7
    run v65_B_bit384_s99 resnetv2_50x1_bit 384 99
    run v66_B_bit384_s42 resnetv2_50x1_bit 384 42
    ;;
  ADABN_STRONG)
    note "- 执行：BN 族最优族 @384 补 3 seed + AdaBN"
    run v64_B_effb0_s7   efficientnet_b0 384 7  && adabn v64_B_effb0_s7  384
    run v65_B_effb0_s22  efficientnet_b0 384 22 && adabn v65_B_effb0_s22 384
    run v66_B_effb0_s99  efficientnet_b0 384 99 && adabn v66_B_effb0_s99 384
    ;;
  *)
    note "- 执行：BiT@384 补 2 seed + dn121@384 一次（多骨干覆盖）"
    run v64_B_bit384_s7   resnetv2_50x1_bit 384 7
    run v65_B_bit384_s99  resnetv2_50x1_bit 384 99
    run v66_B_dn121_384   densenet121      384 21 && adabn v66_B_dn121_384 384
    ;;
esac

note ""
note "## 队列结束 $(date '+%m-%d %H:%M')"
"$PY" - 2>&1 <<'PYEOF' | tee -a "$PROG"
import json, os, glob
print("\n| run | model | size | best@ep | 轮数 |")
print("|---|---|---|---:|---:|")
for p in sorted(glob.glob("runs/v6[0-9]_B_*/meta.json")):
    j=json.load(open(p)); a=j.get("args",{})
    tag=os.path.basename(os.path.dirname(p))
    n=len(j.get("history",[]))
    print(f"| `{tag}` | {a.get('model')} | {a.get('img_size')} | "
          f"**{j.get('best_auc',0):.4f}@ep{j.get('best_epoch')}** | {n} |")
print("\n对照：你的 v40_384ema_s21=0.7989 / s22=0.7997")
PYEOF
