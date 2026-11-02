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
PY="/d/ncccu_env310/Scripts/python.exe"
[ -x "$PY" ] || PY="python"
command -v "$PY" >/dev/null 2>&1 || { echo "!!! 找不到 python，改第 24 行"; exit 1; }

START_TS=$(date +%s)
END_TS=$(( START_TS + 17*3600 ))          # 启动 + 17h
# 等预训练权重落盘（download.pytorch.org 走代理会挂死，改直连 23KB/s，见 58 §4.2）
CK="C:/Users/27829/.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth"
for i in $(seq 1 240); do
  sz=$(stat -c%s "$CK" 2>/dev/null || echo 0)
  [ "$sz" -ge 21444401 ] && { echo "[等权重] effb0 就绪 $((sz/1048576))MB"; break; }
  sleep 60
done
sz=$(stat -c%s "$CK" 2>/dev/null || echo 0)
if [ "$sz" -lt 21444401 ]; then
  echo "!!! effb0 权重未就绪（$((sz/1048576))MB/20MB），队列取消，避免 torch 下载器挂死整晚（58 §4.2）" | tee -a "$PROG"
  exit 0
fi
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
    --pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --select-by auc --norm imagenet \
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
# [队员B 11/02] 跳过 r50：权重 98MB@23KB/s≈70min，且 r50@320=0.7888 为三族最弱（58 §4.3）
# run v61_B_r50_384   resnet50        384 21 && adabn v61_B_r50_384   384

# ---------------------------------------------------------------- 阶段 B：BN 族第三族
# dn121 补上"密集连接"这一形态，与我方 @320 的三族门禁对齐。
# ⚠️ 原版这里是 BiT@384 两个 seed —— 已删除：`archive/26` 用四个负证据否证过
#    （ep1/ep2 落后 0.020/0.034，逐轮增益只有 v7 的 44%；归一化、精度、lr 三个假设全否）。
#    再跑一遍 = 拿 3 小时买一个 10 天前就知道的答案。
DN="C:/Users/27829/.cache/torch/hub/checkpoints/densenet121-a639ec97.pth"
if [ "$(stat -c%s "$DN" 2>/dev/null || echo 0)" -ge 32342954 ]; then
  run v62_B_dn121_384 densenet121 384 21 && adabn v62_B_dn121_384 384
else
  note "- 跳过 dn121：权重未就绪（避免 torch 下载器挂死）"
fi

# ---------------------------------------------------------------- 阶段 C：体位分组归一化（CPU）
# `51` 说 gap 的构造项 −0.0135 全在体位（test AP 49.1% vs valid 41.1%）。
# 零 GPU、几分钟，且在你机器、你的成员上独立跑一次 —— 跨机复现比多跑一个 seed 有价值。
note ""
note "## 体位分组归一化（CPU） $(date '+%m-%d %H:%M')"
"$PY" -u tools/view_rank_norm.py --tags v40_384ema_s21 v40_384ema_s22 --size 384 2>&1 \
  | tee -a "$PROG" || note "!!! view_rank_norm 失败（CPU 实验，不影响训练）"

# ---------------------------------------------------------------- 阶段 D：按 AdaBN 分叉
note ""
note "## 分叉决策 $(date '+%m-%d %H:%M') ｜ 剩余 $(( $(sec_left)/60 ))min"
DECISION=$("$PY" - 2>/dev/null <<'PYX'
import json, os, sys, numpy as np
def best(t):
    q=f"runs/{t}/meta.json"
    return json.load(open(q)).get("best_auc") if os.path.exists(q) else None
def dd(t):
    q=f"runs/adabn_{t}_valid.npz"
    if not os.path.exists(q): return None
    z=np.load(q,allow_pickle=True); return float(z["auc_adabn"])-float(z["auc_base"])
fams=["v60_B_effb0_384","v61_B_r50_384","v62_B_dn121_384"]
for t in fams:
    b,a=best(t),dd(t)
    if b is None: print(f"  {t}: 未完成",file=sys.stderr); continue
    if a is None: print(f"  {t}: 基线 {b:.4f} ｜ AdaBN 未完成",file=sys.stderr)
    else: print(f"  {t}: 基线 {b:.4f} -> {b+a:.4f}  delta={a:+.4f}",file=sys.stderr)
vals=[v for v in (dd(t) for t in fams) if v is not None]
amax=max(vals) if vals else -9.0
print("ADABN_STRONG" if amax>=0.010 else ("ADABN_WEAK" if amax>=0.003 else "ADABN_NULL"))
PYX
)
note "- AdaBN 最大 delta -> 分支 **$DECISION**"

case "$DECISION" in
  ADABN_STRONG)
    note "- delta >= +0.010: 最优族 @384 补 2 seed + AdaBN，然后停"
    run v64_B_effb0_s7   efficientnet_b0 384 7  && adabn v64_B_effb0_s7  384
    run v65_B_effb0_s22  efficientnet_b0 384 22 && adabn v65_B_effb0_s22 384
    ;;
  ADABN_WEAK)
    note "- +0.003~+0.010: 只补 1 个 bs=32 对照（排除小 batch 压低），然后停"
    ok_time && "$PY" -u code/train.py \
      --data-root data/raw/cxr_first --pack data/pack384 \
      --model efficientnet_b0 --img-size 384 --batch-size 32 \
      --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
      --pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --select-by auc --norm imagenet \
      --ema --ema-decay 0.999 --seed 21 --save-last 10 --tag v64_B_effb0_bs32 \
      2>&1 | tee "runs/v64_B_effb0_bs32.log"
    adabn v64_B_effb0_bs32 384
    ;;
  *)
    note "- AdaBN 判负 -> **不空转**，队列结束。剩余时间去做 B1/B3/B5 那些零 GPU 的活。"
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
