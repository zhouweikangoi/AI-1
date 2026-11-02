#!/usr/bin/env bash
# 队列 16（夜间 14h，00:00 → 13:20）：BN 族 AdaBN 门禁 + BiT 完整收敛
#
# 为什么是这个组合（2026-11-02 18:30 订正 `55`）
# ----------------------------------------------
# 拿到真实耗时与历史分数后，昨晚排期里有两处必须改：
#   1) `convnext_base@320` 已经跑完 10 轮 = 0.7997 < tiny 0.8054（v21）
#      → "分支 C：跑 base 看容量上限" 是错的，容量轴已有答案，删掉。
#   2) `BiT-R50x1 IN-21K` 的历史分数 0.7475 / 0.7581 都是 **只跑 1~2 轮**的读数，
#      **从未收敛过**。它是唯一"结论建立在未完成曲线上"的候选，且
#      GroupNorm（0 BN，bs 无关）+ IN-21K（14M 预训练图，12× IN-1K）。
#      → 14h 窗口真正该投的是它，不是 BN 族。
#
# 两条主线
#   A. BN 族 AdaBN 门禁（前 1h50m，三族）—— 回答"通道级统计量错位是不是 gap 的一部分"
#      · effb0@320 历史 10 轮 = 0.7954、r50@320 = 0.7888 → 单模已注定低于 0.8054，
#        所以这里只看 **AdaBN 的 Δ**，不看单模分。Δ ≥ +0.010 才有救（0.795+0.010 ≈ 0.805）。
#   B. BiT 收敛（后 6.5h，@320 两 seed + 归一化对照 + @384 两 seed）
#
# 硬约束
#   · **到点自停**：脚本按"启动时刻 + 13h20m"设 deadline，每 run 前检查。
#     14:00 你要用机器，留 40min 收尾。
#   · 单 run 失败不中断（记录后继续），全部写 runs/night_progress.md。
#   · LD 全程 `--save-last 10`，便于按中间轮次取权重（此前若干结论因只存 best 而无法复算）。
#
# 用法（**00:00 由队长确认后**执行，不要提前）
#   bash tools/queue16_night.sh
#   bash tools/queue16_night.sh --probe   # 只跑前 3 个门禁（约 1h50m）后停，用于白天验证

set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || { echo "!!! 找不到解释器 $PY"; exit 1; }

START_TS=$(date +%s)
END_TS=$(( START_TS + 13*3600 + 20*60 ))     # 启动 + 13h20m
PROBE=0
[ "${1:-}" = "--probe" ] && PROBE=1

PROG=runs/night_progress.md
[ -f "$PROG" ] || echo "# 夜间队列进度（queue16）" > "$PROG"

sec_left() { echo $(( END_TS - $(date +%s) )); }

note() { echo "$*" | tee -a "$PROG" >&2; }

ok_time() {
  local left; left=$(sec_left)
  if [ "$left" -lt 600 ]; then
    echo "!!! 剩余 $((left/60))min < 10min，停止排新任务" >&2
    return 1
  fi
  return 0
}

# ---------------------------------------------------------------- 训练
# run <tag> <model> <size> <seed> <norm> ; 之后可选 adabn
run() {
  local tag="$1" model="$2" size="$3" seed="$4" norm="${5:-imagenet}"
  ok_time || return 1
  local left; left=$(sec_left)
  echo "" | tee -a "$PROG"
  note "### START \`$tag\` ($model @${size} s${seed} norm=$norm) $(date '+%m-%d %H:%M') ｜ 剩余 $((left/60))min"

  "$PY" -u code/train.py \
    --data-root data/raw/cxr_first --pack "data/pack${size}" \
    --model "$model" --img-size "$size" --batch-size 16 \
    --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
    --pos-weight auto --dropout 0.15 --select-by auc --norm "$norm" \
    --seed "$seed" --save-last 10 --tag "$tag" 2>&1 | tee "runs/$tag.log"

  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    note "!!! \`$tag\` 训练退出码 $rc —— 跳过，继续下一个"
    return 1
  fi
  "$PY" - "$tag" >> "$PROG" 2>&1 <<'PYEOF'
import json, sys
tag = sys.argv[1]
j = json.load(open(f"runs/{tag}/meta.json"))
h = [x.get("auc_study") for x in j.get("history", [])]
print(f"- best **{j.get('best_auc',0):.4f}@ep{j.get('best_epoch')}** ｜ 曲线 "
      + " ".join("%.4f" % v for v in h if v is not None))
PYEOF
  note "### OK \`$tag\` $(date '+%m-%d %H:%M') ｜ 剩余 $(( $(sec_left) / 60 ))min"
  return 0
}

# adabn <tag> <size>
adabn() {
  local tag="$1" size="$2"
  ok_time || return 1
  note "### AdaBN \`$tag\` @${size} $(date '+%m-%d %H:%M')"
  "$PY" -u tools/bn_adapt.py --tag "$tag" --size "$size" \
    --out "runs/adabn_${tag}_valid.npz" 2>&1 | tee -a "runs/$tag.log" \
    | grep -E "基线|AdaBN|结论|失败" | tee -a "$PROG"
  return 0
}

# ============================================================ 阶段 A：BN 族门禁
# 三族都跑，因为"AdaBN 有效"需要不止一族确认（单族的正增益可能是该族偶发）
run v50_effb0_320 efficientnet_b0 320 42 && adabn v50_effb0_320 320
run v51_r50_320   resnet50        320 42 && adabn v51_r50_320   320
[ "$PROBE" -eq 0 ] && { run v52_dn121_320 densenet121 320 42 && adabn v52_dn121_320 320; }

[ "$PROBE" -eq 0 ] || { note "--- --probe 模式，门禁跑完即停 ---"; exit 0; }

# ============================================================ 阶段 B：BiT 收敛
# @320：与 v27（2 轮 0.7475）同尺寸，可比"到底能到多少"
run v53_bit320_s42      resnetv2_50x1_bit 320 42
run v54_bit320_s7       resnetv2_50x1_bit 320 7
# 归一化对照：model.py 注明"BiT 官方用 mean=std=0.5，本项目统一 IMAGENET 未验证"
# → 这是唯一还没做过单变量验证的配方自由度，一个 run 就能结清
run v55_bit320_s42_bitn resnetv2_50x1_bit 320 42 bit

# @384：BiT 的重度计算，但尺度与 tiny@384 家族对齐，便于与现有最强成员融合
run v56_bit384_s42 resnetv2_50x1_bit 384 42

# ============================================================ 阶段 C：按结果分叉
note ""
note "## 分叉决策 $(date '+%m-%d %H:%M') ｜ 剩余 $(( $(sec_left) / 60 ))min"
DECISION=$("$PY" - <<'PYEOF'
import json, os, glob, numpy as np
def best(tag):
    p = f"runs/{tag}/meta.json"
    if not os.path.exists(p): return None
    return json.load(open(p)).get("best_auc")
def adelta(tag):
    p = f"runs/adabn_{tag}_valid.npz"
    if not os.path.exists(p): return None
    d = np.load(p, allow_pickle=True)
    return float(d["auc_adabn"]) - float(d["auc_base"])

bit = {t: best(t) for t in ["v53_bit320_s42","v54_bit320_s7","v53_bit320_s42"]}
bit_v = [v for v in bit.values() if v]
bit_max = max(bit_v) if bit_v else 0.0
ada = {t: adelta(t) for t in ["v50_effb0_320","v51_r50_320","v52_dn121_320"]}
ada_v = [v for v in ada.values() if v is not None]
ada_max = max(ada_v) if ada_v else -9.0
print(f"bit_max={bit_max:.4f} ada_max={ada_max:+.4f}", file=__import__("sys").stderr)
if bit_max >= 0.803:   print("BIT_STRONG")
elif bit_max >= 0.790: print("BIT_MID")
elif ada_max >= 0.010: print("ADABN_STRONG")
else:                  print("FALLBACK")
PYEOF
)
note "- BiT 最好 / AdaBN 最大 Δ → 分支 **$DECISION**"

case "$DECISION" in
  BIT_STRONG)
    # BiT 已接近/超过 tiny：补 seed 凑融合成员（GroupNorm + IN-21K，与 LN 族异构度最高）
    note "- 执行：BiT@320 补 2 seed + BiT@384 补 1 seed"
    run v57_bit320_s21 resnetv2_50x1_bit 320 21
    run v58_bit320_s99 resnetv2_50x1_bit 320 99
    run v59_bit384_s7  resnetv2_50x1_bit 384 7
    ;;
  BIT_MID)
    # BiT 有用但不够强：优先补 @384（尺度互补比 seed 更有信息量）
    note "- 执行：BiT 补 @384 两 seed + @320 一 seed"
    run v57_bit384_s21 resnetv2_50x1_bit 384 21
    run v58_bit384_s99 resnetv2_50x1_bit 384 99
    run v59_bit320_s21 resnetv2_50x1_bit 320 21
    ;;
  ADABN_STRONG)
    # BN 族的 AdaBN 是真机制：凑多 seed，看能不能靠 AdaBN 追上 tiny
    note "- 执行：BN 族最优族补 3 seed（用 AdaBN 版参与融合）"
    run v57_effb0_s7   efficientnet_b0 320 7  && adabn v57_effb0_s7  320
    run v58_effb0_s21  efficientnet_b0 320 21 && adabn v58_effb0_s21 320
    run v59_effb0_s99  efficientnet_b0 320 99 && adabn v59_effb0_s99 320
    ;;
  *)
    # 全灭：BiT 与 BN 族都没戏 → 转"多 seed 异构融合"，这是唯一还剩的自由度
    note "- 执行：BiT@320 补 2 seed（即使单模弱，异构度最高，值得验融合）"
    run v57_bit320_s21 resnetv2_50x1_bit 320 21
    run v58_bit320_s99 resnetv2_50x1_bit 320 99
    ;;
esac

# ============================================================ 收尾
note ""
note "## 队列结束 $(date '+%m-%d %H:%M')"
"$PY" - 2>&1 <<'PYEOF' | tee -a runs/night_progress.md
import json, os, glob
print("\n| run | model | size | best@ep | 备注 |")
print("|---|---|---|---:|---|")
for p in sorted(glob.glob("runs/v5[0-9]_*/meta.json")):
    j = json.load(open(p)); a = j.get("args", {})
    tag = os.path.basename(os.path.dirname(p))
    h = [x.get("auc_study") for x in j.get("history", [])]
    tail = "未收敛(仅%d轮)" % len(h) if len(h) < 10 else ""
    print(f"| `{tag}` | {a.get('model')} | {a.get('img_size')} | "
          f"**{j.get('best_auc',0):.4f}@ep{j.get('best_epoch')}** | {tail} |")
print("\n对照：v7_cnxT_320_light = 0.8054@ep7（本地单模基准）")
PYEOF
