#!/usr/bin/env bash
# 队列 16（夜间，00:00 → 13:20）：BN 族 AdaBN 门禁 + 体位分组归一化
#
# ⚠️ 2026-11-02 18:50 **重大订正**：本脚本原版有 5 个 BiT run，全部删除。
# ------------------------------------------------------------------------
# 做文档清理时翻 archive 才发现 `26-BiT-M接入与单变量验证`（10-31）已经给 BiT 做过完整实验：
#   A  (BiT@320, 10轮日程)  ep1 0.7360 / ep2 0.7475，逐轮增益只有 v7 的 44%，
#       差距从 −0.0197 **扩大**到 −0.0346 → ep2 即判死（不是"没跑完"，是"斜率不够"）
#   A1 (--norm bit)         ep1 只 +0.0001 → 归一化假设否证（我今晚本来还要重跑这个）
#   A2 (bf16)               ep1 −0.0020 → 精度假设否证
#   A3 (lr 1e-4)            ep2 0.7581（+0.0106），仍落后 v7 0.024，外推 ≈0.78 → 止损
#   同族先验：v13（cnxt + IN-12K）0.7995 < v7 0.8054，轨迹同形
#   台账 1389 行：模型侧 7 次正交改动，**首项就是 v13 强预训练** → BiT 是第 8 次撞同一堵墙
# → 原脚本的 v53/v54/v55/v56/v57/v58/v59 全部是重复劳动。已删。
#
# 删掉 BiT 后，今晚真正没被否证过的东西只剩两件：
#
#   A. **BN 族 AdaBN**（`54`/`55`）—— 唯一机理级新方向。
#      注意：BN 族单模已有答案（effb0 0.7954 / r50 0.7888），所以**不看单模分，只看 Δ**。
#      Δ ≥ +0.010 才值得继续（0.795 + 0.010 ≈ v7 的 0.8054）。
#
#   B. **体位分组归一化**（工具 `tools/view_rank_norm.py`，CPU，几分钟，不占训练队列）
#      gap 的构造项 −0.0135 就来自体位（test AP 49.1% vs valid 41.1%）。
#      若按"模型自己预测的体位"分组做组内 rank 归一化能提升 valid AUC，
#      那就是**直接对着构造项**的解法，且不需要训练、不需要 test 标签。
#      合规边界见 `09` 第 5 条与 `37`（37 封的是**用 test 体位构成做训练选优**，不是这个）。
#
# 硬约束
#   · **到点自停**：启动时刻 + 13h20m，每 run 前检查。14:00 你要用机器。
#   · **无效就不空转**：门禁若判负，队列直接结束并把 GPU 让出来 —— 不再拿 12 小时
#     去跑已知答案（这是今天第三次犯"不查否决清单"的错，不该有第四次）。
#   · 单 run 失败不中断；进度写 runs/night_progress.md。
#
# 用法（**00:00 由队长确认后**执行）
#   bash tools/queue16_night.sh              # 全流程
#   bash tools/queue16_night.sh --probe      # 只跑门禁（约 1h50m）后停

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
    --pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --select-by auc --norm "$norm" \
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

# ============================================================ 阶段 B：体位分组归一化（CPU，不占 GPU）
# gap 的构造项 −0.0135 全部来自体位（test AP 49.1% vs valid 41.1%）。
# 这个实验几分钟，且不需要训练、不需要 test 标签 —— 先拿到结论再谈要不要训练。
note ""
note "## 体位分组归一化（CPU） $(date '+%m-%d %H:%M')"
"$PY" -u tools/view_rank_norm.py 2>&1 | tee -a "$PROG" \
  || note "!!! view_rank_norm 失败（CPU 实验，不影响下面的训练结论）"

# ============================================================ 阶段 C：按 AdaBN 结果分叉
note ""
note "## 分叉决策 $(date '+%m-%d %H:%M') ｜ 剩余 $(( $(sec_left) / 60 ))min"
DECISION=$("$PY" - 2>/dev/null <<'PYEOF'
import json, os, sys, numpy as np
def best(tag):
    p = f"runs/{tag}/meta.json"
    return json.load(open(p)).get("best_auc") if os.path.exists(p) else None
def adelta(tag):
    p = f"runs/adabn_{tag}_valid.npz"
    if not os.path.exists(p): return None
    d = np.load(p, allow_pickle=True)
    return float(d["auc_adabn"]) - float(d["auc_base"])
fams = ["v50_effb0_320", "v51_r50_320", "v52_dn121_320"]
base = {t: best(t) for t in fams}
ada = {t: adelta(t) for t in fams}
for t in fams:
    b, a = base.get(t), ada.get(t)
    if b is None: print(f"  {t}: 未完成", file=sys.stderr); continue
    if a is None: print(f"  {t}: 基线 {b:.4f} ｜ AdaBN 未完成", file=sys.stderr)
    else:         print(f"  {t}: 基线 {b:.4f} → AdaBN {b+a:.4f}  Δ={a:+.4f}", file=sys.stderr)
vals = [v for v in ada.values() if v is not None]
amax = max(vals) if vals else -9.0
print("ADABN_STRONG" if amax >= 0.010 else ("ADABN_WEAK" if amax >= 0.003 else "ADABN_NULL"))
PYEOF
)
note "- AdaBN 最大 Δ → 分支 **$DECISION**"

case "$DECISION" in
  ADABN_STRONG)
    # Δ ≥ +0.010：机制成立，BN 族能靠 AdaBN 追到 v7 水平 → 凑多 seed 做融合
    note "- Δ ≥ +0.010：补 3 个 seed（AdaBN 版参与融合），然后停"
    run v57_effb0_s7   efficientnet_b0 320 7  && adabn v57_effb0_s7  320
    run v58_effb0_s21  efficientnet_b0 320 21 && adabn v58_effb0_s21 320
    run v59_effb0_s99  efficientnet_b0 320 99 && adabn v59_effb0_s99 320
    ;;
  ADABN_WEAK)
    # +0.003~+0.010：不足以追平，但可能是 batch-size 压低了 → 只补一个 bs32 对照，别再扩散
    note "- +0.003~+0.010：只补 1 个 bs=32 对照（排除小 batch 压低的可能），然后停"
    ok_time && "$PY" -u code/train.py \
      --data-root data/raw/cxr_first --pack data/pack320 \
      --model efficientnet_b0 --img-size 320 --batch-size 32 \
      --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
      --pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --select-by auc --seed 42 \
      --save-last 10 --tag v57_effb0_bs32 2>&1 | tee "runs/v57_effb0_bs32.log"
    adabn v57_effb0_bs32 320
    ;;
  *)
    # < +0.003：AdaBN 这条也关掉。**不空转** —— 今晚到此为止，GPU 让出来。
    note "- AdaBN 判负 → **今晚不空转**，队列结束。剩余时间不该拿去跑已知答案。"
    ;;
esac

# ============================================================ 收尾
note ""
note "## 队列结束 $(date '+%m-%d %H:%M')"
"$PY" - 2>&1 <<'PYEOF' | tee -a runs/night_progress.md
import json, os, glob
print("\n| run | model | size | best@ep | 轮数 |")
print("|---|---|---|---:|---:|")
for p in sorted(glob.glob("runs/v5[0-9]_*/meta.json")):
    j = json.load(open(p)); a = j.get("args", {})
    tag = os.path.basename(os.path.dirname(p))
    h = [x.get("auc_study") for x in j.get("history", [])]
    flag = "⚠️未跑满" if len(h) < 10 else ""
    print(f"| `{tag}` | {a.get('model')} | {a.get('img_size')} | "
          f"**{j.get('best_auc',0):.4f}@ep{j.get('best_epoch')}** | {len(h)} {flag} |")
print("\n对照：v7_cnxT_320_light = 0.8054@ep7（本地单模基准）")
print("BiT 已于 10-31 被 `26` 号四证据否证，**本次未跑，也不该跑**")
PYEOF
