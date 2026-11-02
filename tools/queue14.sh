#!/usr/bin/env bash
# 队列 14：换模型族门禁 —— BN 族三骨干（efficientnet_b0 / resnet50 / densenet121）
#
# 为什么跑这个（2026-11-02 晚，`54` 号）
# --------------------------------------
# 本地封顶 0.8118，线上 0.7749，有效 gap −0.0368 → 要 0.79 需本地 0.8268（+0.0153）。
# 融合权重（+0.0001）、异构（cnxB/BiT 无增益）、分辨率、增强、容量、train+valid 全部判负。
# AdaBN 是唯一"机理上直接对口 gap"的手段，但被 ConvNeXt 的 LayerNorm 挡在门外
# （tiny 实测 18×LN + 5×LN2d、**0×BN**，无 running 统计量 → 无从下手）。
# **换成 BatchNorm 族，AdaBN 才会重新变得可执行。**
#
# 门禁判据（两条，任一满足即通过）
# --------------------------------
#   ① 单模干净 valid ≥ 0.8024   （= v7 的 0.8054 − 0.003，允许"可被 AdaBN 补回"的区间）
#   ② 单模 + AdaBN ≥ 0.8054     （换族后总效果不劣于 v7 —— 这才是真正要的）
# 不通过 = 这个族既没抬高分母、也补不回域偏移 → 关掉，不再投算力。
#
# 单变量纪律
# ----------
# 除 --model 外，全部逐字照抄 v7_cnxT_320_light（那支 0.8054 的配方）：
#   pack320 / img-size 320 / bs 16 / epochs 10 / lr 2e-4 / wd 1e-3 /
#   dropout 0.15 / pos-weight auto(cap 默认 10) / select-by auc / seed 42
# 评估集 = pack320 的 valid = **官方 valid 859 Study（干净）**，可与 0.8054 直接比。
#
# 已知混淆项（必须记住，不得当作"族不行"的证据）
# ------------------------------------------------
#   BN 在 bs=16 下的批统计量噪声比 LN 大，BN 族可能因此吃亏 0.002~0.005。
#   若某族单模偏低但 AdaBN 增益明显，应先怀疑 bs，而不是判族死。
#   补测手段：同族 --batch-size 32 重跑（effb0/resnet50 @320 bs32 显存够）。

#
# 用法（支持单族止损，默认三族全跑）
#   bash tools/queue14.sh            # 三族全跑，约 2.4h
#   bash tools/queue14.sh effb0      # 只跑 efficientnet_b0，约 23min（先看信号再决定后续）
#   bash tools/queue14.sh effb0 r50  # 跑前两族

set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || { echo "!!! 找不到解释器 $PY"; exit 1; }

WANT=("$@")
[ ${#WANT[@]} -eq 0 ] && WANT=(effb0 r50 dn121)
want() { local k; for k in "${WANT[@]}"; do [ "$k" = "$1" ] && return 0; done; return 1; }

COMMON="--data-root data/raw/cxr_first --pack data/pack320 \
--img-size 320 --batch-size 16 --epochs 10 --warmup-epochs 1 \
--lr 2e-4 --weight-decay 1e-3 --pos-weight auto --dropout 0.15 --select-by auc"

V7_BASE=0.8054

run_one() {
  local tag="$1" model="$2" seed="$3"
  echo ""
  echo "########## START $tag ($model seed=$seed) $(date '+%m-%d %H:%M:%S') ##########"
  "$PY" -u code/train.py $COMMON --model "$model" --seed "$seed" --tag "$tag" 2>&1 \
    | tee "runs/$tag.log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "!!! $tag 训练退出码 $rc —— 跳过该族，不影响后续"
    return 1
  fi
  echo "--- 干净 valid 曲线 ---"
  "$PY" - "$tag" <<'PYEOF'
import json, sys, os
tag = sys.argv[1]
j = json.load(open(f"runs/{tag}/meta.json"))
h = [x.get("auc_study") for x in j.get("history", [])]
print(f"[{tag}] best={j.get('best_auc',0):.4f}@ep{j.get('best_epoch')}  "
      f"clean-valid 曲线 {' '.join('%.4f' % v for v in h if v is not None)}")
PYEOF
  echo "--- AdaBN 探针（目标域 = 官方 valid，只用图像不用标签）---"
  "$PY" -u tools/bn_adapt.py --tag "$tag" --size 320 \
    --out "runs/adabn_${tag}_valid.npz" 2>&1 | tee -a "runs/$tag.log" \
    | grep -E "基线|AdaBN|结论|保存|图 ==="
  echo "########## OK $tag $(date '+%m-%d %H:%M:%S') ##########"
  return 0
}

# 三个族按"训练成本从低到高"排：effb0 最快，若它先过门禁就已拿到答案
want effb0 && run_one v50_effb0_320  efficientnet_b0 42
want r50   && run_one v51_r50_320    resnet50       42
want dn121 && run_one v52_dn121_320  densenet121    42

echo ""
echo "================ 门禁汇总 $(date '+%m-%d %H:%M:%S') ================"
"$PY" - <<'PYEOF'
import json, os, numpy as np
V7 = 0.8054
rows = []
for tag, fam in [("v50_effb0_320", "efficientnet_b0"),
                 ("v51_r50_320", "resnet50"),
                 ("v52_dn121_320", "densenet121")]:
    m = f"runs/{tag}/meta.json"
    if not os.path.exists(m):
        rows.append((fam, None, None, "未完成")); continue
    j = json.load(open(m))
    base = j.get("best_auc")
    npz = f"runs/adabn_{tag}_valid.npz"
    ada = None
    if os.path.exists(npz):
        d = np.load(npz, allow_pickle=True)
        ada = float(d["auc_adabn"])
    verdict = "—"
    if base is not None:
        if ada is not None and ada >= V7: verdict = "★ 通过（AdaBN 达标）"
        elif base >= V7 - 0.003:          verdict = "★ 通过（单模达标）"
        else:                              verdict = "判负"
    rows.append((fam, base, ada, verdict))

print(f"{'族':>18} {'单模':>8} {'+AdaBN':>8} {'Δ':>8}  判定")
for fam, b, a, v in rows:
    bs = f"{b:.4f}" if b is not None else "  —   "
    as_ = f"{a:.4f}" if a is not None else "  —   "
    d = f"{a-b:+.4f}" if (a is not None and b is not None) else "  —   "
    print(f"{fam:>18} {bs:>8} {as_:>8} {d:>8}  {v}")
print(f"\n对照 v7_cnxT_320_light（LN 族）= {V7:.4f}，AdaBN 结构不适用")
print("判据：单模 ≥ 0.8024 或 单模+AdaBN ≥ 0.8054 → 通过")
PYEOF
echo "================ 队列结束 $(date '+%m-%d %H:%M:%S') ================"
