#!/usr/bin/env bash
# 队列 15-B：队员 B 的 BN 族门禁（384 口径，与你本地 v40_384ema_s21/s22 对照）
#
# 派发依据：`55-队长与队员B的分工排期.md` §4 B2
# 单变量：除 --model 外，逐字照抄 v40_384ema_s21/s22 的配方
#   → 单模分可与 **0.7989 / 0.7997** 直接比
#
# 为什么你跑 384 而不是我跑 320：
#   你本机基线是 384 口径（v40 那两个），跑 320 就没有本机对照。
#   "只改 --model" 这个单变量在 384 上同样成立，跨机跨尺寸不冲突。
#
# 核心判据（**不是单模分**）
#   AdaBN 的 Δ。参考：本地 0.8118 + AdaBN +0.005 → 线上 P(≥78) 从 19.6% 升到 47.5%；
#   +0.010 → 76.7%。而"单模只是追平基线"的收益严格为零。
#
# 交付格式（严格按此，便于跨机合并）
#   | run | 单模 best@ep | +AdaBN | Δ |
#   | v60_B_effb0_384 | 0.xxxx@epx | 0.xxxx | +0.xxxx |
#   | v61_B_r50_384   | 0.xxxx@epx | 0.xxxx | +0.xxxx |
#
# 已知混淆项：BN 在 bs=16 下批统计量噪声远大于 LN，BN 族可能天生吃亏 0.002~0.005。
#   若单模偏低但 AdaBN 增益明显 → **先怀疑 batch-size，不判族死**（补测 --batch-size 32）。

set -u
cd "$(dirname "$0")/.." || exit 1
PY="python"
[ -x "E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe" ] && \
  PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
command -v "$PY" >/dev/null 2>&1 || { echo "!!! 找不到 python，请改第 28 行的 PY"; exit 1; }

PACK=data/pack384
for f in "$PACK/train.npy" "$PACK/valid.npy"; do
  [ -f "$f" ] || { echo "!!! 缺 $f —— 你的 pack384 路径可能不叫这个，先改 PACK 变量"; exit 1; }
done

COMMON="--data-root data/raw/cxr_first --pack $PACK \
--img-size 384 --batch-size 16 --epochs 10 --warmup-epochs 1 \
--lr 2e-4 --weight-decay 1e-3 --pos-weight auto --dropout 0.15 --select-by auc"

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
  echo "--- 干净 valid 曲线（384 口径）---"
  "$PY" - "$tag" <<'PYEOF'
import json, sys
tag = sys.argv[1]
j = json.load(open(f"runs/{tag}/meta.json"))
h = [x.get("auc_study") for x in j.get("history", [])]
print(f"[{tag}] best={j.get('best_auc',0):.4f}@ep{j.get('best_epoch')}  "
      f"曲线 {' '.join('%.4f' % v for v in h if v is not None)}")
print("  → 对照 v40_384ema_s21=0.7989 / s22=0.7997")
PYEOF
  echo "--- AdaBN 探针（只用目标域图像，不用标签）---"
  "$PY" -u tools/bn_adapt.py --tag "$tag" --size 384 \
    --out "runs/adabn_${tag}_valid.npz" 2>&1 | tee -a "runs/$tag.log" \
    | grep -E "基线|AdaBN|结论|保存|图 ==="
  echo "########## OK $tag $(date '+%m-%d %H:%M:%S') ##########"
}

run_one v60_B_effb0_384 efficientnet_b0 21
run_one v61_B_r50_384   resnet50        21

echo ""
echo "================ 汇总 $(date '+%m-%d %H:%M:%S') ================"
"$PY" - <<'PYEOF'
import json, os, numpy as np
BASE = 0.7997          # 你本机 384 基线（s22，两个里较高的那个）
print(f"{'run':>18} {'单模':>8} {'+AdaBN':>8} {'Δ':>8}  对标基线 {BASE:.4f}")
for tag in ["v60_B_effb0_384", "v61_B_r50_384"]:
    m = f"runs/{tag}/meta.json"
    if not os.path.exists(m):
        print(f"{tag:>18}   未完成"); continue
    j = json.load(open(m)); b = j.get("best_auc")
    npz = f"runs/adabn_{tag}_valid.npz"; a = None
    if os.path.exists(npz):
        a = float(np.load(npz, allow_pickle=True)["auc_adabn"])
    d = f"{a-b:+.4f}" if (a is not None and b is not None) else "  —   "
    print(f"{tag:>18} {b:>8.4f} {a if a is None else round(a,4):>8} {d:>8}")
print("\n交回：这张表 + 两个 runs/<tag>/meta.json + runs/adabn_*.npz")
PYEOF
echo "================ 队列结束 $(date '+%m-%d %H:%M:%S') ================"
