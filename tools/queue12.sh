#!/usr/bin/env bash
# 队列 12：把 valid 并入训练（唯一从未执行过的方向，直接对着 gap）
#
# 依据（2026-11-02）：
#   · 规则允许（`09` §三「训练集与验证集均可用于训练」）；
#   · 官方 valid 与 train **不同批次**（`33.1`：同配方 CV +0.0056 / 官方 valid −0.0063，符号相反）；
#   · test 与 valid 同属"官方"批次 → 让模型见过 valid 的批次特性，是唯一"数据里自带
#     test 相邻分布"的机会，正对残余 gap −0.0237 的来源侧；
#   · `16` §五 这一行挂了整整 6 天没执行，理由是"并入后无干净评估集"——
#     现在本地分已封顶（`50` §5），干净评估集的边际价值本来就接近零，可以付这个代价。
#
# 评估口径变更（必须记住）：
#   pack448all 的 `valid.npy` 是从 **train** 留出的 5%（926 Study / 1512 图），
#   与训练同分布 → 分数虚高、**不能与 0.8043 直接比**，只能当"有没有崩"的监控曲线。
#   epoch 数按历史定死 6（v7/v10/v24/v31/v32 峰值全在 ep6–ep7），**不做峰值选择**。
#   所以 --save-last 10，提交时显式指定 ep06.pt。
#
# 一个坑先说清：`data/pack448all/valid.npy` 的名字会让人以为是官方 valid。
#   任何"v42 = 0.83！"的读数都是假的，因为那 926 个 Study 参与过训练。

set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || { echo "!!! 找不到解释器 $PY"; exit 1; }

PACK=data/pack448all
for f in "$PACK/train.npy" "$PACK/train_index.csv" "$PACK/valid.npy" "$PACK/valid_index.csv"; do
  [ -f "$f" ] || { echo "!!! 缺 $f —— 先跑 tools/merge_pack.py --holdout-frac 0.05"; exit 1; }
done

COMMON="--data-root data/raw/cxr_first --model convnext_tiny \
--img-size 384 --batch-size 16 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
--pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --select-by auc \
--ema --ema-decay 0.999 --save-last 10 --pack $PACK"

run_one() {
  local tag="$1"; shift
  echo ""
  echo "=== START $tag $(date '+%m-%d %H:%M:%S') ==="
  "$PY" -u code/train.py $COMMON --tag "$tag" "$@" 2>&1 | tee "runs/$tag.log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "!!! $tag 退出码 $rc，停止队列"
    exit 1
  fi
  "$PY" - "$tag" <<'PYEOF'
import json, sys, os
tag = sys.argv[1]
m = f"runs/{tag}/meta.json"
if not os.path.exists(m):
    print("!!! 没有 meta.json"); raise SystemExit(1)
j = json.load(open(m))
h = [x.get("auc_study") for x in j.get("history", [])]
print(f"[{tag}] best={j.get('best_auc',0):.4f}@{j.get('best_epoch')}  "
      f"留出曲线 {' '.join('%.4f' % v for v in h if v is not None)}")
print("  ⚠️ 这是 train 留出片（与训练同分布），**不可**与官方 valid 0.8043 直接比")
PYEOF
  echo "=== OK $tag $(date '+%m-%d %H:%M:%S') ==="
}

# 6 轮，seed 42（与 v31 逐字同配方，唯一变量 = 训练集多了一份 valid）
run_one v42_all_384_ema --epochs 6 --seed 42

# 第二个 seed：给融合用（同配方不同 seed 在 384 上历史上不 soup，只能概率融合）
run_one v42b_all_384_ema --epochs 6 --seed 7

echo ""
echo "=== 队列结束 $(date '+%m-%d %H:%M:%S') ==="
echo "下一步："
echo "  1) 在【官方 valid】上跑一次（注意这会虚高，仅作参考，不当选择依据）"
echo "  2) 生成提交：v7@320 + v42@ep06@448 —— 448 推理是 11-02 找到的免费增益（+0.0011，2 前向）"
