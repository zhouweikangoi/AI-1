#!/usr/bin/env bash
# queue29_v85_repro.sh — 元实验：A 机同 config 同 seed 重跑 v85_base_fold1（41 分钟）
#
# 为什么要做（2026-11-04，`99` §六）
# ----------
# `93` §4 把「v87(A机) 0.7962 vs v85(B机) 0.8021，差 0.0059」记成"跨机测量分辨率"。
# 但 `98b` §1 用同一个权重文件在两台机器上评测，四个点重合到 1e-4，npz 甚至同 git blob
# → **评测跨机不变**。那么 0.0059 只能是**训练侧可变性**。
#
# 本实验是这条归因的判决性检验：在 A 机、同 pack、同 fold、同 seed 重跑 v85 的配置。
#   - 若内部折复现 0.8110（±0.001）→ 单机训练确定性良好，0.0059 确来自机器差异
#     → "跨机构建不能配对"是硬规则，历史结论安全。
#   - 若变成 0.809x 或更低 → **同机同 seed 重跑本身就不可复现**
#     → 所有"单 run 对单 run"的 Δ 实验（含 T1–T5）都泡在这条噪声里，`95` 的墙要再往悲观推一档。
#
# 为什么必须由 A 机跑：对照物 `v87_base_fold1` 在 A 机。若由 B 机跑，又变成跨机，实验失效。
#
# 不占配额、不动提交、不影响材料包。
#
# 用法
#   bash tools/queue29_v85_repro.sh          # 41 分钟
set -u
cd "$(dirname "$0")/.." || exit 1

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY="$(command -v python)"

TAG="v85_repro_a"

# 硬检查：缺任何一项都别开跑（`59b` 的教训：守卫阈值写错会静默跑半成品）
for f in data/pack320/train.npy data/pack320/train_index.csv runs/cv/fold1.npz; do
  [ -f "$f" ] || { echo "!!! 缺 $f —— 中止"; exit 1; }
done
if [ -d "runs/$TAG" ]; then
  echo "[注意] runs/$TAG 已存在，将写入新目录（train.py 不覆盖旧 best.pt，会报错则手动改名）"
fi

# 与 runs/v85_base_fold1/meta.json 逐项对齐。唯一差异：机器。
#   model=convnext_tiny img_size=320 batch=16 epochs=10 lr=2e-4 wd=1e-3 seed=42
#   fold=runs/cv/fold1.npz select_by=auc ema=True pack=data/pack320 dropout=0.15 cap=5.0
echo "════════════════════════════════════════════════════"
echo "  $(date '+%m-%d %H:%M')  元实验 v85 重跑（A 机 / 同 config / 同 seed）"
echo "════════════════════════════════════════════════════"

"$PY" -u code/train.py \
  --data-root data/raw/cxr_first \
  --model convnext_tiny \
  --img-size 320 \
  --batch-size 16 \
  --epochs 10 \
  --warmup-epochs 1 \
  --lr 2e-4 \
  --weight-decay 1e-3 \
  --pos-weight auto \
  --pos-weight-cap 5.0 \
  --dropout 0.15 \
  --workers 0 \
  --select-by auc \
  --ema --ema-decay 0.999 \
  --pack data/pack320 \
  --seed 42 \
  --fold runs/cv/fold1.npz \
  --tag "$TAG" 2>&1 | tee "runs/${TAG}.log"
rc=${PIPESTATUS[0]}
echo "[训练] 退出码 $rc  $(date '+%m-%d %H:%M')"

if [ "$rc" -ne 0 ]; then
  echo "!!! 训练失败，看 runs/${TAG}.log"
  exit 1
fi

echo ""
echo "[对照] v85_base_fold1（B 机）= 内部折 0.8110 / 官方 valid 0.8021 / best_ep6 ema"
"$PY" - <<EOF
import json
from pathlib import Path
m = json.loads(Path('runs/$TAG/meta.json').read_text('utf-8-sig'))
a = m.get('args', m)
print('  $TAG（A 机重跑）: 内部折 %.4f ｜ best_ep %s ｜ weights %s ｜ pack=%s fold=%s seed=%s'
      % (m.get('best_auc', float('nan')), m.get('best_epoch'), m.get('best_weights'),
         a.get('pack'), a.get('fold'), a.get('seed')))
print('')
print('  判读：')
print('    差 <= 0.001  → 单机训练确定性良好，0.0059 来自机器差异（93 原判成立）')
print('    差 >= 0.002  → 同机重跑不可复现，所有单 run Δ 实验要降一档置信（95 的墙再推悲观）')
EOF

echo ""
echo "════════════════════════════════════════════════════"
echo "  $(date '+%m-%d %H:%M')  queue29 结束"
echo "════════════════════════════════════════════════════"
