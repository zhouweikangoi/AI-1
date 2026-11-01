#!/usr/bin/env bash
# #12 生成 + 核验：v7@320 + v31_384ema_auc@ep6 双模（= #03 结构的合规版）
# 用法：bash tools/make12.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
CK="runs/v7_cnxT_320_light/best.pt,runs/v31_384ema_auc/best.pt"
OUT="submission_v7v31ep6.csv"

echo "=== 0. 权重预检（任一缺失立即失败，不允许静默回退）==="
for p in runs/v7_cnxT_320_light/best.pt runs/v31_384ema_auc/best.pt \
         runs/v7_cnxT_320_light/meta.json runs/v31_384ema_auc/meta.json; do
  [ -f "$p" ] || { echo "缺少 $p"; exit 1; }
  echo "  ok $p"
done

echo
echo "=== 1. 生成 $OUT （fp16，与原通路一致）==="
time "$PY" -u code/predict.py \
  --ckpt "$CK" \
  --data-root data/raw/cxr_first \
  --split test \
  --out "$OUT" \
  --amp

echo
echo "=== 2. 一致性 + 延迟核验（必须传 --ckpt，否则静默用 runs/best）==="
"$PY" -u code/cost.py "$OUT" \
  data/cost_samples/pictures_100 data/cost_samples/pictures_5 \
  --ckpt "$CK" --precision fp16

echo
echo "=== 3. 文件体检（长格式 Subject/Study/Predict_class/Probability/Gate，与已评分文件逐项对齐）==="
"$PY" - <<'EOF'
import pandas as pd, hashlib, pathlib
new = pathlib.Path('submission_v7v31ep6.csv')
ref = pathlib.Path('submission_v24solo.csv')
df = pd.read_csv(new)
p = df['Probability']
print('  行数            :', len(df), '（= 1414 Study × 10 类）')
print('  Probability 范围:', f'{p.min():.6f} ~ {p.max():.6f}', ' 缺失:', int(p.isna().sum()))
print('  类别 id         :', sorted(df.Predict_class.unique().tolist()))
print('  Study 数        :', df.Study_id.nunique())
if ref.exists():
    r = pd.read_csv(ref)
    print('  列名与 ref 一致 :', list(r.columns) == list(df.columns))
    print('  行数与 ref 一致 :', len(r) == len(df))
    print('  Subject/Study 序列一致:', bool((r.Subject_id.values == df.Subject_id.values).all()
                                        and (r.Study_id.values == df.Study_id.values).all()))
    print('  Predict_class 序列一致:', bool((r.Predict_class.values == df.Predict_class.values).all()))
print('  sha256          :', hashlib.sha256(new.read_bytes()).hexdigest())
EOF
echo "[完成] $OUT"
