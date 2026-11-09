#!/usr/bin/env bash
# chain53：把「早停」这一轴压到底（5ep）+ 同配方换 seed 的对照
#
# 依据
# ----
# v107(12ep/1e-4) / v121(8ep) / v124(6ep) 三次都在 **ep5** 见顶，
# 说明模型固定 5 轮收敛；压缩 schedule 只是让 cosine 最低点落在收敛点上。
# 6ep 已经比 12ep 本地高 +0.0007，那 5ep（cosine 恰好 ep5 触底）应该更贴。
#
# v136 是同配方换 seed（s44），用途不是找更好的模型，而是**判断 5ep 的增益
# 是不是又一次 seed 运气**：`139` §9.5 已证同配方换 seed 掉 0.0048~0.0076，
# 若 v135(s33) 好而 v136(s44) 差，则 5ep 的读数不可信、不值得进融合。
set -u
cd "$(dirname "$0")/.." || exit 1
PY=E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe

COMMON="--data-root data/raw/cxr_first --img-size 320 --batch-size 16 --warmup-epochs 1 \
--weight-decay 1e-3 --pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 \
--select-by auc --ema --ema-decay 0.999 --pack data/pack320 --model convnext_tiny --lr 1e-4"

run () {  # tag seed epochs
  local tag="$1" seed="$2" ep="$3"
  echo "=================== $tag (seed=$seed ep=$ep) ==================="
  "$PY" -u code/train.py $COMMON --seed "$seed" --epochs "$ep" --tag "$tag" 2>&1 | tail -20
  echo "[$tag] exit=$?"
}

run v135_cnxT_320_ep5_s33 33 5
run v136_cnxT_320_ep5_s44 44 5

echo "[chain53] 完成"
