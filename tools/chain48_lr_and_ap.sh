#!/usr/bin/env bash
# chain48：围绕「lr」这条从未变过的轴 + AP 瓶颈的两个合规手段
#
# 为什么重排（2026-11-08 02:15）
# -----------------------------
# chain46 的 v107（T@320，唯一改动 lr 2e-4→1e-4，seed/配置逐项相同）跑到 ep5 就
# 拿到 Study-AUC 0.8110，而 v72 的历史峰值是 0.8063 —— **+0.0047**。
# 这是本项目单模历次改动里最大的一次（此前所有方向都在 ±0.003 内，且多为负）。
# 同时 v107 的 AP 组 AUC 到 ep7 已到 0.7537，高于 v72 峰值 0.7531。
# → lr 轴的优先级高于 chain47 排的全部六项（EMA 窗口 / 8ep / drop-path / mixup）。
#
# 本链条回答四件事
# ----------------
# 1. v119 T@lr1e-4 seed36 —— **换个 seed 还成不成立**？单 seed 的好读数一律先怀疑。
# 2. v120 T@lr5e-5         —— 趋势继续往小走还有没有增益（1e-4 是趋势上唯一测过的点）
# 3. v121 T@lr1e-4 **8ep** / v124 **6ep**
#                        —— v107 的逐轮曲线（ep10 时已看到）是 **ep5 见顶 0.8110，
#                           之后 ep6..ep10 单调跌到 0.7865**，即 lr 1e-4 下模型 5 轮就收敛了，
#                           而 cosine 是按 12 轮排的 → 峰值那一步的学习率还有 ~0.8×峰值，
#                           日程与收敛速度**错配**。把总轮数压到 6/8 轮，就是让 cosine
#                           的最低点落在已经收敛的位置。这比"20 轮"更值得测
#                           （20 轮只会多过拟合 8 轮，v121 原设计已作废）。
# 4. v122 T@lr1e-4 + adv   —— 文献方法②「标签条件梯度反转」（Pereira, MIDL 2023）
#                             目标：把 AP 组从 0.74 抬起来
# 5. v123 T@lr1e-4 + view-weight AP=1.6 —— 文献常用做法 + 我们在 v5 上测到过 AP +0.0039
#
# ★ 合规声明：本链条**不读 test 任何字段**。体位过采样用的是 train 的体位比例；
#   对抗去偏置只用 train 的 ViewPosition 标签。判据一律 valid-only。
#
# 判据（沿用 cf42 纪律）：best_epoch 落末轮且仍升 → 欠拟合，不作判负证据。
set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
CACHE="runs/.cache_valid_pred"
COMMON="--data-root data/raw/cxr_first --img-size 320 --batch-size 16 --epochs 12 \
--warmup-epochs 1 --weight-decay 1e-3 --pos-weight auto --pos-weight-cap 5.0 \
--dropout 0.15 --select-by auc --ema --ema-decay 0.999 --pack data/pack320"

gate() {
  if [ -f runs/PAUSE ]; then
    echo "=== PAUSE 命中，链条在阶段 [$1] 停止 $(date '+%m-%d %H:%M:%S') ==="
    exit 0
  fi
}

wait_gpu() {
  echo "=== 等待 GPU 空闲（chain46 收尾）$(date '+%m-%d %H:%M:%S') ==="
  local idle=0 waited=0 used=0
  while [ $idle -lt 4 ]; do
    gate WAIT
    local busy
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    busy=$(ps -ef 2>/dev/null | grep -c "[c]ode/train.py")
    if [ "${used:-9999}" -lt 1500 ] && [ "$busy" -eq 0 ]; then
      idle=$((idle + 1))
    else
      idle=0
    fi
    sleep 30
    waited=$((waited + 30))
    if [ $waited -gt 25200 ]; then echo "!!! 等待超 7h，放弃"; exit 4; fi
  done
  echo "=== GPU 空闲 $(date '+%m-%d %H:%M:%S')，显存 ${used}MiB ==="
}

smoke_adv() {  # 只验 adv 训练链路能跑通（1 轮），不参与判决
  gate smoke_adv
  echo "=== SMOKE adv-view 链路 $(date '+%m-%d %H:%M:%S') ==="
  "$PY" -u code/train.py $COMMON --epochs 1 --model convnext_tiny --lr 1e-4 --seed 33 \
    --adv-view 0.2 --tag _smoke_adv > runs/_smoke_adv.log 2>&1
  local rc=$?
  if [ -f runs/_smoke_adv/best.pt ]; then
    echo "  adv 链路 OK（1 轮通）"
    rm -rf runs/_smoke_adv runs/_smoke_adv.log
  else
    echo "  !!! adv 链路失败 rc=$rc，后续 adv run 跳过"
    tail -12 runs/_smoke_adv.log
    return 2
  fi
}

run_one() {  # $1=tag $2=lr $3=seed $4=epochs $5=extra
  local TAG="$1" LR="$2" SEED="$3" EP="$4" EXTRA="${5:-}"
  gate "$TAG"
  echo "=== $TAG START $(date '+%m-%d %H:%M:%S') ==="
  "$PY" -u code/train.py $COMMON --epochs "$EP" --model convnext_tiny --lr "$LR" \
    --seed "$SEED" $EXTRA --tag "$TAG" > "runs/${TAG}.log" 2>&1
  echo "=== $TAG exit=$? $(date '+%m-%d %H:%M:%S') ==="
  tail -2 "runs/${TAG}.log"
  [ -f "runs/$TAG/best.pt" ] || { echo "!!! $TAG 缺 best.pt"; return 2; }
  "$PY" -c "
import json,sys
d=json.load(open('runs/$TAG/meta.json',encoding='utf-8')); h=d.get('history',[])
print('  ep=%d/%s best=%.6f@ep%s'%(len(h),d['args']['epochs'],d['best_auc'],d['best_epoch']))
print('  曲线:',[round(float(x.get('auc_study',x.get('auc',0))),4) for x in h])
print('  AP  :',[round(float(x.get('auc_AP') or 0),4) for x in h])
sys.exit(0 if len(h)>=int(d['args']['epochs']) else 3)
" || { echo "!!! $TAG 未完训，禁用"; return 3; }
  if [ ! -f "$CACHE/${TAG}_valid_fp16.npz" ]; then
    "$PY" -u tools/cache_valid_pred.py --ckpt "runs/$TAG/best.pt" --tag "$TAG" \
      >> runs/chain48_eval.log 2>&1
  fi
  [ -f "$CACHE/${TAG}_valid_fp16.npz" ] && echo "  缓存 OK" || echo "  !!! 缺缓存"
}

echo "=== CHAIN48 START $(date '+%m-%d %H:%M:%S') ==="
wait_gpu

smoke_adv
ADV_OK=$?

run_one v119_cnxT_320_lr1e4_s36   1e-4 36 12 ""
run_one v120_cnxT_320_lr5e5_s33   5e-5 33 12 ""
run_one v121_cnxT_320_lr1e4_ep8   1e-4 33 8  ""
run_one v124_cnxT_320_lr1e4_ep6   1e-4 33 6  ""
if [ "$ADV_OK" = "0" ]; then
  run_one v122_cnxT_320_lr1e4_adv  1e-4 33 12 "--adv-view 0.2"
else
  echo "--- 跳过 v122（adv 链路未验证）---"
fi
run_one v123_cnxT_320_lr1e4_ap16  1e-4 33 12 "--view-weight AP=1.6"

echo ""
echo "=== lr 轴汇总（含 chain46 的 v107/v108）==="
"$PY" -c "
import sys,os
sys.path.insert(0,'tools'); sys.path.insert(0,'code')
import numpy as np
import triple_enum as T
from group_sel_probe import load_groups
d=T.load_all(); Y=list(d.values())[0][1]
order,is_ap,grp=load_groups()
print('%-34s %9s %9s %9s'%('run','all','AP','非AP'))
rows=[('v72 lr2e-4 s33 (基线)','v72_cnxT_320_ema_auc_s33'),
      ('v107 lr1e-4 s33','v107_cnxT_320_lr1e4_s33'),
      ('v108 S lr1e-4 s55','v108_cnxS_320_lr1e4_s55'),
      ('v119 lr1e-4 s36','v119_cnxT_320_lr1e4_s36'),
      ('v120 lr5e-5 s33','v120_cnxT_320_lr5e5_s33'),
      ('v121 lr1e-4 8ep','v121_cnxT_320_lr1e4_ep8'),
      ('v124 lr1e-4 6ep','v124_cnxT_320_lr1e4_ep6'),
      ('v122 lr1e-4 +adv','v122_cnxT_320_lr1e4_adv'),
      ('v123 lr1e-4 +AP1.6','v123_cnxT_320_lr1e4_ap16')]
for lab,n in rows:
    if n not in d: print('%-34s %9s'%(lab,'缺失')); continue
    P=d[n][0]
    a=T.macro_auc(Y,P)[0]; ap=T.macro_auc(Y[is_ap],P[is_ap])[0]; na=T.macro_auc(Y[~is_ap],P[~is_ap])[0]
    print('%-34s %9.6f %9.6f %9.6f'%(lab,a,ap,na))
" 2>&1 | tail -20
echo "=== CHAIN48 DONE $(date '+%m-%d %H:%M:%S') ==="
