#!/usr/bin/env bash
# chain49：重建辅助解码器（自监督）—— 针对 AP 瓶颈的最后一条合规训练侧通路
#
# 为什么是这条（2026-11-08 深夜）
# ------------------------------
# `135` 已把 gap 拆开：体位构成偏移解释 40%（残差 0.0378→0.0228），瓶颈是
# **AP 体位本身**（多图+纯AP 组 AUC 0.6957 vs 多图+非AP 0.8713），
# 且 117 个成员里没有 AP 特化成员（corr(全,AP)=0.918 > corr(全,非AP)=0.873）。
# 体位侧的四条路已经全试完：辅助头 +0.0039、FiLM 负、分组归一化 −0.022~−0.037、
# 对抗去偏置（v122 本日测）。剩下能改的只有"不用体位标签、让特征更解剖化"。
# `136` 的文献清单里，唯一在训练侧报告两位数增益且完全合规的就是
# **重建辅助解码器**（DEEPNOID：AP +0.0179 / PA +0.0223）。
# 机制：分类头看到的那层特征必须同时能重建出图像 → 无法把解剖信息全丢掉，
# 从而抑制"体位→疾病"的捷径。自监督只用官方 train 的图，零外部数据。
#
# 本链条回答三件事
# ----------------
# 1. v125 rec0.1 + lr2e-4 —— 与 v72 逐项可比（v72 = T/320/12ep/light/2e-4/EMA0.999），
#    唯一差异是重建辅助 → **可直接归因**。
# 2. v126 rec0.1 + lr1e-4 —— 与 v107（0.809678，缓存口径全池第 1）可比，
#    看两条增益能不能叠加。
# 3. v127 rec0.3 + lr1e-4 —— 权重方向（0.1 是文献常见起点，但我们的 MSE 量级
#    与分类 BCE 不同，必须实测）。
# 4. v128 rec0.1 + lr1e-4 + 8ep —— 若 v121 证明 8ep 成立，则日程也要跟着改。
#
# ★ 合规声明：不读 test 任何字段；重建目标来自 train 的图本身；
#   判据一律 valid-only；不做事后按体位加权。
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
  echo "=== 等待 GPU 空闲 $(date '+%m-%d %H:%M:%S') ==="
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
      >> runs/chain49_eval.log 2>&1
  fi
  [ -f "$CACHE/${TAG}_valid_fp16.npz" ] && echo "  缓存 OK" || echo "  !!! 缺缓存"
}

echo "=== CHAIN49 START $(date '+%m-%d %H:%M:%S') ==="
wait_gpu

# 冒烟：只验 rec 训练链路通（1 轮），不参与判决
gate smoke_rec
echo "=== SMOKE rec-weight 链路 $(date '+%m-%d %H:%M:%S') ==="
"$PY" -u code/train.py $COMMON --epochs 1 --model convnext_tiny --lr 2e-4 --seed 33 \
  --rec-weight 0.1 --tag _smoke_rec > runs/_smoke_rec.log 2>&1
if [ -f runs/_smoke_rec/best.pt ]; then
  echo "  rec 链路 OK（1 轮通）"
  rm -rf runs/_smoke_rec runs/_smoke_rec.log
else
  echo "  !!! rec 链路失败，后续 rec run 全部跳过"
  tail -20 runs/_smoke_rec.log
  echo "=== CHAIN49 ABORT ==="
  exit 2
fi

run_one v125_rec10_lr2e4  2e-4 33 12 "--rec-weight 0.1"
run_one v126_rec10_lr1e4  1e-4 33 12 "--rec-weight 0.1"
run_one v127_rec30_lr1e4  1e-4 33 12 "--rec-weight 0.3"
run_one v128_rec10_ep8    1e-4 33 8  "--rec-weight 0.1"

# 第二阶段（2026-11-08 06:50 改写）：原计划是 lr1e-4 家族补两个 seed，但 v119 已经
# 把 lr 轴判掉了 —— lr1e-4 在 seed36 上峰值 0.8044@ep5，比 seed33 的 0.8110@ep5
# 低 0.0066，而 lr 的"增益"本身只有 +0.0047 → **lr 效应小于 seed 方差 = 噪声**。
# 补种没有意义。改成深化重建辅助这条唯一还有正向预期的轴：
#   v129 = rec0.1 + 448（尺寸 × 重建：448 是本项目最强的单因子，见 v31/v40/v71）
#   v130 = rec0.1 + 6ep（日程 × 重建：v107/v119 两次都在 ep5/12 见顶，"早停"是唯一
#          在 seed 之间复现过的信号）
run_one v129_rec10_448  2e-4 33 12 "--rec-weight 0.1 --img-size 448 --pack data/pack448 --batch-size 12"
run_one v130_rec10_ep6  2e-4 33 6  "--rec-weight 0.1"

echo ""
echo "=== 重建辅助汇总（缓存口径，含对照）==="
"$PY" -c "
import sys
sys.path.insert(0,'tools'); sys.path.insert(0,'code')
import numpy as np
import triple_enum as T
from group_sel_probe import load_groups
d=T.load_all(); Y=list(d.values())[0][1]
order,is_ap,grp=load_groups()
print('%-34s %9s %9s %9s %9s'%('run','all','AP','非AP','Δall'))
rows=[('v72 lr2e-4 (对照)','v72_cnxT_320_ema_auc_s33'),
      ('v107 lr1e-4 (对照)','v107_cnxT_320_lr1e4_s33'),
      ('v125 rec0.1 lr2e-4','v125_rec10_lr2e4'),
      ('v126 rec0.1 lr1e-4','v126_rec10_lr1e4'),
      ('v127 rec0.3 lr1e-4','v127_rec30_lr1e4'),
      ('v128 rec0.1 ep8','v128_rec10_ep8'),
      ('v129 rec0.1 @448','v129_rec10_448'),
      ('v130 rec0.1 ep6','v130_rec10_ep6')]
base=None
for lab,n in rows:
    if n not in d: print('%-34s %9s'%(lab,'缺失')); continue
    P=d[n][0]
    a=T.macro_auc(Y,P)[0]; ap=T.macro_auc(Y[is_ap],P[is_ap])[0]; na=T.macro_auc(Y[~is_ap],P[~is_ap])[0]
    if base is None: base=a
    print('%-34s %9.6f %9.6f %9.6f %+9.6f'%(lab,a,ap,na,a-base))
" 2>&1 | tail -12
echo "=== CHAIN49 DONE $(date '+%m-%d %H:%M:%S') ==="
