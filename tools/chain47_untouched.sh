#!/usr/bin/env bash
# chain47：五个从未（或几乎从未）动过的自由度
#
# 选它们的依据（2026-11-08 对 68 个合法 run 做参数分布审计后发现）
# -----------------------------------------------------------------
#   ema_decay     恒定 0.999（58/58）                        ← 从未变过
#   drop_path     恒定 0.1（torchvision ConvNeXt 默认）       ← 从未变过强度
#   view_weight   只在 v5 用过一次（AP=1.6），且是老配方      ← 等价于从未在 v72 上测
#   epochs        但 best_epoch/epochs 均值 0.685、中位 0.600  ← 系统性过拟合
#
# 最硬的两条证据：
#   (a) v72 曲线 ep7 峰值 0.8063 → ep12 跌到 0.7917，后 5 轮净损失 0.0146
#   (b) 体位分层实测（2026-11-08，仅用于解释、不用于选优）：
#         AP_only       valid 51.5%  AUC 0.7447   test 59.3%
#         LAT+PA        valid 22.6%  AUC 0.8928   test 12.9%
#       → test 把「最难的 AP 组」占比推高 8 个点。体位加权把 gap 从 0.0378
#         降到 0.0228（解释掉 40%），说明 AP 组就是线上瓶颈。
#       ⚠️ 合规边界：test 体位构成只能用来**事后解释 gap**，不得用于选 ckpt 或调参
#          （train.py 的 --view-match test 会被直接拒绝，--select-by view 已移除）。
#          下面 v117 用 --view-weight AP=1.6，依据是 valid 上 AP 组明显弱这一事实，
#          与 test 无关。
#
# 队列（按依据强度排序，贵的放最后）
# ----------------------------------
#   v111  ema_decay 0.9999   0.999 的窗口只有 1000 步 = 0.53 epoch（1 epoch=1897 步），
#                            名义开 EMA、实际只平均最后半轮。0.9999 → 5.3 epoch
#   v112  ema_decay 0.9995   窗口 2.1 epoch，覆盖 ep5~ep7 峰值区。与 v111 连成一条曲线
#   v113  epochs 8           cosine 终点正好落在 ep6~ep7 峰上，不让它继续过拟合
#   v117  view-weight AP=1.6 AP 组是瓶颈（0.7447），v5 上曾 +0.0039。AP 采样占比
#                            50%→62%，总步数不变（WeightedRandomSampler num_samples=len）
#   v118  drop-path 0.25     默认 0.1 → 0.25 加强随机深度，正对 (a) 的过拟合
#                            （已核对：不改变 state_dict key/形状，推理端零改动）
#   v115  mixup 0.2 + 20ep   唯一「还在升」的曲线族：v20 从 ep5 0.7732 单调升到 ep10
#                            0.7945，末轮最高、全程未饱和
#
# 判据（沿用 cf42 纪律）
# ----------------------
#   best_epoch == epochs 且最后 3 轮仍单调升 → 欠拟合，不作判负证据。
#   best_epoch 落在前 60% 且后段单调降 → 过拟合，可判。
set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
CACHE="runs/.cache_valid_pred"
COMMON="--data-root data/raw/cxr_first --img-size 320 --batch-size 16 --warmup-epochs 1 \
--lr 2e-4 --weight-decay 1e-3 --pos-weight auto --pos-weight-cap 5.0 \
--dropout 0.15 --select-by auc --ema --pack data/pack320"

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
    if [ $waited -gt 21600 ]; then echo "!!! 等待超 6h，放弃"; exit 4; fi
  done
  echo "=== GPU 空闲 $(date '+%m-%d %H:%M:%S')，显存 ${used}MiB ==="
}

run_one() {  # $1=tag $2=epochs $3=extra
  local TAG="$1" EP="$2" EXTRA="${3:-}"
  gate "$TAG"
  echo ""
  echo "=== $TAG START $(date '+%m-%d %H:%M:%S')  ep=$EP extra=[$EXTRA] ==="
  # shellcheck disable=SC2086
  "$PY" -u code/train.py $COMMON --epochs "$EP" --seed 33 $EXTRA --tag "$TAG" \
    > "runs/${TAG}.log" 2>&1
  local rc=$?
  echo "=== $TAG exit=$rc $(date '+%m-%d %H:%M:%S') ==="
  if [ ! -f "runs/$TAG/best.pt" ]; then echo "!!! $TAG 缺 best.pt，跳过"; return 2; fi
  "$PY" -c "
import json,sys
d=json.load(open('runs/$TAG/meta.json',encoding='utf-8')); h=d.get('history',[])
ep=int(d['args']['epochs']); be=d.get('best_epoch')
k='auc_study' if h and 'auc_study' in h[0] else ('auc' if h and 'auc' in h[0] else None)
cv=[round(float(x.get(k,0)),4) for x in h] if k else []
print('  history=%d/%d  best=%.6f@ep%s'%(len(h),ep,d.get('best_auc') or 0,be))
print('  曲线:',cv)
if len(h)<ep: print('  !!! 未完训'); sys.exit(3)
if be and ep and int(be)>=ep and len(cv)>=4 and cv[-1]>cv[-2]>cv[-3]:
    print('  >>> 欠拟合标记（末轮仍升），不作判负')
sys.exit(0)
"
  if [ ! -f "$CACHE/${TAG}_valid_fp16.npz" ]; then
    "$PY" -u tools/cache_valid_pred.py --ckpt "runs/$TAG/best.pt" --tag "$TAG" \
      >> runs/chain47_eval.log 2>&1
  fi
  [ -f "$CACHE/${TAG}_valid_fp16.npz" ] && echo "  缓存 OK" || echo "  !!! 缺缓存"
}

wait_gpu

run_one v111_cnxT_320_ema9999_s33    12 "--ema-decay 0.9999"
run_one v112_cnxT_320_ema9995_s33    12 "--ema-decay 0.9995"
run_one v113_cnxT_320_ep8_s33         8 ""
run_one v117_cnxT_320_ap16_s33       12 "--view-weight AP=1.6"
run_one v118_cnxT_320_dp25_s33       12 "--drop-path 0.25"
run_one v115_cnxT_320_mix02_ep20_s33 20 "--mixup 0.2"

echo ""
echo "=== CHAIN47 汇总 $(date '+%m-%d %H:%M:%S') ==="
"$PY" -c "
import sys, os, glob
import numpy as np, pandas as pd
sys.path.insert(0,'tools'); sys.path.insert(0,'code')
import triple_enum as T
from triple_enum import macro_auc
d=T.load_all(); Y=list(d.values())[0][1]

# 对齐 Study 顺序后取体位分组（只用 valid.csv，合规）
z=np.load(sorted(glob.glob('runs/.cache_valid_pred/*_valid_fp16.npz'))[0],allow_pickle=True)
sid=[str(x) for x in pd.unique(z['sid'])]
dv=pd.read_csv('data/raw/cxr_first/valid.csv'); dv.ViewPosition=dv.ViewPosition.fillna('NaN')
vset=dv.groupby('Study_id').ViewPosition.apply(lambda s:'+'.join(sorted(set(s))))
is_ap=np.array([vset.get(k,'other')=='AP' for k in sid])
ap_idx=np.where(is_ap)[0]

BASE='v72_cnxT_320_ema_auc_s33'
rows=[
 ('v72 基线 (ema.999/dp.1/12ep)', BASE, ''),
 ('v111 ema .9999',      'v111_cnxT_320_ema9999_s33', ''),
 ('v112 ema .9995',      'v112_cnxT_320_ema9995_s33', ''),
 ('v113 8ep',            'v113_cnxT_320_ep8_s33', ''),
 ('v117 AP=1.6',         'v117_cnxT_320_ap16_s33', ''),
 ('v118 drop-path .25',  'v118_cnxT_320_dp25_s33', ''),
 ('v115 mixup.2 20ep',   'v115_cnxT_320_mix02_ep20_s33', ''),
]
b = macro_auc(Y, d[BASE][0])[0] if BASE in d else float('nan')
b_ap = macro_auc(Y[ap_idx], d[BASE][0][ap_idx])[0] if BASE in d else float('nan')
print()
print('%-30s %10s %10s %10s %10s'%('run','Study-AUC','Δ整体','AP组AUC','Δ_AP'))
for name,n,_ in rows:
    if n not in d:
        print('%-30s %10s'%(name,'缺失')); continue
    P=d[n][0]
    v=macro_auc(Y,P)[0]
    va=macro_auc(Y[ap_idx],P[ap_idx])[0]
    print('%-30s %10.6f %+10.6f %10.6f %+10.6f'%(name,v,v-b,va,va-b_ap))
print()
print('=== 融合检验：新成员能否替换/加入三核心 ===')
core=['v7_cnxT_320_light','v72_cnxT_320_ema_auc_s33','fixres_v31_512']
from scipy.stats import rankdata
def rk(P): return np.stack([rankdata(P[:,k]) for k in range(P.shape[1])],1).ravel()
print('  三核心基准 = %.6f'%b)
for name,n,_ in rows[1:]:
    if n not in d: continue
    r=[abs(np.corrcoef(rk(d[n][0]),rk(d[m][0]))[0,1]) for m in core if m in d]
    best=-1; who=''
    for repl in core:
        mem=[n if m==repl else m for m in core]
        a=macro_auc(Y,np.mean([d[m][0] for m in mem if m in d],0))[0]
        if a>best: best=a; who=repl
    add=macro_auc(Y,np.mean([d[m][0] for m in core+[n] if m in d],0))[0]
    print('  %-24s maxRho=%.4f 替换最佳(%s)=%.6f 加为第4成员=%.6f'%(name,max(r),who,best,add))
" 2>&1 | tail -32
echo "=== CHAIN47 DONE $(date '+%m-%d %H:%M:%S') ==="
