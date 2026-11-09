#!/usr/bin/env bash
# chain46：交互项 2x2x2 部分因子（骨干 T/S × lr 2e-4/1e-4 × 增广 light/strong）
#
# 为什么这样设计
# --------------
# `131`/`132` 的 43 个独立配方全是**单因子扫描**：换一个轴、其余固定。
# 单因子可加性只在交互项为 0 时成立，而交互恰恰是「大模型需小 lr / 强增广」
# 这类教科书上最常见的效应 —— 从没测过。
#
# 8 个角的笛卡尔积要 8 个 run，但已有两个角（v72 / v92，配方逐项对齐 12ep/bs16/
# lr2e-4/wd1e-3/light），所以**只需再跑 4 个**就能得到两个完整的 2x2：
#
#                light            strong
#   T, lr2e-4    v72  0.8075 ✅    v109 待跑
#   T, lr1e-4    v107 待跑         —
#   S, lr2e-4    v92  0.8034 ✅    v110 待跑
#   S, lr1e-4    v108 待跑         —
#
# 能算出的量：
#   主效应  lr   = (v107 + v108)/2 − (v72 + v92)/2      ← 全项目 124 个 run 共用 lr=2e-4，
#                                                          这个数从没被测过
#   主效应  骨干 = (v92 + v108)/2 − (v72 + v107)/2
#   主效应  增广 = (v109 + v110)/2 − (v72 + v92)/2
#   交互 骨干×lr = (v108 − v92) − (v107 − v72)          ← 核心假设：S 需要更小 lr
#   交互 骨干×增广 = (v110 − v92) − (v109 − v72)         ← 假设：S 吃得住强增广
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

run_one() {  # $1=tag $2=model $3=lr $4=seed $5=extra
  local TAG="$1" MODEL="$2" LR="$3" SEED="$4" EXTRA="${5:-}"
  gate "$TAG"
  echo "=== $TAG START $(date '+%m-%d %H:%M:%S') ==="
  "$PY" -u code/train.py $COMMON --model "$MODEL" --lr "$LR" --seed "$SEED" \
    $EXTRA --tag "$TAG" > "runs/${TAG}.log" 2>&1
  echo "=== $TAG exit=$? $(date '+%m-%d %H:%M:%S') ==="
  tail -3 "runs/${TAG}.log"
  [ -f "runs/$TAG/best.pt" ] || { echo "!!! $TAG 缺 best.pt"; return 2; }
  "$PY" -c "
import json,sys
d=json.load(open('runs/$TAG/meta.json',encoding='utf-8')); h=d.get('history',[])
print('  ep=%d/%s best=%.6f@ep%s'%(len(h),d['args']['epochs'],d['best_auc'],d['best_epoch']))
print('  曲线:',[round(float(x.get('auc_study',x.get('auc',0))),4) for x in h])
sys.exit(0 if len(h)>=int(d['args']['epochs']) else 3)
" || { echo "!!! $TAG 未完训，禁用"; return 3; }
  # 立刻生成 valid 缓存（chain45 的教训：缓存不补 = 白跑）
  if [ ! -f "$CACHE/${TAG}_valid_fp16.npz" ]; then
    "$PY" -u tools/cache_valid_pred.py --ckpt "runs/$TAG/best.pt" --tag "$TAG" \
      >> runs/chain46_eval.log 2>&1
  fi
  [ -f "$CACHE/${TAG}_valid_fp16.npz" ] && echo "  缓存 OK" || echo "  !!! 缺缓存"
}

echo "=== CHAIN46 START $(date '+%m-%d %H:%M:%S') ==="

run_one v107_cnxT_320_lr1e4_s33   convnext_tiny  1e-4 33 ""
run_one v108_cnxS_320_lr1e4_s55   convnext_small 1e-4 55 ""
run_one v109_cnxT_320_strong_s33  convnext_tiny  2e-4 33 "--strong-aug"
run_one v110_cnxS_320_strong_s55  convnext_small 2e-4 55 "--strong-aug"

echo ""
echo "=== 2x2x2 交互分析 ==="
"$PY" -c "
import sys
sys.path.insert(0,'tools'); sys.path.insert(0,'code')
import triple_enum as T
d=T.load_all(); Y=list(d.values())[0][1]
need={'T/light/2e-4':'v72_cnxT_320_ema_auc_s33','S/light/2e-4':'v92_cnxS320_s55',
      'T/light/1e-4':'v107_cnxT_320_lr1e4_s33','S/light/1e-4':'v108_cnxS_320_lr1e4_s55',
      'T/strong/2e-4':'v109_cnxT_320_strong_s33','S/strong/2e-4':'v110_cnxS_320_strong_s55'}
v={}
print('%-16s %10s'%('cell','Study-AUC'))
for k,n in need.items():
    if n in d:
        v[k]=T.macro_auc(Y,d[n][0])[0]; print('%-16s %10.6f'%(k,v[k]))
    else: print('%-16s %10s'%(k,'缺失'))
def g(k): return v.get(k,float('nan'))
print()
T2,S2,T1,S1=g('T/light/2e-4'),g('S/light/2e-4'),g('T/light/1e-4'),g('S/light/1e-4')
Ts,Ss=g('T/strong/2e-4'),g('S/strong/2e-4')
print('主效应 lr   (1e-4 − 2e-4，平均两骨干)  = %+.6f'%(((T1+S1)-(T2+S2))/2))
print('主效应 骨干 (S − T，平均两 lr)        = %+.6f'%(((S2+S1)-(T2+T1))/2))
print('交互 骨干×lr = (S1−S2) − (T1−T2)      = %+.6f'%((S1-S2)-(T1-T2)))
print()
print('主效应 增广 (strong − light)          = %+.6f'%(((Ts+Ss)-(T2+S2))/2))
print('交互 骨干×增广 = (Ss−S2) − (Ts−T2)    = %+.6f'%((Ss-S2)-(Ts-T2)))
print()
print('逐格：T:light 2e-4=%.6f  1e-4=%.6f (Δ%+.6f)'%(T2,T1,T1-T2))
print('      S:light 2e-4=%.6f  1e-4=%.6f (Δ%+.6f)'%(S2,S1,S1-S2))
print('      T:strong 2e-4=%.6f (Δ vs light %+.6f)'%(Ts,Ts-T2))
print('      S:strong 2e-4=%.6f (Δ vs light %+.6f)'%(Ss,Ss-S2))
# 独立性：新成员与三核心的相关
from scipy.stats import rankdata
def rk(P): return np.stack([rankdata(P[:,k]) for k in range(P.shape[1])],1).ravel()
core=['v7_cnxT_320_light','v72_cnxT_320_ema_auc_s33','fixres_v31_512']
print()
print('新成员与三核心的 max Spearman（越低越有融合价值）：')
for n in ['v107_cnxT_320_lr1e4_s33','v108_cnxS_320_lr1e4_s55','v109_cnxT_320_strong_s33','v110_cnxS_320_strong_s55']:
    if n not in d: continue
    r=[abs(__import__('numpy').corrcoef(rk(d[n][0]),rk(d[m][0]))[0,1]) for m in core if m in d]
    print('  %-32s %.4f'%(n,max(r)))
" 2>&1 | tail -30
echo "=== CHAIN46 DONE $(date '+%m-%d %H:%M:%S') ==="
