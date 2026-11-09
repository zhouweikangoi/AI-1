#!/usr/bin/env bash
# chain50：对抗 λ 预热（修 v122 的写法错误）+ v124 配方扩展
#
# 为什么是这两件事（2026-11-08 13:50）
# ------------------------------------
# chain49 的四个 rec run 全部为负，且**负得很有结构**：
#   v125 rec0.1/2e-4  0.802046  AP 0.730532  （AP −0.0096，非AP 持平）
#   v126 rec0.1/1e-4  0.799081  AP 0.718811  （AP −0.0213，非AP +0.0032）
#   v127 rec0.3/1e-4  0.802364  AP 0.726150  （AP −0.0140，非AP +0.0055）
#   v128 rec0.1/8ep   0.800537  AP 0.719968  （AP −0.0201，非AP +0.0052）
# 四个点全部是「用 AP 换非AP」：非AP 略涨、AP 大跌，总体净负。机制清楚
# （重建要求特征保留像素级结构，占用分类头容量），换分辨率不改变机制
# → v129（rec@448，90min）已终止，rec 这条线判负。
#
# 剩下两条：
#   A. 对抗去偏置 —— v122 崩了，但那是**我们写错了调度**（常数 0.2 从第一步反传），
#      不是方法本身无效。加 --adv-ramp-epochs 后重测，这是唯一还有正向预期的方法路径。
#   B. v124 配方（6ep/1e-4）扩展 —— 目前最好的单模配方（0.810378，AP 0.742462 史上最高），
#      只需要 23 分钟/个，能直接给融合池补低相关成员，并在 448 上验证早停轴。
#
# ★ 合规：不读 test 任何字段；对抗只用 train 的体位标签（官方字段）；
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
      >> runs/chain50_eval.log 2>&1
  fi
  [ -f "$CACHE/${TAG}_valid_fp16.npz" ] && echo "  缓存 OK" || echo "  !!! 缺缓存"
}

echo "=== CHAIN50 START $(date '+%m-%d %H:%M:%S') ==="
wait_gpu

# ── 冒烟：只验 adv+ramp 训练链路通（1 轮），不参与判决 ─────────────────────
gate smoke_advramp
echo "=== SMOKE adv-ramp 链路 $(date '+%m-%d %H:%M:%S') ==="
"$PY" -u code/train.py $COMMON --epochs 1 --model convnext_tiny --lr 2e-4 --seed 33 \
  --adv-view 0.2 --adv-ramp-epochs 1 --tag _smoke_advramp > runs/_smoke_advramp.log 2>&1
if [ -f runs/_smoke_advramp/best.pt ]; then
  echo "  adv-ramp 链路 OK（1 轮通）"
  grep -E "体位对抗|λ" runs/_smoke_advramp.log | head -3
  rm -rf runs/_smoke_advramp runs/_smoke_advramp.log
else
  echo "  !!! adv-ramp 链路失败"
  tail -20 runs/_smoke_advramp.log
  echo "=== CHAIN50 ABORT ==="
  exit 2
fi

# ── A. 对抗 λ 预热：与 v122 只差 --adv-ramp-epochs ────────────────────────
# v122 = T/320/12ep/light/2e-4/EMA0.999/adv0.2 无预热 → 0.5658 崩塌（best 停在 ep1）
run_one v131_adv02_ramp4 2e-4 33 12 "--adv-view 0.2 --adv-ramp-epochs 4"

# ── B. v124 配方扩展（6ep / 1e-4，与 v124 只差一个因子）────────────────────
# B1 448：v124 的 6ep 早停配方 + 项目最强单因子
run_one v132_lr1e4_6ep_448 1e-4 33 6 \
  "--img-size 448 --pack data/pack448 --batch-size 12"
# B2/B3 同配方换 seed：单模第一是否可复现，同时给融合补低相关成员
run_one v133_lr1e4_6ep_s44 1e-4 44 6 ""
run_one v134_lr1e4_6ep_s55 1e-4 55 6 ""

echo "=== CHAIN50 DONE $(date '+%m-%d %H:%M:%S') ==="
