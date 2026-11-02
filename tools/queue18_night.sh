#!/usr/bin/env bash
# queue18_night.sh — 11/3 夜班（队长机，00:30 → 约 06:00）
#
# 定位：**补成员多样性**，不是开新方向。
#   开新方向前三关（README）已过：
#     1. 未试过吗 → convnext_tiny 同族换 seed / 换尺寸组合，明确不是新族
#     2. 跑完过吗 → 每个 run 都跑满 12 轮，不中途止损，meta.history 长度必须 = 12
#     3. 是一个族吗 → 全部 convnext_tiny，变量只有 (尺寸, seed)，互相可比
#
# 铁律：
#   - `--pos-weight-cap 5.0` 必传（train.py 默认 10.0，全仓 85 run 用 5.0，不传不可比）
#   - 全部 `--select-by auc` + `--ema`（v31 配方，全仓最强单模 0.8063）
#   - 判据：单模 valid AUC ≥ 0.8054（v7 线）才值得进融合池；低于线只记录不决策
#
# 为什么先等：8GB 卡，cost.py 推理占 1.8GB，训练 @384 要 5~6GB，同跑会 OOM 或拖慢误判延迟。

set -u
cd "E:/python/project/人工智能挑战赛" || { echo "[致命] 目录不存在"; exit 1; }

V="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
if [ ! -x "$V" ]; then
  V="$(command -v python || command -v python3)"
  echo "[警告] 首选解释器不存在，回落到 $V"
fi
echo "[解释器] $V"
"$V" -c "import torch;print('[torch]',torch.__version__, torch.cuda.is_available())" || { echo "[致命] torch 不可用"; exit 1; }

COMMON=(--data-root data/raw/cxr_first --weight-decay 1e-3 --dropout 0.15
        --pos-weight auto --pos-weight-cap 5.0
        --select-by auc --ema --ema-decay 0.999
        --amp-dtype fp16 --save-last 3 --workers 0)

# ---------- 1) 等日历构建退出 ----------
echo "[等待] 检测 runs/queue17.log 是否已写 '## 结束' …"
for i in $(seq 1 240); do
  if grep -q "^## 结束" runs/queue17.log 2>/dev/null; then
    echo "[等待] 已结束（第 ${i} 次检查）"; break
  fi
  if [ "$i" = "240" ]; then echo "[警告] 等满 40 分钟仍未结束，强行开跑"; fi
  sleep 10
done

# ---------- 2) 逐 run ----------
run () {
  local tag="$1"; shift
  local t0; t0=$(date '+%m-%d %H:%M')
  echo ""
  echo "════════════════════════════════════════════════════"
  echo "  ${t0}  START  ${tag}"
  echo "  $*"
  echo "════════════════════════════════════════════════════"
  if [ -f "runs/${tag}/best.pt" ]; then
    echo "[跳过] runs/${tag}/best.pt 已存在，不重跑（防覆盖）"
    return 0
  fi
  "$V" code/train.py "${COMMON[@]}" --tag "$tag" "$@"
  local rc=$?
  echo "  ${tag} 退出码 ${rc} ｜ $(date '+%m-%d %H:%M')"
  if [ -f "runs/${tag}/meta.json" ]; then
    "$V" - "$tag" <<'PY'
import json,sys
t=sys.argv[1]
d=json.load(open(f'runs/{t}/meta.json'))
h=d.get('history',[])
print(f"  [结果] {t}  best_auc={d.get('best_auc'):.4f}  ep{d.get('best_epoch')}  轮数={len(h)}")
print(f"  [判据] 0.8054 线：" + ("过线，进融合池" if d.get('best_auc',0)>=0.8054 else "未过线，只记录"))
PY
  fi
}

# 顺序按「信息量/小时」排：先最强配方换 seed，再原生 448，最后 320 新组合。
run v70_cnxT_384_ema_auc_s31 --model convnext_tiny --img-size 384 --batch-size 12 \
    --epochs 12 --lr 2e-4 --pack data/pack448 --seed 31

run v71_cnxT_448_ema_auc_s32 --model convnext_tiny --img-size 448 --batch-size 12 \
    --epochs 12 --lr 2e-4 --pack data/pack448 --seed 32

run v72_cnxT_320_ema_auc_s33 --model convnext_tiny --img-size 320 --batch-size 16 \
    --epochs 12 --lr 2e-4 --pack data/pack320 --seed 33

run v73_cnxT_384_ema_auc_s34 --model convnext_tiny --img-size 384 --batch-size 12 \
    --epochs 12 --lr 2e-4 --pack data/pack448 --seed 34

echo ""
echo "════════════════════════════════════════════════════"
echo "  $(date '+%m-%d %H:%M')  queue18 全部结束"
echo "════════════════════════════════════════════════════"

# ---------- 3) 汇总 ----------
"$V" - <<'PY'
import json,os
tags=['v70_cnxT_384_ema_auc_s31','v71_cnxT_448_ema_auc_s32','v72_cnxT_320_ema_auc_s33','v73_cnxT_384_ema_auc_s34']
print("\n标签\t\t\t\tsize\tbest_auc\t轮数\t过线")
for t in tags:
    p=f'runs/{t}/meta.json'
    if not os.path.exists(p):
        print(f"{t}\t-\t-\t-\t缺"); continue
    d=json.load(open(p)); a=d.get('args',{}); b=d.get('best_auc') or 0
    print(f"{t}\t{a.get('img_size')}\t{b:.4f}\t{len(d.get('history',[]))}\t{'✅' if b>=0.8054 else '❌'}")
PY
