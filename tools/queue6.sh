#!/usr/bin/env bash
# 2026-11-01 22:50 队列 6：pad 增强
#
# 起因：tools/aug_probe.py 实测（47 号 §1）——
#   强度扰动（gamma/亮度/模糊/噪声）平均 Δmacro = −0.0024 → 已饱和，加不加一样
#   几何扰动（crop 75%）Δmacro = −0.0181 → 是纯损失
# 所以原定的 v34「384 + 强增强」不是有效方向：它的两个"可能改 gap"的分量（crop/erase）
# 在本地就是负的，且机制上伤 Emphysema −0.043 / Atelectasis −0.030 这些靠局部纹理的类。
#
# 换成的假设（47 号 §3）：真正的缺陷是「训练裁 85~100%（= 放大 0~8%）、推理不裁」。
# 实测证据：v7 在 crop_85（放大 1.18）下掉 0.0086 —— 若学到真不变性不该掉这么多，
# 说明它学到的是"局部放大"先验。pad 把推理点（zoom=1.0）放回训练分布内部。
#
# 设计：与 v32_v7_auc42 **逐字同配方**，唯一变量是 --pad-aug。
#   v32 = v7 配方的合规重训（320 / 10 轮 / lr2e-4 / wd1e-3 / dropout0.15 / select-by auc / seed42）
#   → Δ 只能归因于增强口径，这也是本项目第一次做"增强"的干净单因子对照。
#
# 等待策略：轮询显存，等 queue5 的 v33/v34/v35 全部跑完再开跑（最长等 10 小时）。
set -u
cd "E:/python/project/人工智能挑战赛" || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"

run_one () {
  local TAG="$1"; shift
  echo ""
  echo "=== START $TAG $(date '+%m-%d %H:%M:%S') ==="
  if ! $PY -u code/train.py "$@" --tag "$TAG" > "runs/$TAG.log" 2>&1; then
    echo "!!! FAIL $TAG --- tail ---"
    tail -15 "runs/$TAG.log"
    return 1
  fi
  grep -o '"best_auc": [0-9.]*' "runs/$TAG/meta.json" | tail -1
  grep -o '"best_epoch": [0-9]*'  "runs/$TAG/meta.json" | tail -1
  echo "=== OK $TAG $(date '+%H:%M:%S') ==="
}

# ---- 等 GPU 真的空出来 ----
# ⚠️ 判据：显存 < 1500 MiB **连续 3 次**（3 分钟），不能只看一次瞬时值。
#   queue5 的 run 之间（run_one 返回 → 下一个 python 启动）有 1~2 秒空隙，
#   那一刻显存会掉到 0。若恰好在这个空档轮询到，queue6 会插进去，
#   于是两个 run 真的同时抢 8GB → OOM 或双双变慢。
#   训练期实测占用：320→约 2.5G，384→约 3.5G，448→约 4.9G；空载 < 1.2G。
# 不能用 --query-compute-apps：WDDM 下它把桌面/浏览器等 30+ 个进程一起列出，
# 永远不为空（实测 32 个）。
# 不能用 queue5.log 的结束标记：bash 的 stdout 重定向到文件是块缓冲（4KB），
# echo 的行会滞留在内存里，日志看起来"不动"但队列其实还在跑。
echo "=== WAIT_GPU $(date '+%m-%d %H:%M:%S') ==="
waited=0
idle=0
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
  if [ -n "$used" ] && [ "$used" -lt 1500 ] 2>/dev/null; then
    idle=$((idle + 1))
  else
    idle=0
  fi
  if [ "$idle" -ge 3 ]; then
    break
  fi
  sleep 60
  waited=$((waited + 60))
  if [ "$waited" -gt 43200 ]; then
    echo "!!! 等待超时 12 小时，放弃"; exit 1
  fi
  if [ $((waited % 600)) -eq 0 ]; then
    echo "  ... 等待中 ${waited}s（显存 ${used:-?} MiB，连续空 ${idle}/3）"
  fi
done
echo "=== GPU_FREE $(date '+%m-%d %H:%M:%S')（等了 ${waited}s，连续 3 次 <1500MiB）==="

# ---- v36：pad 增强（唯一变量）----
run_one v36_cnxT_320_pad \
  --data-root data/raw/cxr_first --model convnext_tiny --img-size 320 \
  --batch-size 16 --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
  --pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 \
  --pack data/pack320 --select-by auc --seed 42 --pad-aug

echo ""
echo "=== 队列结束 $(date '+%m-%d %H:%M:%S') ==="
$PY - <<'EOF'
import json, os
print(f"{'tag':<26}{'best_auc':>10}{'ep':>5}")
for t in ('v32_v7_auc42', 'v36_cnxT_320_pad'):
    m = os.path.join('runs', t, 'meta.json')
    if not os.path.exists(m):
        print(f"{t:<26}{'---':>10}")
        continue
    j = json.load(open(m))
    print(f"{t:<26}{j['best_auc']:>10.4f}{j['best_epoch']:>5}")
EOF
