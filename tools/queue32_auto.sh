#!/usr/bin/env bash
# queue32 · 等 GPU 空闲 → ① clean 版判决 ② TTA 验证
#
# 为什么不用固定 sleep
# --------------------
# `queue26` 抢跑的教训：队列由上层任务管理器启动时，本 shell 用 pgrep 看不到，
# 结果两个任务并发抢 8GB 显存（4789MiB），被迫 kill -9 重来。
# 这里改用**显存+利用率双判据、连续 3 次（间隔 30s）都空闲**才启动，
# 不依赖任何进程名判断。
#
# 阈值依据：训练时实测 3000~3500MiB / 95%+；纯桌面 WDDM 占用 1000~1200MiB / 0~5%。
# 取 2000MiB + 20% 落在两者之间，不会误判。
#
# 产出
# ----
#   ①  clean 版三成员融合分 → 判定是否 >= 0.8124（109 号 §3.3 的 C 方案判决线）
#   ②  TTA 三成员融合分 + 配对 SE + 延迟 → 判定是否值得动交付物
#
# 注意：本脚本只读权重、只写 runs/ 下的缓存，不碰材料包、不占提交配额。

set -u
cd "$(dirname "$0")/.." || exit 1

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"

echo "[queue32] $(date '+%m-%d %H:%M:%S') 等待 GPU 空闲（连续 3 次，间隔 30s）..."
idle=0
tries=0
while [ "$idle" -lt 3 ]; do
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
  mem=${mem:-99999}; util=${util:-99}
  if [ "$mem" -lt 2000 ] && [ "$util" -lt 20 ]; then
    idle=$((idle+1))
  else
    idle=0
  fi
  tries=$((tries+1))
  echo "[queue32]   mem=${mem}MiB util=${util}%  idle=${idle}/3  (check ${tries})"
  [ "$idle" -ge 3 ] && break
  # 硬超时：40 分钟还不空闲说明有问题，退出而不是无限等
  if [ "$tries" -ge 80 ]; then
    echo "[queue32] !!! 等待超时（40 分钟），放弃"
    exit 1
  fi
  sleep 30
done

echo "[queue32] $(date '+%m-%d %H:%M:%S') GPU 空闲，开始"

# ---------- ① clean 版判决 ----------
echo
echo "==================== ① clean 版（select_by=auc）判决 ===================="
if [ -f "runs/v7_clean_auc/best.pt" ] && [ -f "runs/v7_clean_auc/meta.json" ]; then
  bash tools/queue31_clean_eval.sh 2>&1
else
  echo "[queue32] !!! 缺 runs/v7_clean_auc/best.pt，跳过 ①"
fi

# ---------- ② TTA 验证 ----------
echo
echo "==================== ② TTA（原图+水平翻转）验证 ===================="
"$PY" -u tools/tta_valid.py --tag tta3 2>&1

echo
echo "[queue32] $(date '+%m-%d %H:%M:%S') 全部完成"
