#!/usr/bin/env bash
# queue19_fix.sh — 修 D4a / D4b 的成员错位（v40_384ema_s22 → v31_384ema_s22）
#
# 事故（2026-11-03 01:20 发现）
# ----------
# `63` §3 的候选表写 "v7@320 + s22@384 + v31auc@448 = 0.8121"，这个 0.8121 是用
# **v31_384ema_s22**（我方 seed，单模 0.8044）算的。
# 但 `queue17_calendar.sh` 的 build 行把它填成了 **v40_384ema_s22**（队员B 的 seed，
# 单模 0.7974）—— 两个是不同 run，单模差 0.0070。
#
# 实测（本机 valid 缓存，等权）：
#   v7 + v40s22@384 + v31auc@448 = 0.8096   ← 现在是这个（虚标 0.8121，高 0.0025）
#   v7 + v31s22@384 + v31auc@448 = 0.8121   ← 应该是这个
#
# 其余 7 个候选已逐个复核，标注与实测一致（D4d 0.8117 ✅ / D4e 0.8115 ✅ /
# D4c 0.8118 ✅ / D4i 0.8112 ✅），**只有 D4a / D4b 错位**。
#
# 为什么等 queue18
# ----------
# 8GB 卡。训练 @384 占 4GB，`cost.py` 计时段再抢会同时坏两件事：训练变慢、
# 延迟测到 90ms+ 逼近红线导致 make_sub 自动中止该条。所以本脚本挂在训练后面跑。
#
# 用法
#   bash tools/queue19_fix.sh          # 自动等 queue18 结束
set -u
cd "$(dirname "$0")/.." || exit 1

if [ -n "${PY:-}" ] && [ -x "${PY}" ]; then :
elif [ -x "E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe" ]; then
  PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
elif command -v python >/dev/null 2>&1; then PY="$(command -v python)"
elif command -v python3 >/dev/null 2>&1; then PY="$(command -v python3)"
else echo "!!! 找不到解释器"; exit 1
fi
echo "[解释器] $PY"

echo "[等待] queue18 结束（看 runs/queue18.log 的收尾行）…"
for i in $(seq 1 400); do
  if grep -q "queue18 全部结束" runs/queue18.log 2>/dev/null; then
    echo "[等待] 已结束（第 ${i} 次检查）"; break
  fi
  if [ "$i" = "400" ]; then echo "[警告] 等满 66 分钟仍未结束，强行开跑"; fi
  sleep 10
done

# 成员存在性硬检查（不许静默跳过）
for t in v31_384ema_s22 v7_cnxT_320_light v31_384ema_auc; do
  if [ ! -f "runs/$t/best.pt" ]; then
    echo "!!! 缺 runs/$t/best.pt —— 中止，不要构建半成品"; exit 1
  fi
done

build () {
  local tag="$1" sizes="$2"
  echo ""
  echo "════════════════════════════════════════════════════"
  echo "  $(date '+%m-%d %H:%M')  FIX $tag  sizes=$sizes"
  echo "════════════════════════════════════════════════════"
  if ! "$PY" -u tools/make_sub.py v7_cnxT_320_light v31_384ema_s22 v31_384ema_auc \
        --sizes "$sizes" --tag "$tag" 2>&1 | tee "runs/build_${tag}.log"; then
    echo "!!! $tag 构建失败 —— 看 runs/build_${tag}.log"; return 1
  fi
  local f; f=$(grep -oE "submission_${tag}_[A-Za-z0-9_]+\.csv" "runs/build_${tag}.log" | tail -1)
  echo "  → $f"
  echo "     裸 sha   $(sha256sum "$f" | cut -c1-16)   （工作区 CRLF 版）"
  echo "     归一 sha $(sed 's/\r$//' "$f" | sha256sum | cut -c1-16)   （CRLF→LF，跨平台可比）"
  echo "     大小     $(stat -c %s "$f") B ｜ 行数 $(wc -l < "$f")"
}

build D4a_fix "320,384,448"
build D4b_fix "320,384,512"

echo ""
echo "════════════════════════════════════════════════════"
echo "  $(date '+%m-%d %H:%M')  queue19 结束"
echo "════════════════════════════════════════════════════"
echo "替换关系：11/3 用 D4a_fix（本地 0.8121），11/4 用 D4b_fix（本地 ≈0.8123）"
echo "旧的 D4a/D4b 文件保留但**不要发**（本地只有 0.8096，比标注低 0.0025）"
