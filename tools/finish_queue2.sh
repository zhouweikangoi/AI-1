#!/usr/bin/env bash
# 队列2 收尾：等 s22 训完 -> 给三个 v31 run 建 valid 缓存 -> 算融合
# 由受管后台启动；不要用 nohup（历史坑：外层 bash 立即返回，子进程被回收）
set -u
cd "E:/python/project/人工智能挑战赛" || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
TARGET="runs/v31_384ema_s22/meta.json"
LOG="runs/v31_384ema_s22.log"

# 坑：train.py 每轮都写一次 meta.json，所以「meta.json 存在」≠ 训练结束。
# 正确信号是日志里的「[完成]」行（或 best.pt 的 mtime）。2026-11-01 踩过。
echo "=== 等待 s22 训练完成 $(date '+%H:%M:%S') ==="
while ! { [ -f "$TARGET" ] && grep -q "\[完成\]" "$LOG" 2>/dev/null; }; do sleep 30; done
echo "=== 队列结束 $(date '+%H:%M:%S') ==="
sleep 5

for tag in v31_384ema_auc v31_384ema_s21 v31_384ema_s22; do
  if [ -f "runs/.cache_valid_pred/${tag}_valid_fp16.npz" ]; then
    echo "--- $tag 缓存已存在，跳过"
    continue
  fi
  echo "--- cache $tag $(date '+%H:%M:%S')"
  $PY -u tools/cache_valid_pred.py --tag "$tag" --ckpt "runs/$tag/best.pt" || echo "!!! $tag 缓存失败"
done

echo "=== 融合核算 $(date '+%H:%M:%S') ==="
$PY -u tools/v31_fusion.py
echo "=== 全部完成 $(date '+%H:%M:%S') ==="
