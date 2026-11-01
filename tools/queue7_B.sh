#!/usr/bin/env bash
# ============================================================================
# 队友 B 今晚队列（2026-11-01 23:20 → 约 04:50）
#
# 目的：把「pad 增强」这一个假设做实到可以押配额。
# 不是开新方向——新方向已经没有了（本地 0.810 封顶、448 到顶、强度增强饱和、
# 融合饱和）。今晚唯一要回答的问题是：
#     「把训练时的随机裁剪换成 pad+缩放，到底能不能涨？」
#
# 为什么是这件事（47 号 §3）：
#   现在的 FastAug 从图里随机裁 85~100% 再放大到目标尺寸 → 训练样本被放大 1.00~1.08 倍；
#   而推理是整图、不放大。实测 v7 在 crop_85（放大 1.18）下掉 0.0086 —— 若它真学到
#   裁剪不变性不该掉这么多，说明它学到的是「局部放大」先验。pad 把推理点放回分布内部。
#
# 设计要点：全部与**已有 crop 版基线严格同 seed 配对**，同机器、同 pack、同配方，
#   唯一变量 --pad-aug。配对 Δ 的 sd ≈ 0.006（44 号 §4），4 对同向才可信。
#
# 用法：
#   bash tools/queue7_B.sh              # 跑完 8 个
#   bash tools/queue7_B.sh --dry-run    # 只打印将要执行的命令
#   PY=/path/to/python bash tools/queue7_B.sh
# ============================================================================
set -u
cd "$(dirname "$0")/.." || exit 1

DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

# ---- 解释器 ----
PY="${PY:-}"
if [ -z "$PY" ]; then
  for c in "E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe" \
           "python" "python3"; do
    if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
echo "[PY] $PY"
$PY -c "import torch;print('[torch]',torch.__version__,'cuda',torch.cuda.is_available())" || exit 1

# ---- 预检：不能静默跳过的问题全部硬报错 ----
# 文件检查只在真跑时做（--dry-run 允许在没有 pack 的机器上试跑，看命令是否正确）
if [ "$DRY" != "1" ]; then
  for f in data/pack384/train.npy data/pack384/valid.npy \
           data/pack320/train.npy data/pack320/valid.npy; do
    [ -f "$f" ] || { echo "!!! 缺 $f —— 先跑 tools/pack_npy.py --size 384 / 320"; exit 1; }
  done
fi
grep -q "pad_aug" code/train.py || {
  echo "!!! code/train.py 里没有 --pad-aug —— 请先 git pull（2026-11-01 的提交）"; exit 1; }
grep -q "self.pad" code/data.py || {
  echo "!!! code/data.py 里没有 pad 实现 —— 请先 git pull"; exit 1; }

COMMON="--data-root data/raw/cxr_first --model convnext_tiny --epochs 10 \
--warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 --pos-weight auto --pos-weight-cap 5.0 \
--dropout 0.15 --select-by auc --ema --ema-decay 0.999 --save-last 2"

run_one () {
  local TAG="$1"; shift
  local LOG="runs/$TAG.log"
  mkdir -p runs
  echo ""
  echo "=== START $TAG $(date '+%m-%d %H:%M:%S') ==="
  if [ "$DRY" = "1" ]; then
    echo "  $PY -u code/train.py $* --tag $TAG"
    return 0
  fi
  if ! $PY -u code/train.py "$@" --tag "$TAG" > "$LOG" 2>&1; then
    echo "!!! FAIL $TAG --- tail ---"
    tail -15 "$LOG"
    return 1
  fi
  # 校验 pad 真的生效（防止"参数没接上"这类静默 bug）
  if ! grep -q '"pad_aug": true' "runs/$TAG/meta.json"; then
    echo "!!! $TAG 的 meta 里 pad_aug 不是 true —— 增强没生效，这个 run 作废"
    return 1
  fi
  grep -o '"best_auc": [0-9.]*' "runs/$TAG/meta.json" | tail -1
  grep -o '"best_epoch": [0-9]*'  "runs/$TAG/meta.json" | tail -1
  echo "=== OK $TAG $(date '+%H:%M:%S') ==="
}

# ============================================================================
# 第一段：384 + pad，5 个 seed（与 s11/s12/s21/s22 严格配对）
#   约 45 分钟/个，5 个 ≈ 3h45m
# ============================================================================
for s in 11 12 21 22 42; do
  run_one "v42_pad384_s$s" $COMMON --img-size 384 --batch-size 16 \
    --pack data/pack384 --seed "$s" --pad-aug
done

# ============================================================================
# 第二段：320 + pad，3 个 seed（跨机核对主机的 v36_cnxT_320_pad，同配方 seed42）
#   约 35 分钟/个，3 个 ≈ 1h45m
# ============================================================================
for s in 11 12 42; do
  run_one "v43_pad320_s$s" $COMMON --img-size 320 --batch-size 16 \
    --pack data/pack320 --seed "$s" --pad-aug
done

# ============================================================================
# 汇总：pad 配对表（Δ 的符号比大小重要）
# ============================================================================
echo ""
echo "=== 队列结束 $(date '+%m-%d %H:%M:%S') ==="
$PY - <<'EOF'
import json, os
# 基线 = 她自己机器上已跑完的 crop 版（同 pack384 / 同配方 / 同 seed）
BASE = {"11": ("s11", 0.7956), "12": ("s12", 0.8038),
        "21": ("s21", 0.8033), "22": ("s22", 0.8049)}
print("\n=== pad vs crop 配对（384）===")
print(f"{'seed':>5}{'crop':>10}{'pad':>10}{'Δ':>9}")
ds = []
for s, (nm, b) in BASE.items():
    m = f"runs/v42_pad384_s{s}/meta.json"
    if not os.path.exists(m):
        print(f"{s:>5}{b:>10.4f}{'---':>10}")
        continue
    j = json.load(open(m))
    d = j["best_auc"] - b
    ds.append(d)
    print(f"{s:>5}{b:>10.4f}{j['best_auc']:>10.4f}{d:>+9.4f}")
if ds:
    import statistics as st
    print(f"\n配对 Δ：均值 {st.mean(ds):+.4f}   sd {st.stdev(ds) if len(ds)>1 else float('nan'):.4f}"
          f"   同向 {sum(1 for d in ds if d>0)}/{len(ds)}")
    print("判读：≥3/4 同向且均值 ≥ +0.003 → 成立；否则不成立")

print("\n=== 320 跨机核对（对照主机 v36 = ?）===")
print(f"{'tag':<22}{'best_auc':>10}{'ep':>5}")
for s in ("11", "12", "42"):
    m = f"runs/v43_pad320_s{s}/meta.json"
    if os.path.exists(m):
        j = json.load(open(m))
        print(f"v43_pad320_s{s:<12}{j['best_auc']:>10.4f}{j['best_epoch']:>5}")
    else:
        print(f"v43_pad320_s{s:<12}{'---':>10}")
print("\nseed42 应与主机 v36_cnxT_320_pad 相差 ≤0.003（跨机噪声 0.0035，41 号）")
EOF
