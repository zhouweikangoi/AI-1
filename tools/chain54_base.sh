#!/usr/bin/env bash
# chain54：convnext_base 容量实验
#
# 【为什么开这条链】
# `141` 测出 test 只有 136 个患者，配对差异的分辨率是 ±0.008（2σ）。
# 过去 6 天所有改动都在 0.001~0.002，**全部落在尺子刻度以下**，所以读数随机。
# 训练侧其它轴（lr/增广/骨干族/loss/辅助任务/关系层/重建/对抗）已全部否证，
# 唯一没动过的是**容量本身**：28M(tiny) → 88M(base)。
# 这是现在唯一能产生 ≥0.008 量级改动的旋钮。
#
# 【实测】
# convnext_base @320 bs12：显存 3.2~3.8GB（8GB 卡充裕），678s/epoch，
# 权重 fp32 350MB（500MB 红线内，但融合里**只能放 1 个 base**）。
# 冒烟 ep1 Study-AUC 0.7628（tiny 同期约 0.75~0.76）→ 容量没白给。
#
# 【配方对齐】
# v72  = T@320 12ep bs16 lr2e-4 wd1e-3 EMA.999 light aug pack320  ← v140 对标
# v124 = T@320  6ep bs16 lr1e-4 同上                              ← v141 对标
# 只有 model 与 batch_size 变了（bs16→12 是显存安全余量，梯度累积参数未动）。
#
# 【判据】
# 单模 ≥ 0.8150 才值得进融合（tiny 最好的 v124 = 0.8104，要高出 0.005
# 才能让「1 base + 1 tiny」的双成员组合摸到 0.818，才有 ≥0.008 的线上可识别空间）。
# 低于 0.8120 → 容量这条路也判负，项目结在 #17。
set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
mkdir -p runs

COMMON="--data-root data/raw/cxr_first --img-size 320 --weight-decay 1e-3 \
--pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --select-by auc \
--ema --ema-decay 0.999 --pack data/pack320 --model convnext_base"

wait_gpu () {
  for i in $(seq 1 240); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    # 本机空载基线就有 ~1450MiB（桌面/浏览器 GPU 加速），阈值必须放到 2500，
    # 否则永远等不到「空闲」。训练态 base@320bs12 约 3.8GB，两者可区分。
    if [ "${used:-9999}" -lt 2500 ]; then return 0; fi
    sleep 10
  done
  echo "!! GPU 一直不空闲，放弃"; return 1
}

run_one () {  # tag lr seed epochs bs
  local tag="$1" lr="$2" seed="$3" eps="$4" bs="$5"
  if [ -f "runs/$tag/meta.json" ]; then echo "=== 跳过 $tag（已完成）==="; return 0; fi
  wait_gpu || return 1
  if [ -f runs/PAUSE ]; then echo "=== PAUSE，停在 $tag ==="; return 2; fi
  echo "=== $tag  $(date '+%m-%d %H:%M:%S')  lr=$lr seed=$seed ep=$eps bs=$bs ==="
  $PY -u code/train.py $COMMON --batch-size "$bs" --epochs "$eps" --warmup-epochs 1 \
      --lr "$lr" --seed "$seed" --tag "$tag" 2>&1 | tail -n 40
  echo "=== $tag 结束  $(date '+%H:%M:%S') ==="
}

# ---------- 阶段 A：对齐 v72 的 12ep 配方 ----------
# 若 base 的容量增益真实存在，这一格应该显著高于 v72 的 0.807530（缓存口径）
run_one v140_cnxB_320_12ep_s33 2e-4 33 12 12

# ---------- 阶段 B：对齐 v124 的 6ep / lr1e-4 配方 ----------
# tiny 上 6ep 略优于 12ep（+0.0007，噪声内）；base 上若也成立，则训练成本减半
run_one v141_cnxB_320_6ep_s33  1e-4 33  6 12

echo "=== chain54 全部完成  $(date '+%m-%d %H:%M:%S') ==="
