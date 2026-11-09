#!/usr/bin/env bash
# 队列 40：合规「通用自然图像/公开文本」强预训练 + 标签平滑（2026-11-06）
#
# 为什么开这个队列
# -----------------
# `124` 框架审计列出 6 条盲区，逐条复核后，**真正没做过的只剩两类**：
#   ① 通用图文预训练（规则第 1 条明确 ✅；我们此前只用 ImageNet-1K/12K/21K，
#      且把「BiT 判死」误当成「强预训练全死」）；
#   ② 标签平滑（140 个 run 的 meta 里 label_smoothing 零命中）。
# 已订正的两条：valid 并入训练跑过并上线过（#14，0.7749，判负）；
# SAM/ASAM 五折配对判死（`91`）。multi-crop TTA 本日全量 1422 图实测全负
# （`runs/tta_multicrop_full.log`），不进队列。
#
# ★ 权重来源变更（2026-11-06 15:50）
# -----------------------------------
# 原计划用 timm 的 LAION-CLIP ViT-B/16 与 DINOv2 ViT-B/14，但 hf-mirror 大文件
# 实测：SSL 握手超时 / HTTP 429 / curl 直下仅 29KB/s（344MB 要 3 小时），
# 两次重试 9~11 分钟均 `Max retries exceeded`。**改用本机已缓存的完整
# OpenAI CLIP ViT-B/32 权重**（605MB pytorch_model.bin，vision tower 87.5M，
# `load_state_dict` missing_keys=0，320 输入前向正常，见 `code/model.py`）。
#
# 合规边界（规则第 1、2 条）
# --------------------------
#   ✅ openai/clip-vit-base-patch32  WIT-400M 公开图文对  MIT 许可  非 gated
#   ❌ 严禁 RETFound / CheXpert / MIMIC / 任何医学主数据集权重
#   ❌ 严禁 NC 许可、gated 模型；省赛后须补 A2/A3/A5：链接、许可证全文、
#      model card、SHA-256（见 `code/model.py` CLIP_B32_BLOB 注释）
#
# 配方说明
# --------
# ViT 全量微调 lr 5e-5（ConvNeXt-T 是 2e-4）、wd 0.05、warmup 1ep、batch 16
# （patch32 比 patch16 快 4 倍；实测 87.5M 参数显存安全）。8ep：历史
# v7/v10/v24/v31/v32/v72 峰值全在 ep6–7，留一格余量。
# v100 用 imagenet norm（可与 #17 三成员同批融合）；v101 用 CLIP 原生 norm
# （**不能与 imagenet 成员同批融合**，predict.load_models 会拒绝）。
#
# 收尾必做产物存在性检查（queue37 教训：链式脚本末尾路径展开失败会静默丢缓存）。
set -u
cd "$(dirname "$0")/.." || exit 1

# 暂停门（2026-11-06 16:03，用户「暂停一下」）：存在 runs/PAUSE 时整个队列不启动。
# 删除 runs/PAUSE 即恢复。chain40.sh 也会经过这里，所以一处即可兜住自动链条。
if [ -f runs/PAUSE ]; then
  echo "=== PAUSE: 检测到 runs/PAUSE，队列 40 不启动 $(date '+%m-%d %H:%M:%S') ==="
  cat runs/PAUSE
  exit 0
fi

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || { echo "!!! 找不到解释器 $PY"; exit 1; }

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_ETAG_TIMEOUT=30

PACK=data/pack320
for f in "$PACK/train.npy" "$PACK/train_index.csv" "$PACK/valid.npy" "$PACK/valid_index.csv"; do
  [ -f "$f" ] || { echo "!!! 缺 $f"; exit 1; }
done

COMMON="--data-root data/raw/cxr_first --img-size 320 --batch-size 16 \
--epochs 8 --warmup-epochs 1 --lr 5e-5 --weight-decay 0.05 \
--pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --select-by auc \
--ema --ema-decay 0.999 --save-last 2 --pack $PACK"

run_one() {
  local tag="$1"; shift
  echo ""
  echo "=== START $tag $(date '+%m-%d %H:%M:%S') ==="
  "$PY" -u code/train.py $COMMON --tag "$tag" "$@" 2>&1 | tee "runs/$tag.log"
  if [ ! -f "runs/$tag/best.pt" ] || [ ! -f "runs/$tag/meta.json" ]; then
    echo "!!! $tag 缺 best.pt / meta.json —— 中止队列，不往下跑"
    exit 2
  fi
  "$PY" -u tools/cache_valid_pred.py --ckpt "runs/$tag/best.pt" --tag "$tag" \
      >> runs/queue40_cache.log 2>&1
  if [ ! -f "runs/.cache_valid_pred/${tag}_valid_fp16.npz" ]; then
    echo "!!! $tag 缺唯一通路 valid 缓存 —— 中止队列"
    exit 3
  fi
  echo "=== DONE $tag $(date '+%m-%d %H:%M:%S') ==="
}

run_one v100_clip_b32_s33         --model clip_b32 --seed 33
run_one v101_clip_b32_clipnorm_s33 --model clip_b32 --seed 33 --norm clip
run_one v102_clip_b32_ls05_s42    --model clip_b32 --seed 42 --label-smoothing 0.05
echo "ALL_DONE $(date '+%m-%d %H:%M:%S')"
