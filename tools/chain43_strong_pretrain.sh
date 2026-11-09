#!/usr/bin/env bash
# chain43：把两份合规强预训练权重接进训练，各跑 20ep 受控训练（2026-11-07）
#
# 背景（`127` §4）：`125` 判「LAION/DINOv2 权重不可达」是只测了 model.safetensors
# （xet CDN 限流）导致的误判。改 pytorch_model.bin 后 2 分钟下完两份，
# code/model.py 已改为只在 pretrained=True 时从 data/pretrained/ 加载，
# pos_embed 在**权重侧**插值到 320（CLIP 197→401 / DINOv2 1370→485），
# 因此 predict.py / cost.py 的 build_model(name, False)+load_state_dict(best.pt)
# strict=True 可加载，评测机不需要这两个 345MB bin。
#
# ★ 为什么是 20ep（不能省）
#   chain41 的 8ep 让 B/32 三个 run 的 best 全落在最后一轮，构成「欠拟合混杂」，
#   被迫再跑 chain42 补 20ep 才排除（峰值 ep13）。重演一次会白烧 1 小时以上。
#   v103（B/32, 20ep, clip norm）是现成基线；本次 v104 与它**只差权重**，
#   20ep 对齐后 `v103 ↔ v104` 才是干净对照。
#
# ★ 为什么用 imagenet norm（而不是 CLIP 原生 norm）
#   predict.py:145-148 会拒绝归一化方案不一致的混融。v101 用 clip norm 更好，
#   但它的 kd_eval 只能本地诊断，不能进提交包。本次两个 run 都用 imagenet norm：
#   DINOv2 的 timm pretrained cfg 本就是 ImageNet mean/std（原生方案），
#   CLIP-B/16 用 imagenet norm 在 v100 已验证可训。若 Δ 转正即可直接构提交。
#
# 配方（与 chain42 逐项对齐，只换 model）
#   lr 5e-5 / wd 0.05 / warmup 1ep / bs16 / EMA 0.999 / select_by auc / seed33
#   ⚠️ 不提 lr —— `116` 的「loss 降慢 ⇒ lr 太小」已被 ConvNeXt-S 证伪
#
# 判据（跑完看数据，不预设结论）
#   ① 唯一通路四成员 Δ > 0 且 best_epoch 不在末轮 → 可构提交候选，回填 gap
#   ② Δ ≤ 0 → 与 `122` 标定机制一致（弱成员在 OOD 稀释），通用预训练轴封死
#   ③ best_epoch == 20 且曲线仍升 → 仍欠拟合，需再给 epoch（不是判负证据）
#
# 合规（规则第 1、2 条）
#   ✅ LAION-2B 通用图文 / LVD-142M 自然图像，均 apache-2.0、非 NC、非 gated、非医学
#   ❌ 严禁 RETFound / CheXpert / MIMIC 等医学主数据集权重
#   若任一 run 进材料包，须补 A2/A3/A5：链接、许可证全文、SHA-256、model card
set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
CACHE=runs/.cache_valid_pred
[ -x "$PY" ] || { echo "!!! 找不到解释器 $PY"; exit 1; }

for f in data/pretrained/clip_b16_laion2b.bin data/pretrained/dinov2_b14_lvd142m.bin \
         data/pack320/train.npy data/pack320/train_index.csv \
         data/pack320/valid.npy data/pack320/valid_index.csv; do
  [ -f "$f" ] || { echo "!!! 缺 $f"; exit 1; }
done

gate() {
  if [ -f runs/PAUSE ]; then
    echo "=== PAUSE 命中，链条在阶段 [$1] 停止 $(date '+%m-%d %H:%M:%S') ==="
    exit 0
  fi
}

COMMON="--data-root data/raw/cxr_first --img-size 320 --batch-size 16 \
--epochs 20 --warmup-epochs 1 --lr 5e-5 --weight-decay 0.05 \
--pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --select-by auc \
--ema --ema-decay 0.999 --save-last 2 --pack data/pack320 --seed 33"

run_one() {
  local tag="$1" model="$2" log="$3"
  local RUN="runs/$tag"
  echo ""
  echo "=== START $tag ($model) $(date '+%m-%d %H:%M:%S') ==="
  "$PY" -u code/train.py $COMMON --model "$model" --tag "$tag" > "$log" 2>&1
  echo "=== TRAIN exit=$? $(date '+%m-%d %H:%M:%S') ==="
  tail -4 "$log"

  # 产物存在性 + 完训检查（queue37 / chain41 纪律）
  [ -f "$RUN/best.pt" ] || { echo "!!! $tag 缺 best.pt，中止"; exit 2; }
  "$PY" -c "
import json, sys
d = json.load(open('$RUN/meta.json', encoding='utf-8'))
h = d.get('history', [])
print('history epochs =', len(h), 'best_auc =', d.get('best_auc'),
      'best_epoch =', d.get('best_epoch'), 'norm =', d['args'].get('norm'))
sys.exit(0 if len(h) >= 20 else 3)
" || { echo "!!! $tag 未满 20ep，中止（禁止用未完训结果判决）"; exit 3; }

  gate "eval-$tag"
  echo "=== EVAL $tag $(date '+%m-%d %H:%M:%S') ==="
  "$PY" -u tools/cache_valid_pred.py --ckpt "$RUN/best.pt" --tag "$tag" \
      >> runs/chain43_cache.log 2>&1
  [ -f "$CACHE/${tag}_valid_fp16.npz" ] || { echo "!!! 缺 valid 缓存，中止"; exit 4; }
  echo "--- kd_eval $tag" >> runs/chain43_eval.log
  "$PY" -u tools/kd_eval.py --student "${tag}_valid_fp16.npz" \
      >> runs/chain43_eval.log 2>&1
  echo "=== DONE $tag $(date '+%m-%d %H:%M:%S') ==="
}

echo "=== CHAIN43 START $(date '+%m-%d %H:%M:%S') ==="
gate start
run_one v104_clip_b16_laion_20ep_s33   vit_clip_b16 runs/v104_clip16.log
gate between
run_one v105_dinov2_b14_lvd_20ep_s33  dinov2_b14   runs/v105_dino14.log

echo ""
echo "=== 汇总 $(date '+%m-%d %H:%M:%S') ===" | tee -a runs/chain43_eval.log
grep -E "^--- kd_eval|KD学生|四成员等权|学生单模|=== 基线" runs/chain43_eval.log | tail -20
echo "=== CHAIN43 ALL_DONE $(date '+%m-%d %H:%M:%S') ==="
