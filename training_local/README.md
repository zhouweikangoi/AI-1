# 最终训练记录（官方 train + valid）

本包三个分支都在并入官方 valid 的数据上更新过。**合并后的 valid 分数只反映拟合程度，
不能作为版本选择依据；版本在并入之前就已锁定。**

## 各分支处理

| 分支 | 处理 | 权重 |
|---|---|---:|
| V72 | 骨干与主头不变，s2gap 读出用 train+valid 重拟合 | 0.60 |
| T0_late | 晚期权重不变，s2gap 读出用 train+valid 重拟合 | 0.20 |
| EVA | LP-FT 在 train+valid 重训，8 轮 cosine 计划跑到第 6 轮 | 0.20 |

## 冻结的协议

- 读出：`C=0.01 / class_weight=balanced / share=0.1`，与原包一致
- EVA：`lr_backbone=1e-5 / lr_head=1e-4`，1 轮 warmup，cosine 总长 8 轮，
  固定在第 6 轮结束（对应未并入时全量实验的 e5 峰值），EMA 0.999，保存 EMA 权重
- 融合权重：0.60 / 0.20 / 0.20，与 0.814070 基线完全相同
- 预处理：320 分支 ImageNet 均值 + INTER_LINEAR；EVA 分支 CLIP 均值 + INTER_CUBIC

## 复现

```bash
python src/prepare_cache_concat.py --parts train valid --size 320 --out trainval
python src/prepare_cache_concat.py --parts train valid --size 336 --out trainval
python src/train_eva.py --fold -1 --cache-split trainval --epochs 6 --lr-epochs 8 \
    --no-eval --batch 16 --workers 3 --tag eva02s_336_trainval
python src/refit_peer_readout.py --checkpoint model/V72_fp16.pt \
    --data-root data/cxr_first --splits train valid --out v72_s2gap.npz
```
