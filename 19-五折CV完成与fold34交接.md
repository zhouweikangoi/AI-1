# 五折 CV 完成与 fold3/4 交接

2026-10-30：团队分配的 fold3、fold4 已各完成 10 轮训练，原图 OOF 和交接核验通过。与仓库中已有的 fold0/1/2 合并后，五折预测完整覆盖训练集。没有提交排行榜。

## 结果

指标均为按 Study 聚合后的宏平均 AUC。

| fold | pack 验证最优 AUC | 原图 OOF AUC | 原图减 pack | 最佳轮次 |
|---|---:|---:|---:|---:|
| 0 | — | 0.797667 | — | — |
| 1 | — | 0.805579 | — | — |
| 2 | — | 0.798382 | — | — |
| 3 | 0.809260 | 0.810453 | +0.001193 | 5 |
| 4 | 0.797536 | 0.797682 | +0.000145 | 6 |

fold3/4 的原图与 pack AUC 差值均小于 0.003。两折均按约定跑满 10 轮，使用最优 checkpoint 推理，没有根据分数筛除任何折。

- 逐折 AUC 算术平均：**0.801952506**。
- 五折 OOF 直接拼接 AUC：**0.796670271**。
- 覆盖：**30,344 张图 / 18,513 个 Study / 11,055 位患者**。

逐折平均和拼接 AUC 衡量的排序范围不同。拼接还涉及不同折模型之间的概率比较，可能受分数尺度差异影响；不应混用两个数字，也不应把它们当作线上分数预测。

## 可直接使用的文件

| 路径 | 内容 |
|---|---|
| [runs/cv_v7_fold3/meta.json](runs/cv_v7_fold3/meta.json) | fold3 参数、10 轮曲线与最佳轮次 |
| [runs/cv_v7_fold4/meta.json](runs/cv_v7_fold4/meta.json) | fold4 参数、10 轮曲线与最佳轮次 |
| [runs/cv/oof_fold3.npz](runs/cv/oof_fold3.npz) | fold3 图级 OOF，6,097 行 |
| [runs/cv/oof_fold4.npz](runs/cv/oof_fold4.npz) | fold4 图级 OOF，6,029 行 |
| [local_handoff/oof_all5.npz](local_handoff/oof_all5.npz) | 按原始训练索引顺序拼接的五折 OOF |
| [local_handoff/fivefold_summary.json](local_handoff/fivefold_summary.json) | 五折、逐类指标及覆盖核验 |
| [local_handoff/plan.json](local_handoff/plan.json) | 实际训练/推理命令、代码与数据来源 SHA |
| [local_handoff/preflight.json](local_handoff/preflight.json) | 环境、数据、患者划分与 GPU 试运行检查 |
| [local_handoff/receipt.json](local_handoff/receipt.json) | 原始交接产物 SHA256 与本机可选权重位置 |
| [local_handoff/requirements.lock.txt](local_handoff/requirements.lock.txt) | 实际环境依赖版本 |

单折 NPZ 的键为 `sid, y, p, rows`；`rows` 严格等于对应 `foldN.npz` 的 `valid_rows`。`p/y` 为图级十分类概率/标签，计算指标时需按仓库口径聚合 Study。

五折合并 NPZ 的键为 `rows, sid, subject, y, p, fold`。每个原始行恰好出现一次，同一患者只属于一个验证折。没有额外重排或校准概率。

原始自检及四份训练/推理日志保存在 `local_handoff/`。该目录是训练完成时的运行快照；其中“尚未 push”等表述记录当时状态，后续按用户要求将这些结果入库。快照中的绝对路径仅用于定位原执行环境，其他机器按仓库相对路径读取产物即可。

## 训练协议与环境

训练代码和折文件固定于提交 `55d70b347301a2c9b2d1e13ac7adb9001f28237a`，`code/` 和 `tools/` 的团队源码均未修改。辅助编排与核验脚本为 `local_handoff/preflight.py`、`local_handoff/run_team_folds.py`；它们绑定原始提交和原机器路径，用于保留执行过程，不应在已有结果上重复启动训练。

配方：ConvNeXt-Tiny / ImageNet 预训练 / 320px / batch16 / 10 epochs / warmup1 / lr2e-4 / weight_decay1e-3 / 自动正样本权重且上限5 / dropout0.15 / seed42 / BCE / 按 Study AUC 选优。未启用 EMA、Mixup、MIL、体位条件化或辅助任务。

环境：Python3.10.20、torch2.14.0+cu130、torchvision0.29.0+cu130、numpy1.26.4、pandas2.3.3、OpenCV4.10.0.84、Pillow12.3.0、scikit-learn1.7.2；GPU 为 RTX5060 Laptop 8GB。相对队友环境仅 Python 补丁版本和 CUDA 构建不同，CUDA13 用于适配本机 GPU；原有 PyCharm 环境未修改。

训练 pack 指纹为 `cb131e89088a231c`，匹配团队提供值。fold3/4 的 `valid_rows` SHA1 前8位分别为 `3386beb8`、`849c1e57`，患者训练/验证无交集。

原版 `tools/selfcheck.py` 唯一 FAIL 是缺少 `test.npy`，原始输出保存在 `local_handoff/selfcheck.log`。交接说明 §4 明确该缓存不需要，实际训练与 OOF 都只使用 train。没有生成虚假缓存来绕过检查；训练数据、索引、环境、折文件均已另行验证通过。

## 权重与下一步

Git 中上传 meta、OOF、汇总及核验材料；不上传原始数据、pack、环境、`best.pt`、`last.pt` 或交接 ZIP。两份 best.pt 已在原执行机器的 `runs/team_cv_handoff_55d70b3/models/fold3/` 和 `fold4/` 备份，SHA 见 receipt，需要权重时另行交接。

队友同步后可以直接读取五份 `runs/cv/oof_foldN.npz` 或 `local_handoff/oof_all5.npz`，开始在相同患者划分上比较候选配置。

本次沿用团队“在各折验证集选最佳轮次，再对该折生成 OOF”的协议，因此存在轮次选优偏差，是开发评估。后续比较应保持相同划分、选优规则和推理口径，同时报告逐折差值，并以患者为单位评估配对差值的不确定性。不能仅凭本次样本量宣称固定的35倍精度或0.001分辨率，也不要只选择分数最高的折作为比较依据。
