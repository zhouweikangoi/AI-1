# 最终候选：两个 Tiny + EVA

排行榜预测文件为本目录的 `submission.csv`，14,140 行、1,414 个检查、10 类、Gate=0.50。该文件与 `test_predictions.npz` 逐位一致，最终文件哈希见 `artifact_manifest.json`。

本模型已使用官方 valid 参与训练：两个 Tiny 保留原骨干和主头，只在 train+valid 上重拟合 s2gap 读出；EVA 在 train+valid 上按已冻结的 LP-FT 配方重训。融合权重固定为 V72 0.60 / T0_late 0.20 / EVA 0.20。

所有推理及成本核验均调用 code/team_pipeline.py 的 TeamPipeline。只在本检查内聚合，不更新参数或拟合测试集统计量。在本目录运行：

```powershell
python code/predict.py --config pipeline.json --data-root <官方数据目录> --split test --out submission.csv --predictions test_predictions.npz
python cost.py --config pipeline.json --pictures_100 <100图目录> --pictures_5 <5图目录> --submission submission.csv --report cost_report.json
```

`validation_predictions.json` 中的 0.839786 是已参与训练样本上的拟合分数，不是独立验证成绩，也不是模型选择依据。最终训练记录在 `training_local/`，数据与模型声明见 `A1-A6_模型申报清单.md`。

`cost_report.json` 是本机 RTX 5060 Laptop 的三轮平均 34.2474 ms/图，55 个完整检查核验 0 处不一致。`official_T4_verified=false`；本机结果不等同于官方 T4 验收。
pretrain_model/ 是申报所需的上游自然图像权重，不在推理时加载。模型加载全部设置 pretrained=False，无需下载。

官方位置参数形式也支持：`python cost.py submission.csv <pictures_100> <pictures_5>`。


本目录是独立的最终候选，父目录未修改。保留的历史父候选记录仅用于追溯；最终声明以本目录的 `artifact_manifest.json` 和 `A1-A6_模型申报清单.md` 为准。
