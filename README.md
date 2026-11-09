# 团队迁移候选：score

所有推理及成本核验均调用 code/team_pipeline.py 的 TeamPipeline。只在本检查内聚合，不更新参数或拟合测试集统计量。

```powershell
python code/predict.py --config pipeline.json --data-root <官方数据目录> --split test --out submission.csv --predictions test_predictions.npz
python cost.py --config pipeline.json --pictures_100 <100图目录> --pictures_5 <5图目录> --submission submission.csv --report cost_report.json
```

候选开发结果见 validation_predictions.json，完整训练/选择记录在 training_team/。cost_report.json 如为 RTX5060 本机测量，不代表 T4 验收。
pretrain_model/ 是申报所需的上游自然图像权重，不在推理时加载。模型加载全部设置 pretrained=False，无需下载。

官方位置参数形式也支持：`python cost.py submission.csv <pictures_100> <pictures_5>`。


本目录是独立的晚期专家候选，父目录未修改。原 README 中父候选结果不代表新增候选；以本目录新生成的 validation_predictions.json、submission.csv 与 cost_report.json 为准。跨患者留出筛选存在旧折类频统计复用及 12/10 epoch 不匹配的限制，见 training_local/。
