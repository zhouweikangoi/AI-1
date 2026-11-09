#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试集推理 → submission.csv（旧入口，逻辑已迁至 predict.py）

官方提交材料包要求 predict.py 为推理唯一实现、cost.py 与其共用逻辑
（规则第7条/附录A）。为避免两份代码漂移，本文件只做转发。
新代码请直接用：

    python code/predict.py --ckpt runs/xxx/best.pt --data-root data/raw/test --out submission.csv
"""
from predict import main  # noqa: F401

if __name__ == "__main__":
    main()
