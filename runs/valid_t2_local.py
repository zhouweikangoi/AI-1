#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T2（--aux-view）ckpt 的官方 valid 缓存生成器。

为什么需要：`87`/`88` 要把 T2 从"只有内部折一把尺子"补到"官方 valid + 融合实测"，
但 `cache_valid_pred.py` 直接加载 aux-view ckpt 会因多三层参数崩掉（`68a` §4 / `85` 记的同一个坑）。
队长补丁至今没进 `code/predict.py`（远端 47c66aa 仍是老版本）。

做法：**只 monkey-patch `predict.load_model`，不改 code/ 任何文件**，
复用 `runs/oof_t2_local.py` 里已验证过的那份补丁（它出过五折 OOF，与 `76` 号数字一致），
再把 `cache_valid_pred.load_models` 指到打过补丁的版本，其余流程逐行复用官方工具。

用法：
    python runs/valid_t2_local.py --ckpt runs/t2_auxview_fold0/best.pt --tag t2_auxview_fold0
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "runs"))

import predict as _pred                                  # noqa: E402
from oof_t2_local import _patched_load_model             # noqa: E402

_pred.load_model = _patched_load_model
import cache_valid_pred as cvp                           # noqa: E402

# load_models 内部按模块全局名调用 load_model，替换后自动生效；此处再绑一次更明确
cvp.load_models = _pred.load_models

if __name__ == "__main__":
    cvp.main()
