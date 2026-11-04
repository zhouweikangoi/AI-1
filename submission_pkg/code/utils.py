"""官方附录 A 约定的 utils.py。

本方案把工具函数拆成两个模块，此处按官方文件名统一转发：
    xray_io  —— 影像读取、尺寸调整、归一化（推理与训练共用）
    metrics  —— Macro-AUC 与 Study 级聚合

两者都只用官方数据与标准库，无外部依赖。
"""

from xray_io import *          # noqa: F401,F403
from metrics import *          # noqa: F401,F403
