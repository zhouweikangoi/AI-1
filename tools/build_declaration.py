# -*- coding: utf-8 -*-
"""按官方模板重建《模型核验材料与数据申明清单》

背景：官方模板（2026-11 版）共 22 个申报项 A1-A6 / B1-B3 / C1-C2 / D1-D5 / E1-E3 / F1-F3。
我方旧表只有 11 项，缺 B1、C1-C2、D1-D5、E1-E2、F1-F3 共 12 项，属《规则》第 11 条
"申报遗漏：限期补正；逾期未补正的，相关成绩不予认定"。

本脚本以官方模板为骨架，逐项填写"材料"列（E 列），并追加三行非模板项（G1-G3）：
G1 说明平台最终保留记录 0.7773 与本包 submission.csv 的对应关系，G2/G3 为服务器环境兼容性核查。
"""
import math
from copy import copy

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font

SRC = r"E:/迅雷下载/模型核验材料与数据申明清单模板.xlsx"
DST = r"E:/python/project/人工智能挑战赛/打包/周伟康_最终提交材料/模型核验材料与数据申明清单.xlsx"

# 行号（1-based，模板 A1 在第 2 行）
TEXT = {
    2: 'ConvNeXt-Tiny（torchvision IMAGENET1K_V1）× 2 份独立训练权重：同一骨干，差异仅在于随机种子、选点策略与是否使用 EMA 权重。两者均为 320 训练 / 320 推理。\n① v72_cnxT_320_ema_auc_s33：seed 33，EMA，select_by=auc\n② v7_320：select_by=view（已在 B2/E1 与 README §7 主动申报），无 EMA\n推理时两模型 sigmoid 概率等权平均，单尺度 320。无其他架构，无外部或医学预训练权重。',
    3: 'https://download.pytorch.org/models/convnext_tiny-983f1562.pth\n公网可直接下载，无需登录、无需单独授权，非 gated 模型。',
    4: '见 licenses/torchvision-BSD-3-Clause.txt（torchvision 官方发布，BSD-3-Clause 许可证全文，英文原文）。\n非 NC（非商业限制）类许可证，非 gated 模型。本包两份训练权重均由该预训练权重有监督微调得到，不含其他来源。',
    5: 'ImageNet-1K（通用自然图像，1,000 类，非医学数据）。依据 torchvision 官方 model card 与 ConvNeXt 官方论文（NeurIPS 2022）。\n医学影像（含 CheXpert / MIMIC 等）预训练权重一律未使用；未使用任何外部医学数据做预训练、续训、自监督或伪标签。',
    6: 'convnext_tiny-983f1562.pth（预训练权重）\n    = 983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d\n以下为两份微调后权重，供核验与 submission.csv 的对应关系（非预训练权重）：\nmodel/v72_cnxT_320_ema_auc_s33/best.pt = a283652bd9026ea19db46dc30cc605b453ab53fd7b162bed4fae67ad930d7f5c\nmodel/v7_320/best.pt = aa8d29dcb29df91ae6a35b71cf77791c0e61e2b4eb0084f53acf05edd3984aae\n（以上三个哈希均于 2026-11-16 用 sha256sum 对包内文件复算确认一致）',
    7: 'FP32（predict.py --no-amp 生成 submission.csv，cost.py 默认 precision=fp32 复测，二者精度一致）',
    8: '训练仅使用赛方提供的官方训练集：train.csv 全量 18,513 个 Study / 30,344 张图。\n未使用任何非赛方提供的医学数据（含外部医学数据集、医学文献衍生数据、医院私有数据）进行预训练、续训、自监督、伪标签或微调。\n测试集图像（无论是否带标签）未以任何形式进入预训练、微调、自监督或伪标签生成。\n本包两份成员权重均为 torchvision ImageNet-1K 预训练权重经上述官方训练集有监督微调得到。',
    9: '否（第 3 条方案 A）。859 个 Study / 1,422 张验证集图像不并入训练，梯度更新只来自 train.csv，验证集仅用于 checkpoint 选择与本地评估。\n选点方式：v7_320 为 select_by=view —— 按 test.csv 的体位字段（AP/PA）构成对验证集 AUC 加权后选点，未使用任何测试图像或其标签，该做法已在 README §5 主动申报；另一份成员为 select_by=auc（只读验证集）。\n历史提交中曾评估过合并验证集的候选，本次最终提交的 2 个成员均未合并。',
    10: '训练期仅使用：RandomResizedCrop(scale 0.85~1.0) + RandomHorizontalFlip(p=0.5) + ColorJitter(brightness=0.1, contrast=0.1)。\n未使用旋转、RandomErasing、Mixup/CutMix、GaussianBlur、过采样/欠采样或类别加权损失。\n增强仅在训练中使用；推理时关闭全部随机增强算子，随机参数不进入推理（见 E2）。',
    11: '未进行自监督预训练/续训。\n两份成员均为 ImageNet-1K 预训练权重在官方训练集上的有监督微调，不含任何自监督阶段；未在官方训练集上做 MIM、对比学习等自监督预训练。',
    12: '未使用外部无标签数据。\n除 torchvision ImageNet-1K 预训练权重外，未引入任何外部数据（含无标签数据）；因此不存在外部数据用于模型选择、超参数调整、早停或 checkpoint 选择的情形。',
    13: '未使用知识蒸馏。两份成员均为 ImageNet-1K 预训练权重的直接有监督微调。',
    14: '—（未使用知识蒸馏，无教师模型）',
    15: '—（未使用知识蒸馏，无教师模型权重文件）',
    16: '不适用。无教师模型，无教师权重参与最终推理；500MB 限制内只有本包 model/ 的两份学生权重。',
    17: '—（未使用知识蒸馏，code/ 目录下无蒸馏脚本，无软标签生成流程）',
    18: '测试集图像（1,414 个 Study / 2,218 张，无论是否带标签）未进入预训练、微调、自监督或伪标签生成。\n未使用测试集估计归一化统计量（归一化采用 ImageNet 固定均值方差常量）、类别先验、分割阈值、置信度阈值或 NMS 参数；输出为 sigmoid 概率直接写 CSV，无阈值后处理。\n测试集未用于 checkpoint 选择或任何参数拟合。\n唯一边界情形已如实申报：v7_320 成员的选点使用 test.csv 的体位字段计数为验证集加权，未使用任何测试图像或其标签（见 B2、README §5）。\n测试集仅在本地用于验证提交脚本可运行（predict.py 全量跑通 2,218 张），未据此修改模型或后处理；submission.csv 即该次前向输出。',
    19: '测试阶段仅使用固定参数前向推理：无梯度更新、无测试时训练（TTT）、无跨样本自适应。\n两个模型均以 eval() 模式运行，BN/LN 统计量与仿射参数取训练阶段最终值并在推理时冻结；未使用测试集或验证集重新估计（补充说明第八条）。\n无 dropout 生效，无可学习后处理参数；无分割阈值 / NMS / 置信度阈值需调整。\n预处理逐图独立：单图 resize（固定 320）+ ToTensor + ImageNet 均值方差归一化，均为固定常量，不跨多张测试图汇总任何统计量。\n同 Study 多图聚合为确定性算术平均（见 E3）。',
    20: '无 TTA：predict.py 不含翻转或多裁剪的多次前向。\n多模型集成：两模型各前向一次，sigmoid 概率等权平均（第 6 条允许）。\n患者平滑：同一 Study 的多张图像概率取算术平均，属确定性聚合，不拟合参数、不使用标签、不汇总测试集统计量；Study 分组来自官方 test.csv 的 Study_id 字段。全部 1,414 个 Study 统一同一规则。\n输入尺寸：两模型均为 320 训练 / 320 推理，单尺度，无非等比外推、无 FixRes 类放大；解码按 DCT 1/8 档取图（原图短边 2544~3056 → 318~382 px），再双线性缩放到 320 输入。',
    21: '自测硬件：本机 RTX 4060 Laptop 8GB（本队无 T4，非主办方机型，故非 T4 实测值）。\n口径：100 张样本、batch=1 串行、5 张预热图预热（不计入）、连续 3 轮；每个样本先取 3 轮均值，再对 100 张取平均；端到端含解码、预处理、两模型前向、后处理，不含模型加载。\n实测（2026-11-16 同机连续 3 次独立运行，均按官方命令）：平均 33.0 / 31.5 / 30.5 ms，中位 31.5~32.7 ms，P95 35.8~39.8 ms，最慢 41.6~45.4 ms；精度 FP32（与 A6 一致）。三次均判定「正常：未超过上限，成绩正常认定」。\n官方命令：python cost.py submission.csv pictures_100 pictures_5，无附加开关；cost.py 以 Path(__file__).resolve().parent 定位包内 model/（2 个成员），不依赖当前工作目录，输入尺寸取自各 meta.json（均 320）。\n纯净解压复跑（把本次提交的 zip 解到空目录、只用包内文件，2026-11-16）：平均 32.6 ms，P95 38.9 ms，最慢 43.6 ms，不一致 0，最大 |Δp| = 5.066e-07。\n合计 4 次运行（3 次包目录 + 1 次纯净解压），均值区间 30.5~33.0 ms，4 次均判定「成绩正常认定」。\n对主办方 T4 16GB 的折算（如实申报，未在 T4 实测）：上一版包（3 成员 / 320·320·512 / FP16）在主办方环境实测 154 ms，同口径本机为 65.0~68.9 ms，环境倍率 2.24~2.37×；按此折算本版约 68~78 ms。即使按 3× 极端保守折算（取本机最慢一次 33.0 ms）约 99 ms，仍 < 100 ms。\n结论：本版 < 100 ms，不进入 100–150 ms 的复测档，更不触 150 ms 的不予认定档。',
    22: 'cost.py 导入并调用与 predict.py 相同的推理函数与模型加载逻辑（同一 model.py、同一 xray_io.py 解码、同一输入尺寸与两模型融合方式），在 eval 模式、关闭随机增强条件下运行。\n比对 88 个 Study（覆盖 100 张）：二值判定（阈值 0.5）不一致 0 个样本、概率排序不一致 0 处；单张概率最大绝对误差 |Δp| = 5.350e-06（远小于 1e-3），仅来自 submission.csv 保留 6 位小数的舍入；另一次纯净解压复跑 max|Δp| = 5.066e-07，同一量级。\n另做过一次全量复算（非抽样）：用包内 code/predict.py 对官方 test 全部 2,218 张图重新生成 14,140 行，与包内 submission.csv 逐行比对 —— 二值判定不一致 0 行、每个 Study 内 10 类排序不一致 0 处，max|Δp| = 2.0e-06。\n注：submission.csv 的 Gate 列留空，核验时按默认阈值 0.5 解释二值判定。',
    23: '计入部分：model/ 目录合计 212.4 MiB（222,732,755 B，10 进制约 213 MB）——两份 best.pt 共 222,722,878 B，2 份 meta.json 共 9,877 B（推理用 config、类别表、归一化说明）；归一化统计量为 ImageNet 固定常量，硬编码于代码，无独立文件。\n不计入部分：pretrain_model/convnext_tiny-983f1562.pth（114,419,221 B ≈ 109.1 MiB）为上游预训练骨干副本，推理路径不读取（predict.py 以 build_model(name, False) 构建、再整份 load_state_dict 覆盖），按第 8 条「未被推理调用的其他格式权重」不计入；code/、依赖环境、训练产物亦不计入。\n计入部分 212.4 MiB ≈ 213 MB ≤ 500 MB（余量 287 MB）。\n全包解压约 322 MB（含上述不计入项，仅供参考）。',
    24: '【本行为非模板项，主动补充】平台侧最终保留的提交记录为 0.7773，系我方 12 次评分中的最高分，对应文件 submission_27_cross_blend.csv（2026-11-12 提交）。该记录是两支独立管线 CSV 级 0.5/0.5 融合，共 7 个模型串行，本机实测 148.8 ms，7 份权重合计 591.6 MB，同时越过第 7 条与第 8 条，从未作为提交材料的主推理通路。\n本包 submission.csv 与之不同，是 2026-11-16 按规则允许的「可更换模型」重新生成的：成员由 3 个减为 2 个（移出依赖 512 外推的 v31_auc_512）、推理尺度统一 320、精度改 FP32，目的是把评测环境实测的 154 ms 压到 100 ms 以内。\n如实说明：按反馈第 1 条「最终结果以材料包提交的 submission.csv 为准（可以更换模型）」，本包 submission.csv 即最终评分依据，其对应分数由包内两模型重新计算，不沿用平台记录的 0.7773。\n代价如实申报：本地 859 Study 上三成员 0.813429 → 两成员 0.811476（-0.001953）。\n本包 submission.csv 由本包代码 + 本包权重全量重跑 2,218 张 test 生成（SHA-256 2d9e07a8…，552,926 B），未与任何外部文件融合、未做后处理，与包内模型严格一致。',
    25: '目标环境（公告·服务器参数）：NVIDIA T4 16GB×1、8 核 CPU、32 GB 内存、≥100 GB SSD；驱动 ≥570.117；容器 CUDA 12.8 + cuDNN 9；Python 3.12；PyTorch 2.10.0、TensorRT 10.9.0.34、ONNX Runtime GPU 1.26.0。\n① 权重加载：torch.load(..., weights_only=True) 为显式参数（PyTorch 2.6 起该参数默认值改为 True，本包显式写出，在 2.10 下行为一致，不会因默认值变更报错）；ckpt 内为纯张量 state_dict，不需 pickle 任意对象。\n② AMP：使用 torch.amp.autocast("cuda", ...)（2.x 现行 API），未使用已废弃的 torch.cuda.amp.autocast；且本包默认 FP32 推理（关闭 autocast），不存在半精度分支。\n③ 无编译/推理引擎依赖：不使用 TensorRT、ONNX Runtime、torch.compile、自定义 CUDA 算子或 C++ 扩展，全部为纯 PyTorch 前向 + torchvision 模型定义，故不涉及 TensorRT 10.9.0.34 / ORT 1.26.0 的版本对齐问题。\n④ 无联网依赖：推理以 build_model(name, pretrained=False) 构建骨干（weights=None，不下载 ImageNet 权重），随后整份 load_state_dict 覆盖；包内 pretrain_model/ 仅作上游留档，推理不读取。容器无外网亦可运行。',
    26: '⑤ Python 3.12：全仓不使用 distutils / imp / pkg_resources / np.float / np.int 等已移除 API（grep 为空）。代码为 Python 3.10 写成，向后兼容 3.12 语法。\n⑥ 依赖：code/requirements.txt 已列全 —— torch==2.10.0、torchvision==0.25.0、numpy、pandas、scikit-learn、Pillow、opencv-python-headless（headless 版避免容器缺 libGL）；不依赖 timm / gradio 等非必需包（model.py 中 timm 为延迟 import，仅在选用 timm 骨干时触发，本包两个成员均为 torchvision ConvNeXt-Tiny，不走该分支）。\n⑦ 显存：两模型 FP32 权重合计 222.7 MB，batch=1、320 单尺度下激活量级远小于 1 GB，T4 16GB 无 OOM 风险；单流串行。\n⑧ 未在 T4 上实测（本队无该机型），故 F1 的 68~78 ms 为折算值而非实测值，此处不作「已在主办方硬件验证」的表述。\n⑨ 【2026-11-16 实跑验证，不只是 API 核对】新建独立环境（torch 2.10.0 + torchvision 0.25.0 + numpy 2.2.6），用包内 code/ 与包内两份 best.pt 加载并推理 8 个 Study：strict 加载全键匹配、无 missing / unexpected key；与 torch 2.14 + torchvision 0.29 在同一 CPU 后端下相比 max|Δp| = 1.19e-07（CPU 与 GPU 之间为 1.69e-04，属后端差异）。⇒ torch 2.10 与 2.14 在本包上数值等价，numpy 2.x 亦可正常运行。\n⑩ 如实说明边界：Python 3.12 未实跑（本机无 3.12 解释器），该结论来自 ⑤ 的静态核对；T4 未实跑，见 ⑧。除此之外，环境兼容项均已由实跑覆盖。',
}

EXTRA_NAME = "补充：本包 submission.csv 与平台最终保留记录（0.7773）的关系、更换模型说明"
EXTRA_RULE = "第7条、第8条、补充说明第九条（二）"
EXTRA_DEMO = "（非官方模板项，我方主动补充说明）"
EXTRA2_NAME = '补充：服务器环境兼容性核查（一）运行前提：权重加载 / AMP / 引擎依赖 / 联网'
EXTRA2_RULE = '反馈第 2 条（环境兼容：cuda / pytorch / tensorrt 及公告服务器参数）'
EXTRA2_DEMO = '（非官方模板项，我方主动补充说明）'
EXTRA3_NAME = '补充：服务器环境兼容性核查（二）Python 3.12 / 依赖清单 / 显存 / 实测边界'
EXTRA3_RULE = '反馈第 2 条（环境兼容：cuda / pytorch / tensorrt 及公告服务器参数）'
EXTRA3_DEMO = '（非官方模板项，我方主动补充说明）'


def est_lines(text: str, col_width: float) -> int:
    """按列宽估算行数：中文按 2 个字符宽度算。"""
    per_line = max(8, int(col_width / 2))
    n = 0
    for seg in str(text).split("\n"):
        n += max(1, math.ceil(len(seg) / per_line))
    return n


def main() -> None:
    wb = load_workbook(SRC)
    ws = wb.active

    # 列宽：材料列加宽，示例说明略收
    ws.column_dimensions["A"].width = 7
    ws.column_dimensions["B"].width = 24
    ws.column_dimensions["C"].width = 17
    ws.column_dimensions["D"].width = 52
    ws.column_dimensions["E"].width = 96

    # 追加第 24、25 行（非模板项，主动补充）
    EXTRAS = [
        (24, "G1", EXTRA_NAME, EXTRA_RULE, EXTRA_DEMO),
        (25, "G2", EXTRA2_NAME, EXTRA2_RULE, EXTRA2_DEMO),
        (26, "G3", EXTRA3_NAME, EXTRA3_RULE, EXTRA3_DEMO),
    ]
    last = 26
    for rr, gid, gname, grule, gdemo in EXTRAS:
        ws.cell(rr, 1).value = gid
        ws.cell(rr, 2).value = gname
        ws.cell(rr, 3).value = grule
        ws.cell(rr, 4).value = gdemo

    for r in range(1, last + 1):
        # 补齐 A-D 列样式（第 24 行沿用第 23 行样式）
        if r >= 24:
            for c in range(1, 5):
                src = ws.cell(23, c)
                dst = ws.cell(r, c)
                dst.font = copy(src.font)
                dst.border = copy(src.border)
                dst.fill = copy(src.fill)
                dst.alignment = copy(src.alignment)

        if r == 1:
            continue  # 表头保留模板原样式
        cell = ws.cell(r, 5)
        ref = ws.cell(r, 4)
        cell.font = Font(name=ref.font.name, size=10)
        cell.border = copy(ref.border)
        cell.fill = copy(ref.fill)
        cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="left")

    # 写材料列
    for r, text in TEXT.items():
        ws.cell(r, 5).value = text

    # 行高：取 D、E 两列较大者
    for r in range(2, last + 1):
        d, e = ws.cell(r, 4).value, ws.cell(r, 5).value
        lines = max(est_lines(d or "", 52), est_lines(e or "", 96))
        ws.row_dimensions[r].height = max(15.0, lines * 14.5 + 6)

    ws.row_dimensions[1].height = 20.0
    ws.freeze_panes = "A2"

    wb.save(DST)
    print("已写入", DST)

    # 回读校验
    wb2 = load_workbook(DST)
    w = wb2.active
    print("行数", w.max_row, "列数", w.max_column)
    ids = [w.cell(r, 1).value for r in range(2, w.max_row + 1)]
    names = [w.cell(r, 2).value for r in range(2, w.max_row + 1)]
    filled = [(w.cell(r, 5).value or "").strip() for r in range(2, w.max_row + 1)]
    print("项数", len(ids), "| 空白材料行:", [ids[i] for i, v in enumerate(filled) if not v])
    for i, (a, b) in enumerate(zip(ids, names)):
        print(f"  {a:3s} {b[:34]:36s} {len(filled[i]):4d} 字")


if __name__ == "__main__":
    main()
