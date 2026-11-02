#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""提交文件核验：结构体检 + 逐行概率比对（不依赖字节 hash）

为什么不能用 sha256
-------------------
本机 core.autocrlf=true：工作区是 CRLF，仓库里存 LF，同一个文件两边字节数
天然差"行数 × 1"（实测 submission_13：552,926 vs 538,785，差 +14,141 = 行数）。
所以**本地文件的 sha256 与 GitHub blob 的 sha256 必然不同，但内容完全一致**。
详见 64 号文档。本工具用解析后的数值比对，彻底绕开这件事。

判据（与 62b / 64 号一致）
--------------------------
结构：14,140 行 / 1,414 Study / 5 列固定顺序 / 概率 ∈ (0,1) / 无 NaN / 类别 = 1..10
  BIT_EXACT : max|Δp| == 0          ← 跨机应做到这个
  FLOAT_FMT : 0 < max|Δp| ≤ 1e-6    ← 仅小数位截断差异
  TOLERANT  : max|Δp| ≤ 1e-3        ← 官方 cost.py 容差；跨机不该停在这里
  DIFFERENT : > 1e-3

用法
----
    # 单文件：与参考文件逐行比
    python tools/verify_submission.py --new submission_D3.csv --ref runs/verify_B/D3.csv

    # 单文件：只做结构体检
    python tools/verify_submission.py --new submission_D3.csv

    # 批量：体检目录下所有 submission*.csv / D*.csv
    python tools/verify_submission.py --dir runs/verify_B

退出码：0 = 全部通过；1 = 有结构问题或 DIFFERENT；2 = 参数错误
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

COLS = ["Subject_id", "Study_id", "Predict_class", "Probability", "Gate"]
N_ROWS = 14140
N_STUDY = 1414
TOL_BIT = 0.0
TOL_FMT = 1e-6
TOL_OFFICIAL = 1e-3

CLASS_NAMES = [
    "EnlargedCM", "Pneumothorax", "Consolidation", "Pneumonia", "Edema",
    "Cardiomegaly", "Atelectasis", "LungOpacity", "PleuralEff", "NoFinding",
]


def load(path):
    """读 csv 并返回 (DataFrame, 结构问题列表)"""
    problems = []
    try:
        # dtype 显式指定，避免 Study_id 被推断成别的类型
        df = pd.read_csv(path, dtype={"Subject_id": str, "Study_id": str})
    except Exception as e:
        return None, ["读取失败: %s" % str(e)[:120]]

    if list(df.columns) != COLS:
        problems.append("列序不符: %s" % list(df.columns))
        return df, problems

    n, ns = len(df), df["Study_id"].nunique()
    if n != N_ROWS:
        problems.append("行数 %d ≠ %d" % (n, N_ROWS))
    if ns != N_STUDY:
        problems.append("Study 数 %d ≠ %d" % (ns, N_STUDY))

    cls = sorted(df["Predict_class"].unique().tolist())
    if cls != list(range(1, 11)):
        problems.append("类别集合不是 1..10: %s" % cls)

    p = df["Probability"]
    if p.isna().any():
        problems.append("含 NaN: %d 行" % int(p.isna().sum()))
    else:
        if (p <= 0).any() or (p >= 1).any():
            problems.append("概率越界: min=%.6g max=%.6g" % (p.min(), p.max()))

    # 每个 Study 必须恰好 10 个类别
    cnt = df.groupby("Study_id")["Predict_class"].count()
    if not (cnt == 10).all():
        bad = int((cnt != 10).sum())
        problems.append("有 %d 个 Study 的类别数不是 10" % bad)

    return df, problems


def to_matrix(df):
    """转成 (Studies × 10) 矩阵 + Study 顺序 + 类别顺序校验"""
    wide = df.pivot_table(index="Study_id", columns="Predict_class",
                          values="Probability").sort_index()
    if wide.shape[1] != 10:
        raise ValueError("转矩阵后类别数 = %d，不是 10" % wide.shape[1])
    return wide.values.astype(np.float64), wide.index.to_numpy()


def _spearman(a, b):
    """Spearman 秩相关（并列取平均秩），避免额外依赖"""
    def rank(x):
        order = np.argsort(x, kind="mergesort")
        r = np.empty(len(x), dtype=np.float64)
        r[order] = np.arange(1, len(x) + 1, dtype=np.float64)
        # 处理并列：同值取平均秩
        xs = x[order]
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and xs[j + 1] == xs[i]:
                j += 1
            if j > i:
                avg = (i + j) / 2.0 + 1.0
                for k in range(i, j + 1):
                    r[order[k]] = avg
            i = j + 1
        return r

    ra, rb = rank(a) - rank(a).mean(), rank(b) - rank(b).mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def compare(df_a, df_b, name_a, name_b):
    """逐行比两个提交文件，返回 (判定, 明细行列表)"""
    A, ia = to_matrix(df_a)
    B, ib = to_matrix(df_b)

    if len(ia) != len(ib):
        return "STRUCT_MISMATCH", ["Study 数不同：%s=%d, %s=%d" % (name_a, len(ia), name_b, len(ib))]
    if not np.array_equal(ia, ib):
        only_a = set(ia.tolist()) - set(ib.tolist())
        only_b = set(ib.tolist()) - set(ia.tolist())
        return "STRUCT_MISMATCH", [
            "Study 集合不同：仅 %s 有 %d 个，仅 %s 有 %d 个"
            % (name_a, len(only_a), name_b, len(only_b))]

    d = np.abs(A - B)
    lines = []
    maxd = float(d.max())
    lines.append("max|Δp| = %.3e" % maxd)
    lines.append("平均|Δp| = %.3e" % float(d.mean()))
    lines.append("|Δp| > 1e-3 : %d / %d 行" % (int((d > TOL_OFFICIAL).sum()), d.size))
    lines.append("|Δp| > 1e-4 : %d 行" % int((d > 1e-4).sum()))
    lines.append("|Δp| > 0    : %d / %d 行" % (int((d > 0).sum()), d.size))

    gate_a, gate_b = A >= 0.5, B >= 0.5
    ngate = int((gate_a != gate_b).sum())
    lines.append("二值判定(≥0.5) 不一致: %d / %d" % (ngate, A.size))

    if maxd == 0:
        verdict = "BIT_EXACT"
    elif maxd <= TOL_FMT:
        verdict = "FLOAT_FMT"
    elif maxd <= TOL_OFFICIAL:
        verdict = "TOLERANT"
    else:
        verdict = "DIFFERENT"

    # 逐类明细
    lines.append("")
    lines.append("  %-4s %-14s %10s %10s %6s" % ("idx", "类", "max|Δp|", "最大值出现在", "Spearman"))
    for k in range(10):
        col = d[:, k]
        mi = int(col.argmax())
        sp = _spearman(A[:, k], B[:, k])
        lines.append("  %-4d %-14s %10.3e %10s %6.3f"
                     % (k + 1, CLASS_NAMES[k], col.max(), ia[mi][:10], sp))

    # 最大差异定位
    if maxd > 0:
        pos = np.unravel_index(int(d.argmax()), d.shape)
        lines.append("")
        lines.append("最大差异位置：Study %s / 类 %d(%s)   %s=%.6f  %s=%.6f"
                     % (ia[pos[0]], pos[1] + 1, CLASS_NAMES[pos[1]],
                        name_a, A[pos], name_b, B[pos]))
    return verdict, lines


def audit_one(path):
    """只做结构体检，返回 (ok, 摘要行列表)"""
    df, problems = load(path)
    if df is None:
        return False, ["  ✗ %s  %s" % (os.path.basename(path), problems[0])]
    if problems:
        return False, ["  ✗ %-42s %s" % (os.path.basename(path), "; ".join(problems))]
    p = df["Probability"]
    return True, ["  ✅ %-42s %6d 行 %4d Study  概率 %.4f~%.4f"
                  % (os.path.basename(path), len(df), df["Study_id"].nunique(),
                     p.min(), p.max())]


def main():
    ap = argparse.ArgumentParser(
        description="提交文件核验：结构体检 + 逐行概率比对（不吃字节 hash）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--new", help="待核验的提交文件")
    ap.add_argument("--ref", help="参考文件（可选；不给则只做结构体检）")
    ap.add_argument("--dir", help="批量体检目录下所有 submission*.csv / D*.csv")
    args = ap.parse_args()

    if not (args.new or args.dir):
        ap.print_help()
        return 2

    bad = 0

    if args.dir:
        pats = ["submission*.csv", "[Dd]*.csv"]
        files = []
        for pat in pats:
            files += glob.glob(os.path.join(args.dir, pat))
        files = sorted(set(files))
        if not files:
            print("目录下没有匹配的 csv：%s" % args.dir)
            return 2
        print("=== 批量结构体检：%s（%d 个文件）===" % (args.dir, len(files)))
        for f in files:
            ok, lines = audit_one(f)
            print("\n".join(lines))
            if not ok:
                bad += 1
        print("\n通过 %d / %d" % (len(files) - bad, len(files)))
        return 0 if bad == 0 else 1

    # 单文件
    print("=== 结构体检：%s ===" % args.new)
    ok, lines = audit_one(args.new)
    print("\n".join(lines))
    if not ok:
        return 1

    if not args.ref:
        print("\n（未给 --ref，只做了结构体检）")
        return 0

    print("\n=== 结构体检：%s ===" % args.ref)
    ok_r, lines_r = audit_one(args.ref)
    print("\n".join(lines_r))
    if not ok_r:
        return 1

    df_a, _ = load(args.new)
    df_b, _ = load(args.ref)
    print("\n=== 逐行比对：%s  vs  %s ===" % (args.new, args.ref))
    verdict, detail = compare(df_a, df_b, os.path.basename(args.new), os.path.basename(args.ref))
    print("\n".join(detail))
    print("\n【判定】%s" % verdict)

    if verdict == "BIT_EXACT":
        print("  说明：数值完全一致。跨机同通路应当做到这个（62b/63 已两次达成）。")
        print("  注意：这不等于两个文件的 sha256 相同——换行不同会导致字节不同（见 64 号）。")
    elif verdict == "FLOAT_FMT":
        print("  说明：只差小数位截断，等价于一致。")
    elif verdict == "TOLERANT":
        print("  ⚠️ 在官方 cost.py 容差内，但跨机不该停在这里。建议查权重 sha / 推理尺寸序列 / torch 版本。")
    elif verdict == "DIFFERENT":
        print("  ❌ 超出容差，是真实差异。按上面的\"最大差异位置\"定位。")

    return 0 if verdict in ("BIT_EXACT", "FLOAT_FMT") else 1


if __name__ == "__main__":
    sys.exit(main())
