#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""submission.csv 列数兼容转换（应对两页提交格式不一致）

背景：官方两个页面对表头说法不同
    case1.html        Subject_id, Study_id, Predict_class, Probability, Gate   （5 列）
    Preliminary 页    示例只有 4 列，无 Gate；文字描述只提 Study_id/Predict_class/Probability

若平台是**按列位置**解析且要求 3 列，5 列的提交会直接格式错误。
本工具用来在几秒内切换，不必重跑推理。

用法：
    python tools/reshape_submission.py submission.csv -o sub_3col.csv --cols 3
    python tools/reshape_submission.py submission.csv -o sub_4col.csv --cols 4
    python tools/reshape_submission.py submission.csv -o sub_5col.csv --cols 5

    3 列：Study_id, Predict_class, Probability
    4 列：Subject_id, Study_id, Predict_class, Probability
    5 列：Subject_id, Study_id, Predict_class, Probability, Gate（Gate 留空）

⚠️ 只改列，不改概率、不改行数、不改 Study 覆盖——不得用来"造"分数。
"""
import argparse
import csv
from pathlib import Path

COLS = {
    3: ["Study_id", "Predict_class", "Probability"],
    4: ["Subject_id", "Study_id", "Predict_class", "Probability"],
    5: ["Subject_id", "Study_id", "Predict_class", "Probability", "Gate"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--cols", type=int, choices=[3, 4, 5], default=3)
    args = ap.parse_args()

    want = COLS[args.cols]
    with Path(args.src).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("源文件为空")
    miss = [c for c in ("Subject_id", "Study_id", "Predict_class", "Probability")
            if c not in rows[0]]
    need = [c for c in want if c != "Gate"]
    lack = [c for c in need if c not in rows[0]]
    if lack:
        raise SystemExit(f"源文件缺列 {lack}（现有 {list(rows[0])}）")

    with Path(args.out).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(want)
        for r in rows:
            w.writerow([r.get(c, "") if c != "Gate" else "" for c in want])

    n_study = len({r["Study_id"] for r in rows})
    print(f"[输出] {args.out}：{args.cols} 列 {want} ｜ {n_study} 个 Study / {len(rows)} 行")
    if args.cols == 3:
        print("[提醒] 3 列省掉了 Subject_id；若平台要 4/5 列，用 --cols 4/5 重生成")
    _ = miss


if __name__ == "__main__":
    main()
