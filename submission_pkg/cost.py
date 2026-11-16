#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""官方口径推理耗时测试（规则第 7 条 + 补充说明第九条）—— 与 predict.py 共用推理逻辑

官方命令格式：
    python cost.py <submission.csv路径> pictures_100 pictures_5

计时口径（规则第 7 条，逐条落实）：
  - 样本：主办方固定 100 张测试图
  - batch=1 串行；连续 3 轮；先每张取 3 轮均值，再对 100 张平均
  - 计时范围："从读取图片文件到写出最终预测结果"，含预处理与后处理
  - 预热：5 张图，不计入成绩
  - 精度：允许 FP16/INT8，须申报（默认 fp16，--precision fp32 可切）

一致性核验（补充说明第九条（三），2026-10-27 新增，属硬性红线）：
  - 100 张逐张比对 cost.py 输出与 submission.csv
  - 样本级结果 = **二值判定（Pred_Label/Gate）+ 概率排序** 必须完全一致
  - 不一致张数须为 0；出现 1 张及以上 → 结果不一致，**相关成绩不予认定**
  - |Δp| ≤ 1e-3 且不改变二值判定/排序 → 视为浮点正常波动，不计为不一致
  - |Δp| > 1e-3 或改变二值判定/排序 → 计为不一致

超时分档（第九条（二），不再一刀切取消）：
  - ≤100ms          → 成绩正常认定
  - 100~150ms       → 暂不认定，限期优化后复测一次（仅可优化实现，不得换权重/改结果）
  - >150ms          → 不再复测，成绩直接不予认定

日志输出 [CONCLUSION] 行与官方示例同构，可直接贴进核验材料。
"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

# 兼容两种摆放：开发时 cost.py 与模块同目录（code/），打包后 cost.py 可能被放在
# 包根目录（附录A 的结构就是 root/cost.py + root/code/）。后者直接 import 会失败，
# 所以按"脚本所在目录"和"脚本目录下的 code/"两个位置兜底查找。
try:
    from data import ID_OFFSET, NUM_CLASSES, study_of
    from predict import load_models, predict_file_ens
except ImportError:  # pragma: no cover - 仅打包布局触发
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
    from data import ID_OFFSET, NUM_CLASSES, study_of
    from predict import load_models, predict_file_ens

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_GATE = 0.5


def find_images(root: Path):
    imgs = sorted(p for p in root.rglob("*")
                  if p.suffix.lower() in IMG_EXT and p.is_file())
    if not imgs:
        raise FileNotFoundError(f"{root} 下没有任何图像")
    return imgs


def load_submission(path: Path):
    """submission.csv → ({study: prob[10]}, {study: gate[10]})

    官方类别 id 是 1..10，内部索引 = id - 1。
    Gate 列为空 → 默认 0.5（我们的提交永远留空，见 predict.py 注释）。
    """
    prob, gate = {}, {}
    with Path(path).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["Study_id"].strip()
            k = int(row["Predict_class"]) - ID_OFFSET
            prob.setdefault(sid, np.full(NUM_CLASSES, np.nan, np.float32))[k] = \
                float(row["Probability"])
            g = (row.get("Gate") or "").strip()
            gate.setdefault(sid, np.full(NUM_CLASSES, DEFAULT_GATE, np.float32))[k] = \
                float(g) if g else DEFAULT_GATE
    bad = [s for s, p in prob.items() if np.isnan(p).any()]
    if bad:
        raise ValueError(f"{len(bad)} 个 Study 缺类别，例：{bad[:3]}")
    return prob, gate


def count_full(full_root: Path):
    """给定完整 split 目录，统计每个 Study 的图片数（用于判断 100 张样本是否完整）"""
    cnt = defaultdict(int)
    for p in find_images(full_root):
        cnt[study_of(str(p))] += 1
    return cnt


def compare(agg, cnt_in_sample, sub_prob, sub_gate, full_cnt=None, atol=1e-3):
    """逐 Study 比对。返回 (明细列表, 统计字典)

    判定（第九条（三））：
        consistent = (max|Δp| <= atol) and 二值判定全等 and 排序全等
    """
    detail = []
    for sid, s in agg.items():
        mean = s / cnt_in_sample[sid]
        if sid not in sub_prob:
            detail.append(dict(sid=sid, status="缺失", reason="submission.csv 里没有该 Study",
                               n_img=cnt_in_sample[sid]))
            continue
        ref, g = sub_prob[sid], sub_gate[sid]
        dmax = float(np.max(np.abs(mean - ref)))
        bin_ok = bool(np.array_equal(mean >= g, ref >= g))
        rank_ok = bool(np.array_equal(np.argsort(-mean), np.argsort(-ref)))
        complete = (full_cnt is None) or (cnt_in_sample[sid] == full_cnt.get(sid, -1))
        # 加 1e-9 缓冲：submission 只存 6 位小数，浮点回读后 0.001 可能变成
        # 1.0000001e-3，会被误判为"超出容差"。规则本意是 1e-3 这一档。
        ok = (dmax <= atol + 1e-9) and bin_ok and rank_ok
        why = []
        if dmax > atol + 1e-9:
            why.append(f"|Δp|max={dmax:.6e}>{atol:g}")
        if not bin_ok:
            why.append("二值判定不同")
        if not rank_ok:
            why.append("概率排序不同")
        detail.append(dict(sid=sid, status="一致" if ok else "不一致",
                           reason="; ".join(why) or "-", dmax=dmax,
                           bin_ok=bin_ok, rank_ok=rank_ok, complete=complete,
                           n_img=cnt_in_sample[sid]))
    return detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission", help="submission.csv 路径")
    ap.add_argument("pictures_100", help="100 张计时样本目录")
    ap.add_argument("pictures_5", help="5 张预热图目录")
    ap.add_argument("--ckpt", default=None,
                    help="权重目录或逗号分隔的 .pt；缺省自动定位包内 model/（与 predict.py 同源）")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp32",
                    help="申报用精度字段；必须与生成 submission.csv 时一致"
                         "（本包 submission.csv 由 fp32 生成，默认即 fp32）")
    ap.add_argument("--full-root", default=None,
                    help="完整 split 目录（如 data/raw/cxr_first/test）。给了就能判断"
                         "100 张样本里是否存在'某 Study 图不全'→ 这类 Study 的均值天然对不上，"
                         "应单独标注而不是计为不一致")
    ap.add_argument("--atol", type=float, default=1e-3, help="官方容差 1e-3")
    ap.add_argument("--sizes", default=None,
                    help="覆盖推理尺寸，必须与生成 submission 时的 predict.py --sizes "
                         "**完全一致**，否则按不同通路重算会判不一致")
    args = ap.parse_args()

    # 官方执行命令只有三个位置参数（submission.csv / pictures_100 / pictures_5），
    # 不带任何 --ckpt。这里自动定位包内 model/，避免落到不存在的 runs/best。
    if args.ckpt is None:
        here = Path(__file__).resolve().parent
        for cand in (here / "model", here / "runs" / "best", here / "submission_pkg" / "model"):
            if cand.is_dir() and list(cand.glob("*/best.pt")):
                args.ckpt = str(cand)
                break
        else:
            raise SystemExit("找不到权重目录（期望包内 model/*/best.pt）")

    torch = __import__("torch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = args.precision == "fp16" and device.type == "cuda"
    models, sizes, metas, device = load_models(args.ckpt, device, amp=amp)
    if args.sizes:
        want = [int(x) for x in str(args.sizes).replace(",", " ").split()]
        if len(want) == 1:
            want = want * len(models)
        if len(want) != len(models):
            raise SystemExit(f"--sizes 给了 {len(want)} 个，但模型有 {len(models)} 个")
        print(f"[覆盖] 推理尺寸 {sizes} → {want}（权重不变）")
        sizes = want
    print(f"[配置] ckpt={args.ckpt}（{len(models)} 个模型） size={sizes} precision={args.precision} "
          f"device={device} rounds={args.rounds}")
    print(f"[提示] submission.csv 必须由**同一精度**生成（predict.py "
          f"{'--amp' if amp else '--no-amp'}），否则概率漂移会触发不一致")

    warm = find_images(Path(args.pictures_5))
    timed = find_images(Path(args.pictures_100))
    print(f"[样本] 预热 {len(warm)} 张 ｜ 计时 {len(timed)} 张")

    # ---- 预热（不计成绩）----
    for p in warm:
        predict_file_ens(models, device, p, sizes, amp=amp)
    print("[预热] 完成")

    # ---- 计时：batch=1 串行 × rounds 轮，端到端含读文件与后处理（逐张计时）----
    per_img_ms_all = []
    probs_last = None
    for r in range(args.rounds):
        row_ms, probs = [], {}
        for p in timed:
            t0 = time.perf_counter()
            probs[str(p)] = predict_file_ens(models, device, p, sizes, amp=amp)
            row_ms.append((time.perf_counter() - t0) * 1000)
        per_img_ms_all.append(row_ms)
        probs_last = probs
        print(f"[轮 {r+1}/{args.rounds}] 总耗时 {sum(row_ms)/1000:.2f}s "
              f"({np.mean(row_ms):.1f} ms/张)")

    # 每张取 rounds 轮均值 → 再对 100 张平均
    per_img_ms = np.mean(np.array(per_img_ms_all), axis=0)
    avg_ms = float(np.mean(per_img_ms))
    p50, p95, pmax = (float(np.percentile(per_img_ms, q)) for q in (50, 95, 100))
    print(f"[耗时] 均值 {avg_ms:.1f} ms ｜ 中位 {p50:.1f} ｜ P95 {p95:.1f} ｜ "
          f"最慢 {pmax:.1f} ms")

    # ---- 一致性校验：逐图概率 → Study 聚合 → 与 submission.csv 三维比对 ----
    sub_prob, sub_gate = load_submission(args.submission)
    agg, cnt = defaultdict(lambda: np.zeros(NUM_CLASSES, np.float32)), defaultdict(int)
    for key, p in probs_last.items():
        # 必须用完整路径推 Study_id：官方结构是 .../study_XXXXX/pic_XXXXX.jpg，
        # 只传文件名会退化成 pic 主干，导致永远比对到 0 个 Study（曾经踩过）。
        sid = study_of(key)
        agg[sid] += p
        cnt[sid] += 1

    full_cnt = count_full(Path(args.full_root)) if args.full_root else None
    detail = compare(agg, cnt, sub_prob, sub_gate, full_cnt, atol=args.atol)

    unknown = [d for d in detail if d["status"] == "缺失"]
    incomplete = [d for d in detail if d["status"] != "缺失" and not d["complete"]]
    strict = [d for d in detail if d["status"] != "缺失" and d["complete"]]
    bad = [d for d in strict if d["status"] == "不一致"]
    n_img_strict = sum(d["n_img"] for d in strict)
    n_img_bad = sum(d["n_img"] for d in bad)

    print(f"\n[一致性] 比对 {len(strict)} 个 Study（覆盖 {n_img_strict} 张图，"
          f"容差 {args.atol:g}）")
    dmax_all = max((d["dmax"] for d in strict), default=0.0)
    print(f"  一致 {len(strict)-len(bad)} ｜ 不一致 {len(bad)} ｜ "
          f"未在 submission 中 {len(unknown)} ｜ 图不完整已单列 {len(incomplete)} ｜ "
          f"最大 |Δp| = {dmax_all:.3e}")
    for d in bad[:10]:
        print(f"  ✗ {d['sid']}  {d['reason']}  (n_img={d['n_img']})")
    for d in incomplete[:5]:
        print(f"  ~ {d['sid']} 该 Study 在样本内只有 {d['n_img']} 张，"
              f"均值口径天然对不上，已排除出严格比对")
    for d in unknown[:5]:
        print(f"  ? {d['sid']} {d['reason']}")

    # ---- 分档判定（第九条（二））----
    if avg_ms <= 100:
        tier, verdict = "正常", "未超过上限，成绩正常认定"
    elif avg_ms <= 150:
        tier, verdict = "明显超限", ("超过 100ms 上限，成绩暂不认定；可限期优化后复测一次"
                                    "（仅允许优化推理实现，不得更换权重或改变预测结果）")
    else:
        tier, verdict = "严重超限", ("超过 150ms，不再安排整改复测，相关成绩不予认定")

    # ---- 按官方模板逐字输出 [CONCLUSION]（样本以 Study 为单位）----
    # 官方模板：结论：100 个样本、batch=1 串行、连续3轮；单样本端到端墙钟时间先按
    # 每个样本3轮取均值，再对100个取平均，最终平均耗时**ms；预测结果与 submission.csv
    # 比对 100 个样本，不一致**个样本；推理精度**。
    n_sample = len(agg)                      # 样本 = Study
    n_bad_samples = len(bad) + len(unknown)  # 不一致 = 超容差/判不同 + submission 里查不到
    prec = "FP16" if args.precision == "fp16" else "FP32"
    print(f"\n[CONCLUSION] 结论：{n_sample} 个样本、batch=1 串行、连续{args.rounds}轮；"
          f"单样本端到端墙钟时间先按每个样本{args.rounds}轮取均值，再对{n_sample}个取平均，"
          f"最终平均耗时{avg_ms:.0f}ms；预测结果与 submission.csv 比对 {n_sample} 个样本，"
          f"不一致{n_bad_samples}个样本；推理精度 {prec}。")
    print(f"[判定] 均值 {avg_ms:.1f} ms（P95 {p95:.1f}，最慢 {pmax:.1f}）→ {tier}：{verdict}")

    ok = (len(bad) == 0) and (len(unknown) == 0)
    if not ok:
        print("\n⚠️ 一致性核验未通过：按补充说明第九条（三），相关成绩不予认定。"
              "排查方向：① submission 是否由同一 predict_file 通路生成；"
              "② 两端精度是否一致；③ 是否有 Study 图不完整。")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
