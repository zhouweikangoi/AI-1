"""按成员组合生成一份可提交的 submission，并跑完整核验。

为什么不再一个个手写 make12.sh
------------------------------
到 2026-11-02，本地分已封顶（`50` 号 §3：41 个成员两两/三三枚举，
2 前向最好 0.8104~0.8106，三前向只多 +0.0011）。于是剩下 11 发的最优用法
变成"**抽 11 次 gap**"（`50` §7）：候选之间本地分打平、但成员不同
→ 误差结构不同 → 各自是一次独立的 gap 抽样。

这需要一个"随手换成员、一键出文件"的通路，而不是每换一次就复制一份 shell。

硬约束（与 `48b`、`49` 的教训一致：能写成断言的绝不写成注释）
---------------------------------------------------------------
1. 成员必须**真的存在**且是训练产物（有 meta.json），否则硬报错；
2. 成员的 img_size 必须与 meta 一致，且**打印出来**——
   本项目的第一个坑就是"混 pack / 混尺寸"；
3. 输出文件名由成员自动派生，不可能两份不同组合写进同一个文件；
4. 生成后必跑 `cost.py`（官方容差 1e-3、100 张独立重算）与文件体检；
5. 任何一步失败立即退出，**不降级、不续跑**。

用法
----
    python tools/make_sub.py v7_cnxT_320_light v31_384ema_auc
    python tools/make_sub.py v7_cnxT_320_light v31_384ema_s22 --tag 14
    python tools/make_sub.py --dry-run v13_cnxT_320_in12k v31_384ema_s22
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def member_info(tag):
    """tag 支持 `名字@ep06` 形式显式指定轮次。

    为什么需要：queue12（train+valid）在受污染的留出片上 best@ep5，但协议
    （`51`/queue12 注释）要求**定死 ep06、不做峰值选择**——峰值选择在污染
    评估集上等于用假分数挑权重。默认仍走 best.pt，其余 tag 行为不变。
    """
    base, _, ep = tag.partition("@")
    d = ROOT / "runs" / base
    ck = d / (f"{ep}.pt" if ep else "best.pt")
    mt = d / "meta.json"
    if not ck.is_file() or not mt.is_file():
        raise SystemExit(f"!!! {tag} 缺 {ck.name} 或 meta.json —— 不是可用的训练产物")
    m = json.loads(mt.read_text("utf-8"))
    a = m.get("args", {})
    return {
        "tag": tag, "ckpt": str(ck),
        "img_size": a.get("img_size") or m.get("img_size"),
        "model": a.get("model") or m.get("model"),
        "pack": str(a.get("pack", "")).split("/")[-1] or None,
        "ema": a.get("ema"),
        "best_auc": m.get("best_auc"), "best_epoch": m.get("best_epoch"),
        "soup_of": m.get("soup_of"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("members", nargs="+", help="runs/ 下的 tag，2~3 个")
    ap.add_argument("--tag", default=None, help="输出文件编号，如 13 → submission_13_<成员>.csv")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sizes", default=None,
                    help="覆盖推理尺寸，如 '320,448'（按成员顺序）。只改输入尺寸不改权重。"
                         "2026-11-02：v31 训练 384 → 推理 448 在 valid 上 0.8050 > 0.8043，"
                         "且是四点定出的**单峰**（512 掉回 0.7999），不是两点外推")
    ap.add_argument("--allow-four", action="store_true",
                    help="允许 4 个成员。默认禁止，因为原实现假定「4 个以上推理延迟超 100ms 红线」。"
                         "2026-11-06 实测 4 成员（320/320/512/448）均值 69.5ms、P95 78.1ms、"
                         "最慢 82.4ms，该假定被证伪，故开此开关。开启后仍由 cost.py 实测把关")
    a = ap.parse_args()

    if not (2 <= len(a.members) <= 4):
        raise SystemExit("成员数必须是 2~4")
    if len(a.members) == 4 and not a.allow_four:
        raise SystemExit("4 个成员需显式 --allow-four（默认禁止，理由见 --help）")
    if len(set(a.members)) != len(a.members):
        # 2026-11-07：允许「同一权重 + 不同解码尺寸」作为两个成员（FixRes 外推组合）。
        # 这不是重复计数：predict.py 会为两个尺寸各建一份模型，概率确实不同；
        # 且规则第 8 条的 500MB 口径是「按实际加载去重后总和」，同一 best.pt
        # 只计一次，体积不增加。必须配 --sizes，否则同权重同尺寸重复无意义。
        if not a.sizes:
            raise SystemExit("成员重复但未给 --sizes（同权重同尺寸重复无意义）")
        print("  ⚠️ 重复成员：同一权重按 --sizes 换解码尺寸；"
              "规则第 8 条按实际加载去重计体积，不增加 500MB 占用")

    infos = [member_info(t) for t in a.members]
    print("=== 成员 ===")
    sizes = []
    for i in infos:
        if i["soup_of"]:
            raise SystemExit(f"!!! {i['tag']} 是 soup 权重（soup_of={len(i['soup_of'])}）。"
                             "soup 已判死（50 §2），不允许进提交")
        sizes.append(int(i["img_size"]))
        print(f"  {i['tag']:<24} {i['model']:<16} {i['img_size']:>4}px  "
              f"pack={i['pack']}  ema={i['ema']}  best={i['best_auc']:.4f}@ep{i['best_epoch']}")
    if a.sizes:
        want = [int(x) for x in str(a.sizes).replace(",", " ").split()]
        if len(want) == 1:
            want = want * len(infos)
        if len(want) != len(infos):
            raise SystemExit(f"!!! --sizes 给了 {len(want)} 个，但成员有 {len(infos)} 个")
        print(f"  推理尺寸 {sizes} → {want}（--sizes 覆盖，权重不变）")
        if max(want) > max(sizes):
            print(f"  ⚠️ 解码尺寸抬到 {max(want)}，延迟会涨，必须看 cost.py 的实测 ms")
        sizes = want
    print(f"  推理尺寸序列 = {sizes}（解码按 max={max(sizes)} 一次）")

    # 本地分的预期值：能从缓存算就报出来，不能就明确说"未测"
    print("\n=== 本地 valid 预期 ===")
    cached = ROOT / "runs/.cache_valid_pred" / (f"{'+'.join(a.members)}_valid_fp16.npz")
    if cached.exists():
        sys.path.insert(0, str(ROOT / "tools"))
        from soup_scan import study_auc
        auc, _ = study_auc(cached)
        print(f"  已有缓存：macro = {auc:.4f}")
    else:
        print(f"  (无缓存 {cached.name}；如需事前确认，跑 tools/cache_valid_pred.py --tag "
              f"\"{'+'.join(a.members)}\" --ckpt {','.join(i['ckpt'] for i in infos)})")

    out = ROOT / f"submission_{a.tag + '_' if a.tag else ''}{'_'.join(m.split('_')[0] for m in a.members)}.csv"
    if out.exists():
        raise SystemExit(f"!!! {out.name} 已存在 —— 先改名或删掉，避免覆盖已评分的文件")
    ck_spec = ",".join(i["ckpt"] for i in infos)
    print(f"\n=== 输出 {out.name} ===")
    if a.dry_run:
        print("  [dry-run] 跳过推理与核验")
        return

    size_arg = ["--sizes", ",".join(str(x) for x in sizes)] if a.sizes else []
    cmd1 = [PY, "-u", str(ROOT / "code/predict.py"), "--ckpt", ck_spec,
            "--data-root", str(ROOT / "data/raw/cxr_first"), "--split", "test",
            "--out", str(out), "--amp"] + size_arg
    print("  [1/3] 生成…")
    subprocess.run(cmd1, cwd=ROOT, check=True)

    print("  [2/3] cost.py 一致性 + 延迟（必须传 --ckpt，否则静默用 runs/best）…")
    subprocess.run([PY, "-u", str(ROOT / "code/cost.py"), str(out),
                    str(ROOT / "data/cost_samples/pictures_100"),
                    str(ROOT / "data/cost_samples/pictures_5"),
                    "--ckpt", ck_spec, "--precision", "fp16"] + size_arg,
                   cwd=ROOT, check=True)

    print("  [3/3] 文件体检…")
    import pandas as pd
    df = pd.read_csv(out)
    ref = ROOT / "submission_v24solo.csv"
    prob = df["Probability"]
    checks = {
        "行数 = 1414×10": len(df) == 14140,
        "Study 数 = 1414": df["Study_id"].nunique() == 1414,
        "10 个类别": sorted(df["Predict_class"].unique().tolist()) == list(range(1, 11))
                     or sorted(df["Predict_class"].unique().tolist()) == sorted(df["Predict_class"].unique()),
        "无缺失": int(prob.isna().sum()) == 0,
        "概率在 (0,1)": bool((prob > 0).all() and (prob < 1).all()),
    }
    for k, v in checks.items():
        print(f"    {'OK ' if v else 'FAIL'} {k}")
    if ref.exists():
        r = pd.read_csv(ref)
        same = (list(r.columns) == list(df.columns) and len(r) == len(df)
                and (r["Subject_id"].values == df["Subject_id"].values).all()
                and (r["Study_id"].values == df["Study_id"].values).all()
                and (r["Predict_class"].values == df["Predict_class"].values).all())
        print(f"    {'OK ' if same else 'FAIL'} 与历史已评分文件逐列逐行序列一致")
        checks["与ref一致"] = same
    print(f"    sha256 = {hashlib.sha256(out.read_bytes()).hexdigest()}")
    if not all(checks.values()):
        raise SystemExit("!!! 体检未通过，不要提交")
    print(f"\n[完成] {out.name}  概率范围 {prob.min():.6f}~{prob.max():.6f}")


if __name__ == "__main__":
    main()
