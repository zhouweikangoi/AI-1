"""五折 OOF 的真实分辨率实测（零 GPU，读现成 npz）。

回答一个问题：31 号文档 §4 写的"五折 OOF 配对 σ ≈ 0.001~0.002"是真的吗？

数据：本地已有两套**同划分**的五折 OOF
  A = runs/cv/oof_fold{0..4}.npz   （10 ep, seed 2026）
  B = runs/cv/oof2_fold{0..4}.npz  （15 ep + EMA）
rows/sid 逐折完全相同，可直接配对。

口径：
  1. 逐折 macro 与 Δ（同折配对，消掉折间难度差异）
  2. std(Δ_f)：5 个折的配对差离散度 —— 这是"跨折重复"给的分辨率
  3. 拼接 18513 Study 后的 patient-level cluster bootstrap σ(Δ)
  4. 换算门槛 2.83σ，与 31 号表的 0.015 对比
"""
import sys, json
import numpy as np

sys.path.insert(0, "code")
from metrics import aggregate_study, macro_auc

FOLDS = list(range(5))
CLASS_NAMES = ["EnlargedCM", "Pneumothorax", "Consolidation", "Pneumonia", "Edema",
               "Cardiomegaly", "Atelectasis", "LungOpacity", "PleuralEff", "NoFinding"]


def load_pair(f):
    a = np.load(f"runs/cv/oof_fold{f}.npz", allow_pickle=True)
    b = np.load(f"runs/cv/oof2_fold{f}.npz", allow_pickle=True)
    assert np.array_equal(a["rows"], b["rows"]), f"fold{f} rows 不一致"
    ya, pa = aggregate_study(a["y"], a["p"], a["sid"])
    yb, pb = aggregate_study(b["y"], b["p"], b["sid"])
    assert np.array_equal(ya, yb), f"fold{f} 聚合后标签不一致"
    # groupby(sort=False) 保持首次出现顺序，Study 级 sid 按同样规则重建
    import pandas as pd
    usid = pd.unique(pd.Series(a["sid"])).astype(str)
    assert len(usid) == len(ya) == len(pa), f"fold{f} Study 数不匹配 {len(usid)}/{len(ya)}"
    return ya, pa, pb, usid, a["rows"]


def main():
    rows_all, sid_all, y_all, pa_all, pb_all, fold_all = [], [], [], [], [], []
    per_fold = []
    print(f"{'fold':>4} {'n_study':>8} {'A':>9} {'B':>9} {'Δ(B-A)':>9}")
    for f in FOLDS:
        y, pa, pb, sid, rows = load_pair(f)
        ma = macro_auc(y, pa)[0]
        mb = macro_auc(y, pb)[0]
        per_fold.append((f, len(y), ma, mb, mb - ma))
        print(f"{f:>4} {len(y):>8} {ma:9.6f} {mb:9.6f} {mb-ma:+9.6f}")
        rows_all.append(rows); sid_all.append(sid)
        y_all.append(y); pa_all.append(pa); pb_all.append(pb)
        fold_all.append(np.full(len(y), f, dtype=np.int8))

    y = np.concatenate(y_all); pa = np.concatenate(pa_all); pb = np.concatenate(pb_all)
    sid = np.concatenate(sid_all)          # Study 级 sid
    foldv = np.concatenate(fold_all)

    deltas = np.array([d for *_, d in per_fold])
    n_fold = len(deltas)

    print("\n=== 逐折配对 Δ ===")
    print(f"mean(Δ_f)   = {deltas.mean():+.6f}")
    print(f"std(Δ_f)    = {deltas.std(ddof=1):.6f}   (df={n_fold-1})")
    print(f"极差        = {deltas.max()-deltas.min():.6f}")
    print(f"符号一致    = {'是' if (deltas>0).all() or (deltas<0).all() else '否'}  ({[f'{d:+.4f}' for d in deltas]})")

    # 逐折 A 单独看折间难度差异（用来证明配对确实消掉了它）
    ma_fold = np.array([m for _, _, m, _, _ in per_fold])
    mb_fold = np.array([m for _, _, _, m, _ in per_fold])
    print(f"\n折间难度：A 的 5 折 std = {ma_fold.std(ddof=1):.6f}，B 的 5 折 std = {mb_fold.std(ddof=1):.6f}")
    print(f"          配对后 Δ 的 std   = {deltas.std(ddof=1):.6f}  → 配对消掉了 "
          f"{1 - deltas.std(ddof=1)/np.sqrt((ma_fold.var(ddof=1)+mb_fold.var(ddof=1))/2):.1%} 的折间方差")

    # 拼接整体（注意：绝对水平有跨折尺度问题）
    mA = macro_auc(y, pa)[0]; mB = macro_auc(y, pb)[0]
    print(f"\n=== 拼接 {len(y)} Study ===")
    print(f"A 拼接 macro = {mA:.6f}   (逐折平均 {ma_fold.mean():.6f}, 差 {mA-ma_fold.mean():+.6f})")
    print(f"B 拼接 macro = {mB:.6f}   (逐折平均 {mb_fold.mean():.6f}, 差 {mB-mb_fold.mean():+.6f})")
    print(f"拼接 Δ       = {mB-mA:+.6f}")

    # patient-level cluster bootstrap：sid → subject 映射取自 oof_all5（图级，含 subject 列）
    subj = np.load("local_handoff/oof_all5.npz", allow_pickle=True)
    s2p = dict(zip([str(x) for x in subj["sid"]], [str(x) for x in subj["subject"]]))
    miss = [s for s in sid if s not in s2p]
    assert not miss, f"{len(miss)} 个 sid 查不到 subject，例如 {miss[:3]}"
    pid = np.array([s2p[s] for s in sid])
    uniq, inv = np.unique(pid, return_inverse=True)
    del uniq
    n_pt = int(inv.max()) + 1
    bucket = {}
    for i, g in enumerate(inv.tolist()):
        bucket.setdefault(g, []).append(i)
    groups = [np.asarray(v, dtype=np.int64) for _, v in sorted(bucket.items())]
    print(f"\n患者数 = {len(groups)}   Study 数 = {len(y)}")
    assert sum(len(g) for g in groups) == len(y)

    rng = np.random.default_rng(2026)
    B = 500
    ds = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        ds[b] = macro_auc(y[idx], pb[idx])[0] - macro_auc(y[idx], pa[idx])[0]

    sd_boot = ds.std(ddof=1)
    print(f"\n=== patient-level cluster bootstrap (B={B}) ===")
    print(f"σ_boot(Δ)   = {sd_boot:.6f}")
    print(f"CI95        = [{np.percentile(ds,2.5):+.6f}, {np.percentile(ds,97.5):+.6f}]")
    print(f"P(Δ>0)      = {(ds>0).mean():.1%}")

    sd_f = deltas.std(ddof=1)
    print("\n=== 门槛（口径同 31 号表：最小可判 Δ = 2σ_Δ）===")
    print(f"σ_Δ(五折, 同 seed 配对) = {sd_f:.6f}  → 门槛 {2*sd_f:.6f}   ← 本实验实测")
    print(f"σ_boot(拼接, 仅评估抽样) = {sd_boot:.6f}  → {2*sd_boot:.6f}   ← 低估，不含折间效应异质性")
    print(f"若两候选各跑 5 折但 seed 不同：σ_Δ = √({sd_f:.4f}²+(√2·0.0053/√5)²) = "
          f"{np.hypot(sd_f, np.sqrt(2)*0.0053/np.sqrt(5)):.6f} → 门槛 {2*np.hypot(sd_f, np.sqrt(2)*0.0053/np.sqrt(5)):.6f}")
    print(f"31 号表单次门槛          = 0.015000")
    print(f"31 号文档 §4 声称         = 0.001~0.002")
    print(f"线上重提交 sd            = 0.004400   ← 决策地板")

    out = dict(per_fold=[dict(fold=f, n=int(n), A=a, B=b, d=d) for f, n, a, b, d in per_fold],
               mean_delta=float(deltas.mean()), std_delta_fold=float(deltas.std(ddof=1)),
               sd_boot=float(sd_boot), n_study=int(len(y)), n_patient=int(len(groups)),
               macro_A_pool=float(mA), macro_B_pool=float(mB), delta_pool=float(mB - mA),
               thr_fold=float(2*deltas.std(ddof=1)), thr_boot=float(2.83*sd_boot))
    with open("runs/oof_resolution.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("\n→ runs/oof_resolution.json")


if __name__ == "__main__":
    main()
