"""夜间队列结果分析（2026-11-01）

输入：runs/.cache_valid_pred/*_valid_fp16.npz（图级概率，统一通路）
输出：study 级 macro-AUC、8 种子噪声、Mixup 4 对逐 seed 配对、融合贡献

口径说明
--------
* auc      = Study 级混池 macro-AUC（与历史 pair_boot/fusion 分析一致）
* auc_view = 按 test 的 Study 级主导体位构成加权（仅事后诊断 gap，不回流训练）
* Δ 一律定义为 B − A，B 为 Mixup，A 为同 seed 基线
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from metrics import aggregate_study, macro_auc          # noqa: E402
from data import CLASS_NAMES, VIEW_POSITIONS           # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"

SEEDS = ["v7_cnxT_320_light", "v22_v7seed1", "v22_v7seed2", "v22_v7seed3",
         "v22_v7seed4", "v22_v7seed5", "v22_v7seed6", "v22_v7seed7"]
PAIRS = [("v7_cnxT_320_light", "v29_mixup_s42"),
         ("v22_v7seed1", "v29_mixup_s1"),
         ("v22_v7seed2", "v29_mixup_s2"),
         ("v22_v7seed3", "v29_mixup_s3")]


def load(tag):
    z = np.load(CACHE / f"{tag}_valid_fp16.npz", allow_pickle=True)
    return z["p"].astype(np.float64), z["y"], z["sid"], z["vp"]


def study(tag):
    p, y, sid, vp = load(tag)
    ys, ps = aggregate_study(y, p, sid)
    usid = np.array(list(dict.fromkeys(sid)))
    # 每个 Study 的主导体位（取该 Study 首张图，与 data.dominant_view 同义）
    first = pd.Series(vp).groupby(pd.Series(sid).values, sort=False).first()
    sv = first.reindex(usid).values
    return ys, ps, usid, sv


def main():
    # ---- test 体位构成（Study 级，主导体位）→ 仅用于诊断加权
    te = pd.read_csv(ROOT / "data/raw/cxr_first/test.csv", encoding="utf-8-sig", dtype=str)
    g = te.groupby("Study_id").ViewPosition.agg(lambda s: s.fillna("NA").iloc[0])
    tw = g.value_counts(normalize=True)
    W = {i: float(tw.get(v, 0.0)) for i, v in enumerate(VIEW_POSITIONS)}
    tot = sum(W.values())
    W = {k: v / tot for k, v in W.items() if v > 0} if tot else None

    print(f"[test 体位构成 Study 级] " + " ".join(f"{VIEW_POSITIONS[i]}={w:.3f}" for i, w in W.items()))

    tags = SEEDS + [b for _, b in PAIRS]
    S = {}
    for t in tags:
        ys, ps, usid, sv = study(t)
        a = macro_auc(ys, ps)[0]
        wa = sum(w * macro_auc(ys[sv == i], ps[sv == i])[0]
                 for i, w in W.items() if (sv == i).sum() > 20)
        S[t] = dict(auc=a, view=wa, y=ys, p=ps, sid=usid, sv=sv)
        assert np.array_equal(ys, S[tags[0]]["y"]), f"{t} 标签不一致"

    print(f"\n{'run':<20}{'auc':>10}{'auc_view':>11}{'vs 8seed均值':>14}")
    base8 = np.array([S[t]["auc"] for t in SEEDS])
    mu, sd = base8.mean(), base8.std(ddof=1)
    for t in tags:
        print(f"{t:<20}{S[t]['auc']:>10.6f}{S[t]['view']:>11.6f}{S[t]['auc']-mu:>+14.6f}")

    print(f"\n[8 种子噪声] mean={mu:.6f} sd={sd:.6f} 门槛2σ={2*sd:.6f}")
    print(f"  极差 {base8.max()-base8.min():.6f} ｜ 95%CI(σ) "
          f"[{sd*np.sqrt(7/16.01):.4f}, {sd*np.sqrt(7/1.69):.4f}]")
    print(f"  参照：旧 4 种子 σ=0.0053（门槛 0.0150）｜五折配对门槛 0.0034")

    # ---- Mixup 逐 seed 配对
    print(f"\n[Mixup 逐 seed 配对] Δ = mixup − 基线")
    ds = []
    for a, b in PAIRS:
        d = S[b]["auc"] - S[a]["auc"]
        ds.append(d)
        print(f"  {a:<20} {S[a]['auc']:.6f} → {b:<16} {S[b]['auc']:.6f}   Δ={d:+.6f}")
    ds = np.array(ds)
    print(f"  均值 Δ = {ds.mean():+.6f}  sd = {ds.std(ddof=1):.6f}  同号 {abs((ds>0).sum()-2)}/4"
          f"（{(ds>0).sum()}/4 为正）")
    se = ds.std(ddof=1) / np.sqrt(len(ds))
    t = ds.mean() / se
    print(f"  SE={se:.6f}  t={t:+.2f} (df=3)  |Δ|/门槛(0.0150)={abs(ds.mean())/0.015:.2f}"
          f"  |Δ|/σ_seed={abs(ds.mean())/sd:.2f}")

    # ---- 逐类：mixup 是否改变了某一类
    print(f"\n[逐类 Δ（4 对均值）]")
    y0 = S[SEEDS[0]]["y"]
    pa_arm = aggregate_study(y0, np.mean([S[a]["p"] for a, _ in PAIRS], axis=0), S[SEEDS[0]]["sid"])[1]
    pb_arm = aggregate_study(y0, np.mean([S[b]["p"] for _, b in PAIRS], axis=0), S[SEEDS[0]]["sid"])[1]
    for k in range(10):
        a1, b1 = roc_auc_score(ys[:, k], pa_arm[:, k]), roc_auc_score(ys[:, k], pb_arm[:, k])
        print(f"  {k} {CLASS_NAMES[k]:<14} 基线{a1:.4f}  mixup{b1:.4f}  Δ={b1-a1:+.4f}")

    # ---- 融合：Mixup 成员是否带来多样性
    print(f"\n[融合] 4 seed 平均 单臂 vs 双臂混合")
    avg_base = np.mean([S[t]["p"] for t in SEEDS], axis=0)
    avg_mix = np.mean([S[b]["p"] for _, b in PAIRS], axis=0)
    all8 = np.mean([S[t]["p"] for t in tags], axis=0)
    for nm, arr in [("8 base seed 平均", avg_base), ("4 mixup 平均", avg_mix),
                    ("12 个全平均", all8),
                    ("4base+4mix (8成员)", np.mean([S[t]["p"] for t in tags[:8] + [b for _, b in PAIRS]], axis=0))]:
        print(f"  {nm:<22} {macro_auc(ys, arr)[0]:.6f}")
    cor = np.corrcoef(avg_base.ravel(), avg_mix.ravel())[0, 1]
    print(f"  两臂平均预测相关 r = {cor:.4f}")

    out = dict(seed_mean=float(mu), seed_sd=float(sd), gate2sigma=float(2 * sd),
               seed_auc={t: float(S[t]["auc"]) for t in SEEDS},
               mixup_auc={b: float(S[b]["auc"]) for _, b in PAIRS},
               mixup_delta=[float(x) for x in ds], mixup_delta_mean=float(ds.mean()),
               mixup_delta_sd=float(ds.std(ddof=1)), mixup_t=float(t),
               corr_arms=float(cor))
    (ROOT / "runs" / "night_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n[写出] runs/night_report.json")


if __name__ == "__main__":
    main()
