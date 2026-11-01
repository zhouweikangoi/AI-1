"""跨机核验：队友 B（b39_*）与本机（v7/v22/v29）的对照分析

做四件事
--------
1. 同 seed 同配方的跨机重跑差（v7 seed42 vs b39_ctrl_s42 seed42）→ 直接测跨机噪声
2. 把 b39_ctrl_s42 并入种子池 → 9 种子分布，重新定位 v7 的偏移
3. 7 个 mixup run（本机 4 + 队友 3）的合并判负强度
4. 逐 epoch 曲线对照（两台机器的 history 内部自洽比较）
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
from data import CLASS_NAMES                            # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"

MY_SEEDS = ["v7_cnxT_320_light", "v22_v7seed1", "v22_v7seed2", "v22_v7seed3",
            "v22_v7seed4", "v22_v7seed5", "v22_v7seed6", "v22_v7seed7"]
B_SEEDS = ["b39_ctrl_s42"]
MY_MIX = [("v7_cnxT_320_light", "v29_mixup_s42"),
          ("v22_v7seed1", "v29_mixup_s1"),
          ("v22_v7seed2", "v29_mixup_s2"),
          ("v22_v7seed3", "v29_mixup_s3")]
B_MIX = [("b39_ctrl_s42", "b39_mixup_s42"),
         ("b39_ctrl_s42", "b39_mixup_s1"),
         ("b39_ctrl_s42", "b39_mixup_s2")]


def study(tag):
    z = np.load(CACHE / f"{tag}_valid_fp16.npz", allow_pickle=True)
    p, y, sid, vp = z["p"].astype(np.float64), z["y"], z["sid"], z["vp"]
    ys, ps = aggregate_study(y, p, sid)
    usid = np.array(list(dict.fromkeys(sid)))
    sv = pd.Series(vp).groupby(pd.Series(sid).values, sort=False).first().reindex(usid).values
    return dict(auc=macro_auc(ys, ps)[0], y=ys, p=ps, sid=usid, sv=sv)


def hist(tag):
    m = json.loads((ROOT / "runs" / tag / "meta.json").read_text(encoding="utf-8"))
    return m["history"], m.get("best_epoch"), m.get("best_auc")


def main():
    all_tags = MY_SEEDS + B_SEEDS + [b for _, b in MY_MIX] + [b for _, b in B_MIX]
    all_tags += ["v10_cnxT_384_ema", "v13_cnxT_320_in12k", "v24_cnxT_384"]
    S = {}
    for t in all_tags:
        S[t] = study(t)
        assert np.array_equal(S[t]["y"], S[MY_SEEDS[0]]["y"]), f"{t} 标签不一致"

    # ---------- 1. 跨机同 seed ----------
    print("=" * 74)
    print("1. 跨机重跑（同 seed 42、同配方，仅 select_by 不同）")
    print("=" * 74)
    a, b = S["v7_cnxT_320_light"]["auc"], S["b39_ctrl_s42"]["auc"]
    hv, epv, bv = hist("v7_cnxT_320_light")
    hb, epb, bb = hist("b39_ctrl_s42")
    print(f"  本机 v7        (seed42, select=view) best_ep={epv}  pack口径 AUC={a:.6f}")
    print(f"  队友 ctrl_s42  (seed42, select=auc ) best_ep={epb}  pack口径 AUC={b:.6f}")
    print(f"  跨机重跑差 = {b - a:+.6f}")
    print(f"\n  逐 epoch auc_study（各自的 history，同通路内部自洽）:")
    print(f"  {'ep':>3} {'本机 v7':>9} {'队友 ctrl':>10} {'差':>9}")
    for i in range(min(len(hv), len(hb))):
        x, y_ = hv[i]["auc_study"], hb[i]["auc_study"]
        print(f"  {i+1:>3} {x:>9.4f} {y_:>10.4f} {y_-x:>+9.4f}")
    d6 = hb[5]["auc_study"] - hv[5]["auc_study"]
    print(f"\n  ★ 同 epoch-6 跨机差 = {d6:+.4f}（这是跨机噪声的直接测量，不含选优口径混淆）")

    # ---------- 2. 种子池 ----------
    print("\n" + "=" * 74)
    print("2. 种子池：8 种子（本机） vs 9 种子（+队友 ctrl）")
    print("=" * 74)
    base8 = np.array([S[t]["auc"] for t in MY_SEEDS])
    base9 = np.array([S[t]["auc"] for t in MY_SEEDS + B_SEEDS])
    for nm, arr in [("8 种子", base8), ("9 种子", base9)]:
        print(f"  {nm}: mean={arr.mean():.6f} sd={arr.std(ddof=1):.6f} "
              f"门槛2σ={2*arr.std(ddof=1):.4f} min={arr.min():.4f} max={arr.max():.4f}")
    z = (S["b39_ctrl_s42"]["auc"] - base8.mean()) / base8.std(ddof=1)
    print(f"  队友 ctrl 在 8 种子带内 z = {z:+.2f}σ  → {'落在带内' if abs(z)<2 else '越界'}")
    zv = (S["v7_cnxT_320_light"]["auc"] - base9.mean()) / base9.std(ddof=1)
    print(f"  v7 在 9 种子带内 z = {zv:+.2f}σ")

    # 融合
    print("\n  融合（Study 级概率平均）:")
    gy = S[MY_SEEDS[0]]["y"]
    for nm, tags in [("8seed", MY_SEEDS), ("9seed", MY_SEEDS + B_SEEDS)]:
        p = np.mean([S[t]["p"] for t in tags], axis=0)
        print(f"    {nm:<28} {macro_auc(gy, p)[0]:.6f}")
    for nm, tags in [("v7+v10", ["v7_cnxT_320_light", "v10_cnxT_384_ema"]),
                     ("v7+v10+v13", ["v7_cnxT_320_light", "v10_cnxT_384_ema", "v13_cnxT_320_in12k"])]:
        try:
            p = np.mean([S[t]["p"] for t in tags], axis=0)
            print(f"    {nm:<28} {macro_auc(gy, p)[0]:.6f}")
        except KeyError:
            print(f"    {nm:<28} 缺缓存")

    # ---------- 3. Mixup 合并 ----------
    print("\n" + "=" * 74)
    print("3. Mixup：本机 4 对 + 队友 3 对 = 7 对")
    print("=" * 74)
    deltas = []
    print(f"  {'配对':<34}{'基线':>10}{'mixup':>10}{'Δ':>10}")
    for src, prs in [("本机", MY_MIX), ("队友", B_MIX)]:
        for x, y_ in prs:
            d = S[y_]["auc"] - S[x]["auc"]
            deltas.append(d)
            print(f"  [{src}] {x.replace('_cnxT_320_light','').replace('v22_v7seed','my_s'):<16}→"
                  f"{y_.replace('v29_mixup_','my_').replace('b39_','b_'):<14}"
                  f"{S[x]['auc']:>10.6f}{S[y_]['auc']:>10.6f}{d:>+10.6f}")
    ds = np.array(deltas)
    n = len(ds)
    se = ds.std(ddof=1) / np.sqrt(n)
    print(f"\n  n={n}  mean={ds.mean():+.6f}  sd={ds.std(ddof=1):.6f}  SE={se:.6f}")
    print(f"  全负? {(ds<0).sum()}/{n}   t={ds.mean()/se:+.2f} (df={n-1})")
    print(f"  |mean|/9种子门槛(2σ={2*base9.std(ddof=1):.4f}) = {abs(ds.mean())/(2*base9.std(ddof=1)):.2f}")

    # 同 seed 跨机配对一致性
    print(f"\n  同 seed 跨机一致性（Δ 本机 vs Δ 队友）:")
    for s_mine, s_team in [("v29_mixup_s42", "b39_mixup_s42"),
                           ("v29_mixup_s1", "b39_mixup_s1"),
                           ("v29_mixup_s2", "b39_mixup_s2")]:
        d_m = S[s_mine]["auc"] - S["v7_cnxT_320_light"]["auc"] if "s42" in s_mine else \
            S[s_mine]["auc"] - S["v22_v7seed" + s_mine[-1]]["auc"]
        d_t = S[s_team]["auc"] - S["b39_ctrl_s42"]["auc"]
        print(f"    seed {s_mine[-3:]:<5} 本机Δ={d_m:+.6f}  队友Δ={d_t:+.6f}  差={d_t-d_m:+.6f}")

    # ---------- 4. 臂内相关 ----------
    print("\n" + "=" * 74)
    print("4. 多样性：8 基线种子 vs 4 本机 mixup vs 3 队友 mixup 的两两相关")
    print("=" * 74)

    def pair_corr(tags):
        ps = [S[t]["p"].ravel() for t in tags]
        cs = [np.corrcoef(ps[i], ps[j])[0, 1]
              for i in range(len(ps)) for j in range(i + 1, len(ps))]
        return np.mean(cs), np.std(cs), len(cs)

    for nm, tags in [("8 基线种子（本机）", MY_SEEDS),
                     ("4 mixup（本机,全部ep10）", [b for _, b in MY_MIX]),
                     ("3 mixup（队友）", [b for _, b in B_MIX]),
                     ("混合 7 mixup", [b for _, b in MY_MIX] + [b for _, b in B_MIX])]:
        m, s, k = pair_corr(tags)
        print(f"  {nm:<28} r={m:.4f} ± {s:.4f}  ({k} 对)")

    # ---- 融合增益：n 个成员的均值 vs 单模最好
    print("\n  各臂的融合增益（成员均值 − 单模最好）:")
    arms = [("8 基线种子", MY_SEEDS),
            ("4 mixup 本机", [b for _, b in MY_MIX]),
            ("7 mixup 全部", [b for _, b in MY_MIX] + [b for _, b in B_MIX])]
    for nm, tags in arms:
        enc = macro_auc(gy, np.mean([S[t]["p"] for t in tags], axis=0))[0]
        best1 = max(S[t]["auc"] for t in tags)
        print(f"    {nm:<16} n={len(tags)}  集成={enc:.6f}  单模最好={best1:.6f}  增益={enc-best1:+.6f}")

    # ---- 跨臂混合：基线 + mixup 是否相加
    print("\n  跨臂混合（基线臂 + mixup 臂）:")
    combos = [("8base", MY_SEEDS),
              ("8base+7mix", MY_SEEDS + [b for _, b in MY_MIX] + [b for _, b in B_MIX]),
              ("8base+4mymix", MY_SEEDS + [b for _, b in MY_MIX]),
              ("v7+v10", ["v7_cnxT_320_light", "v10_cnxT_384_ema"]),
              ("v7+v10+v13", ["v7_cnxT_320_light", "v10_cnxT_384_ema", "v13_cnxT_320_in12k"]),
              ("v7+v10+v24", ["v7_cnxT_320_light", "v10_cnxT_384_ema", "v24_cnxT_384"]),
              ("9seed+v10", MY_SEEDS + B_SEEDS + ["v10_cnxT_384_ema"]),
              ("9seed+v10+v13", MY_SEEDS + B_SEEDS + ["v10_cnxT_384_ema", "v13_cnxT_320_in12k"])]
    for nm, tags in combos:
        print(f"    {nm:<16} n={len(tags)}  {macro_auc(gy, np.mean([S[t]['p'] for t in tags], axis=0))[0]:.6f}")

    # best_ep 与相关的关系（检验"欠拟合→高相关"假说）
    print(f"\n  best_ep 与相关（检验'欠拟合导致高相关'）:")
    eps = {}
    for t in MY_SEEDS + [b for _, b in MY_MIX] + [b for _, b in B_MIX] + B_SEEDS:
        _, ep, _ = hist(t)
        eps[t] = ep
    late = [t for t in MY_SEEDS if eps[t] >= 6]
    early = [t for t in MY_SEEDS if eps[t] <= 5]
    for nm, tags in [("基线中 best_ep>=6", late), ("基线中 best_ep<=5", early)]:
        if len(tags) >= 2:
            m, s, k = pair_corr(tags)
            print(f"    {nm:<22} n={len(tags)} r={m:.4f} ({k} 对)  eps={[eps[t] for t in tags]}")

    out = dict(cross_machine_delta=float(b - a),
               same_ep6_delta=float(d6),
               seed8_mean=float(base8.mean()), seed8_sd=float(base8.std(ddof=1)),
               seed9_mean=float(base9.mean()), seed9_sd=float(base9.std(ddof=1)),
               team_ctrl_z=float(z), v7_z_in9=float(zv),
               mixup_deltas=[float(x) for x in ds], mixup_n=int(n),
               mixup_mean=float(ds.mean()), mixup_t=float(ds.mean() / se),
               corr_9seed=float(pair_corr(MY_SEEDS + B_SEEDS)[0]))
    (ROOT / "runs" / "cross_machine.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n[写出] runs/cross_machine.json")


if __name__ == "__main__":
    main()
