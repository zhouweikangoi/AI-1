"""按新口径（门槛 + CI 不跨零）重读本地所有单变量实验结果。

为什么需要它：10-31 之前，所有"显著"只过了 bootstrap CI 一道闸
（`P(Δ>0)` 好看就当真），而那道闸只覆盖「valid 只有 859 Study」这一种误差，
不含重训练方差。今天三次误判全部由此而来。

本脚本对 cache 里每个配置与锚点 v7 配对，给出：
  Δ、配对 bootstrap CI、门槛判定（|Δ|≥0.0150 且 CI 不跨零）
并额外用 v7 的三个同配方不同 seed 版本（v22_seed1/2/3）实测「只换 seed」的离散度，
用来反查门槛 0.0150 是否定得合适。

零 GPU，读 runs/.cache_valid_pred/*.npz，约 1 分钟。
用法：python tools/reread_gate.py [--n 400] [--anchor v7_cnxT_320_light]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"
MACRO_SIGMA, MACRO_THRESH = 0.0053, 0.0150   # 31 号表，single 协议


def load(tag):
    z = np.load(CACHE / f"{tag}_valid_fp16.npz", allow_pickle=True)
    return z["p"].astype(np.float32), z["y"].astype(np.float32), z["sid"]


def gate(delta, lo, hi, thresh=MACRO_THRESH):
    if abs(delta) < thresh:
        return "噪声内"
    if lo > 0:
        return "可判：正向"
    if hi < 0:
        return "可判：负向"
    return "噪声内"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--anchor", default="v7_cnxT_320_light")
    ap.add_argument("--anchor-group", default="",
                    help="用多个同配方 npz 的均值作锚点（逗号分隔）。锚点噪声降 √k，门槛随之降到 2σ√(1+1/k)")
    args = ap.parse_args()

    tags = sorted(p.name.replace("_valid_fp16.npz", "") for p in CACHE.glob("*_valid_fp16.npz"))
    stud = {}
    for t in tags:
        p, y, sid = load(t)
        ys, ps = aggregate_study(y, p, sid)
        stud[t] = (ys, ps, np.array(list(dict.fromkeys(sid))))

    group = [g for g in args.anchor_group.split(",") if g]
    anchor_tags = group if group else [args.anchor]
    missing = [t for t in anchor_tags if t not in stud]
    assert not missing, f"锚点组里有未缓存的配置: {missing}"

    ya, pa_anchor, sid_ref = stud[anchor_tags[0]]
    for t, (ys, _, s) in stud.items():
        assert np.array_equal(ys, ya), f"{t} 标签与其他不一致"
        assert np.array_equal(s, sid_ref), f"{t} Study 顺序不一致"
    n_study = len(ya)

    # 锚点：单次 → 直接取；组 → 取预测均值（等价于 k 个模型的平均）
    if group:
        pa_anchor = np.mean([stud[t][1] for t in anchor_tags], axis=0)
    thr = 2 * MACRO_SIGMA * np.sqrt(1 + 1.0 / len(anchor_tags))
    anchor_name = ("均值(" + "+".join(x.replace("_cnxT_320_light", "").replace("_cnxT_384_ema", "")
                                      .replace("v22_v7seed", "seed") for x in anchor_tags) + ")")
    print(f"[锚点] {anchor_name}｜k={len(anchor_tags)}｜门槛 2σ√(1+1/k) = {thr:.4f}")

    df = pd.read_csv(ROOT / "data/raw/cxr_first/valid.csv", encoding="utf-8-sig", dtype=str)
    st2s = dict(zip(df.Study_id, df.Subject_id))
    subj = np.array([st2s[s] for s in sid_ref])
    uniq = np.unique(subj)

    # 患者级 cluster bootstrap，所有配置共用同一套重采样索引（公共随机数，比较更稳）
    grp = {s: np.where(subj == s)[0] for s in uniq}
    rng = np.random.default_rng(7)
    resamples = []
    for _ in range(args.n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        resamples.append(np.concatenate([grp[s] for s in pick]))

    base, mc = {}, {}
    for t, (ys, ps, _) in stud.items():
        base[t] = macro_auc(ys, ps)[0]
        vals = []
        for idx in resamples:
            v = macro_auc(ys[idx], ps[idx])[0]
            vals.append(v)
        mc[t] = np.array(vals)

    # 锚点口径：
    #   单次 —— 直接拿那一次当基准（有种子运气，系统性偏）
    #   组   —— 取"同配方 k 次独立训练的 AUC 均值"，即该配方的期望水平；
    #           点估计与 bootstrap 必须用同一口径，否则 Δ 和 CI 会错位。
    base_anchor = (float(np.mean([base[t] for t in anchor_tags])) if group
                   else base[anchor_tags[0]])
    mc_anchor = (np.mean([mc[t] for t in anchor_tags], axis=0) if group
                 else mc[anchor_tags[0]])

    print(f"[数据] {n_study} Study / {len(uniq)} 患者 ｜ 重采样 n={args.n} ｜ "
          f"锚点 {anchor_name} = {base_anchor:.6f}")
    print(f"[口径] single 协议：σ {MACRO_SIGMA:.4f}，门槛 {thr:.4f}"
          f"｜判定需 |Δ|≥门槛 且 CI 不跨零\n")

    rows = []
    for t in tags:
        if t in anchor_tags:
            continue
        d = base[t] - base_anchor
        dd = mc[t] - mc_anchor
        lo, hi = np.percentile(dd, [2.5, 97.5])
        rows.append((t, base[t], d, lo, hi, float((dd > 0).mean()), gate(d, lo, hi, thr)))
    rows.sort(key=lambda r: -r[2])

    print(f"{'配置':<26}{'AUC':>9}{'Δ vs 锚点':>11}{'95% CI':>22}{'P(Δ>0)':>8}  判定")
    for t, a, d, lo, hi, p, g in rows:
        flag = "★" if g != "噪声内" else " "
        print(f"{flag}{t:<25}{a:>9.6f}{d:>+11.6f}   [{lo:+.4f},{hi:+.4f}]{p:>8.1%}  {g}")

    # 只换 seed 的离散度：门槛是否定得合适，用这一组反查
    seeds = [t for t in tags if t.startswith("v22_v7seed")] + [args.anchor]
    if len(seeds) >= 3:
        print("\n[seed 带] 配方逐位相同、只有随机种子不同的一组：")
        vals = [base[t] for t in seeds]
        print("  " + "  ".join(f"{t.replace('v7_cnxT_320_light', 'v7(基准)')}={v:.4f}"
                               for t, v in zip(seeds, vals)))
        print(f"  极差 {max(vals)-min(vals):.4f} ｜ sd {np.std(vals, ddof=1):.4f}  "
              f"｜门槛 0.0150 应对应 {MACRO_SIGMA:.4f} 的单模 sd × 2√2 = {2*np.sqrt(2)*MACRO_SIGMA:.4f}")

    n_sig = sum(1 for r in rows if r[6] != "噪声内")
    print(f"\n[汇总] {len(rows)} 个配置里，按新口径可判的只有 {n_sig} 个；"
          f"其余 {len(rows)-n_sig} 个只能写「噪声内」，不能写「无效」。")

    out = ROOT / "runs" / "reread_gate.json"
    import json
    out.write_text(json.dumps(
        {"anchor": args.anchor, "base": base, "rows": [
            {"tag": t, "auc": a, "delta": d, "lo": lo, "hi": hi,
             "p_gt0": p, "gate": g} for t, a, d, lo, hi, p, g in rows]},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[落盘] {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
