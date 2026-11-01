"""测量精度：单点分数有多不确定，配对比较能救回多少（零 GPU）

为什么需要这个工具
------------------
全项目一直在用「线上 σ=0」当作"分数是准的"的证据，但那是**确定性**（同一 CSV
重复提交结果相同），不是**准确度**。真正决定"能不能分辨两个候选"的是：

  ① 单点分数的抽样误差（换一批患者分数会漂多少）
  ② 配对后残差（同一批患者上，两个相似模型的差有多不可靠）

而 valid 的 859 个 Study 只来自 **228 个患者**，Study 之间高度相关（同一个人、
同一批病、相邻随访）。忽略这个聚类会把不确定度低估近 2 倍，进而把"可分辨门槛"
定得过细——这正是过去把 0.002~0.003 的候选当成"有效应"的根源之一。

test 更极端：**1414 Study / 136 患者 = 10.4**，而 train 只有 1.67。

口径
----
· study 级 bootstrap      —— 假设 Study 独立（错误的、但被历史上用过）
· patient cluster bootstrap —— 按患者整块重采（正确口径）
· 设计效应 = Var(cluster)/Var(study)，有效样本量 = n / Var 比
· 配对 Δ 的 sd —— 同一 index 下两模型 AUC 之差的 bootstrap sd（误差抵消后）

⚠️ 只用 valid，不碰 test 标签，不拟合任何参数，规则第 5 条合规。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))

from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = os.path.join(ROOT, "runs", ".cache_valid_pred")
BASE = "v7_cnxT_320_light"
NREP = 600
SEED = 20261101


def load(tag):
    p = os.path.join(CACHE, f"{tag}_valid_fp16.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    ys, ps = aggregate_study(z["y"], z["p"].astype(np.float64), z["sid"])
    order = list(dict.fromkeys(z["sid"].tolist()))
    return ys, ps, order


def patient_index(order):
    df = pd.read_csv(os.path.join(ROOT, "data", "raw", "cxr_first", "valid.csv"))
    sid2p = df.drop_duplicates("Study_id").set_index("Study_id").Subject_id.to_dict()
    pat = np.array([sid2p.get(s, "NA") for s in order])
    upat, pidx = np.unique(pat, return_inverse=True)
    return upat, pidx


def main():
    y0, p0, order = load(BASE)
    upat, pidx = patient_index(order)
    byp = [np.where(pidx == k)[0] for k in range(len(upat))]
    base = macro_auc(y0, p0)[0]

    print("=" * 74)
    print("测量精度诊断（valid，患者级聚类）")
    print("=" * 74)
    print(f"Study={len(y0)}  Patient={len(upat)}  Study/Patient={len(y0) / len(upat):.2f}")
    print(f"每患者 Study 数分布: p50={np.median(np.bincount(pidx)):.0f}  "
          f"p90={np.percentile([len(b) for b in byp], 90):.0f}  "
          f"max={max(len(b) for b in byp)}")
    print(f"基线 macro AUC = {base:.4f}\n")

    rng = np.random.default_rng(SEED)
    idx_study = [rng.integers(0, len(y0), len(y0)) for _ in range(NREP)]
    idx_pat = [np.concatenate([byp[k] for k in rng.integers(0, len(upat), len(upat))])
               for _ in range(NREP)]

    def boot(idx_list, ya, pa):
        out = []
        for i in idx_list:
            v = macro_auc(ya[i], pa[i])[0]
            if v is not None:
                out.append(v)
        return np.array(out)

    a = boot(idx_study, y0, p0)
    b = boot(idx_pat, y0, p0)
    ratio = b.std() / a.std()
    print(f"{'口径':<26}{'sd':>9}{'95% CI 半宽':>13}")
    print(f"{'Study 级（错误口径）':<24}{a.std():>9.4f}{1.96 * a.std():>13.4f}")
    print(f"{'Patient cluster（正确）':<25}{b.std():>9.4f}{1.96 * b.std():>13.4f}")
    print(f"\n设计效应 = {ratio ** 2:.2f}x  有效样本量 ≈ {len(y0) / ratio ** 2:.0f} Study"
          f"（名义 {len(y0)}）")
    print(f"单点 95% 区间 = [{base - 1.96 * b.std():.4f}, {base + 1.96 * b.std():.4f}]")

    # ---- 配对比较能救回多少 ----
    pairs = [("v22_v7seed1", "纯种子 42→1"),
             ("v25b_320_ema", "320 加 EMA"),
             ("v10_cnxT_384_ema", "384 加 EMA"),
             ("v24_cnxT_384", "升到 384")]
    print("\n" + "=" * 74)
    print("配对能救回多少：同一批患者上，两个只差一个变量的模型")
    print("=" * 74)
    print(f"{'对照':<24}{'Δ 本地':>9}{'配对 Δ sd':>11}{'单点 sd':>9}{'2sd 门槛':>10}{'判定':>8}")
    res = []
    for tag, nm in pairs:
        got = load(tag)
        if got is None:
            continue
        y1, p1, _ = got
        d0 = macro_auc(y0, p0)[0] - macro_auc(y1, p1)[0]
        ds = []
        for i in idx_pat:
            x0, x1 = macro_auc(y0[i], p0[i])[0], macro_auc(y1[i], p1[i])[0]
            if x0 is not None and x1 is not None:
                ds.append(x0 - x1)
        ds = np.array(ds)
        thr = 2 * ds.std()
        verdict = "可分辨" if abs(d0) >= thr else "噪声内"
        print(f"{nm:<24}{d0:>+9.4f}{ds.std():>11.4f}{b.std():>10.4f}{thr:>10.4f}{verdict:>9}")
        res.append({"tag": tag, "name": nm, "delta": float(d0),
                    "paired_sd": float(ds.std()), "threshold_2sd": float(thr),
                    "resolvable": bool(abs(d0) >= thr)})

    print("\n读法：配对把不确定度压小 3~4 倍，但门槛仍落在 0.009~0.013；")
    print("      而已知所有候选的效应量是 0.002~0.003 —— 比门槛细 3~4 倍。")

    # ---- 三个 split 的患者密度（决定 test 的不确定度量级）----
    print("\n" + "=" * 74)
    print("三个 split 的患者密度（本项目此前从未看过这条轴）")
    print("=" * 74)
    print(f"{'split':<8}{'Study':>8}{'Patient':>9}{'Study/Patient':>15}{'单 Study 患者占比':>18}")
    dens = {}
    for s in ["train", "valid", "test"]:
        df = pd.read_csv(os.path.join(ROOT, "data", "raw", "cxr_first", f"{s}.csv"))
        g = df.groupby("Subject_id").Study_id.nunique()
        share1 = float((g == 1).mean())
        print(f"{s:<8}{df.Study_id.nunique():>8}{len(g):>9}"
              f"{df.Study_id.nunique() / len(g):>15.2f}{share1 * 100:>17.1f}%")
        dens[s] = {"study": int(df.Study_id.nunique()), "patient": int(len(g)),
                   "study_per_patient": round(df.Study_id.nunique() / len(g), 2),
                   "single_study_share": round(share1, 4)}
    print("\n→ test 的患者密度是 train 的 6.2 倍、valid 的 2.8 倍。")
    print("  valid 上的不确定性估计对 test 是**偏乐观**的（test 聚类更强）。")

    out = {"base_auc": float(base), "n_study": int(len(y0)), "n_patient": int(len(upat)),
           "single_point_sd_study": float(a.std()), "single_point_sd_patient": float(b.std()),
           "design_effect": float(ratio ** 2),
           "effective_n": float(len(y0) / ratio ** 2),
           "ci95_halfwidth": float(1.96 * b.std()),
           "pairs": res, "split_density": dens}
    with open(os.path.join(ROOT, "runs", "meas_precision.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n[写出] runs/meas_precision.json")


if __name__ == "__main__":
    main()
