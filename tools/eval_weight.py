"""融合权重扫描：全局权重 + 逐类权重（零训练成本，CPU 秒级）。

背景：一直用两模型等权平均，但 B0 与 ConvNeXt 在不同类别上强弱不同
（逐类 AUC 差异最大到 0.05），等权可能不是最优。AUC 只看排序，
所以改权重是唯一不改模型就能改变排序的旋钮。

口径：study（官方 Study 级 macro-AUC）+ study_view（分布对齐，预估线上用）。
逐类权重会过拟合 valid，单独标注，不作为直接交付依据。

用法：python tools/eval_weight.py --a v2_b0_320_reg --b v7_cnxT_320_light
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from metrics import aggregate_study, macro_auc  # noqa: E402
from eval_pool import view_dist, stratified  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"
CLASSES = ["纵隔心影增大", "气胸", "肺实变", "肺炎", "肺水肿",
           "心影扩大", "肺不张", "肺部阴影", "胸腔积液", "无异常"]


def load(tag):
    z = np.load(CACHE / f"{tag}_valid_fp16.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--data-root", default="data/raw/cxr_first")
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    y, sid, vp_img = A["y"], A["sid"], A["vp"]
    vp_stu = pd.DataFrame({"sid": sid, "vp": vp_img}).groupby("sid", sort=False) \
        .vp.agg(lambda x: x.value_counts().idxmax()).to_numpy()
    tgt = view_dist(args.data_root, "test", "study")

    def score(p):
        ys, ps = aggregate_study(y, p, sid)
        s, _ = macro_auc(ys, ps)
        return s, stratified(ys, ps, vp_stu, tgt)

    print(f"A={args.a}  B={args.b}\n")
    print(" w(A)   study   study_view")
    best = (None, -1)
    for w in np.arange(0, 1.01, 0.1):
        s, sv = score(w * A["p"] + (1 - w) * B["p"])
        if sv > best[1]:
            best = (w, sv)
        print(f" {w:.1f}   {s:.4f}   {sv:.4f}")
    print(f"\n全局最优 w(A)={best[0]:.1f}  study_view={best[1]:.4f}")

    # 逐类：每类单独找最优 w（这是过拟合上限，不是可交付方案）
    pa, pb = A["p"], B["p"]
    ys = aggregate_study(y, pa, sid)[0]
    per = []
    for k in range(10):
        best_k, col = (0.5, -1), []
        for w in np.arange(0, 1.01, 0.1):
            ys2, ps2 = aggregate_study(y, w * pa + (1 - w) * pb, sid)
            m = stratified(ys2, ps2, vp_stu, tgt)
            col.append(m)
        # 直接在该类上选 w：用该类分层加权 AUC
        from sklearn.metrics import roc_auc_score
        wts = np.array([tgt.get(v, 0.0) for v in vp_stu])
        bestw, besta = 0.5, -1
        for w in np.arange(0, 1.01, 0.05):
            _, ps2 = aggregate_study(y, w * pa + (1 - w) * pb, sid)
            a = roc_auc_score(ys2[:, k], ps2[:, k], sample_weight=wts)
            if a > besta:
                bestw, besta = w, a
        a50 = roc_auc_score(ys2[:, k], aggregate_study(y, .5*pa+.5*pb, sid)[1][:, k],
                            sample_weight=wts)
        per.append((CLASSES[k], bestw, besta, a50))
    print("\n逐类最优权重（仅在 valid 上搜，属过拟合上限，供看不供抄）")
    tot_gain = 0.0
    for name, w, a, a50 in per:
        tot_gain += a - a50
        print(f"  {name:6s} w(A)={w:.2f}  该类AUC {a50:.4f}→{a:.4f}  {a-a50:+.4f}")
    print(f"  若逐类都采用最优 w，macro 约提升 {tot_gain/10:+.4f}")


if __name__ == "__main__":
    main()
