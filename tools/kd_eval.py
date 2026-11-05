"""kd_eval.py — 蒸馏学生在 valid 上的单模分与「值不值得进池」判决

读的都是 `runs/.cache_valid_pred/*_valid_fp16.npz`（唯一通路缓存，图级概率），
所以这里算出来的数可以直接和 `16-线上实验登记表.md` 里的本地分对照。

判据（写死，避免事后调标准）
--------------------------
* 单模 ≥ 0.8075（= 当前最好单模 v72）→ 有资格进池，继续看融合
* 单模 < 0.8075 但融合 > 0.8134 + 0.0037 → 也值得考虑（缺口对齐 0.78 线）
* 否则判「不进池」

为什么门槛定在「不低于最好单模」而不是「不低于融合」：
单模永远打不过融合，要求学生超过 0.8134 是不合理的目标；
蒸馏真正要证明的是「把融合红利压进单模」，只要单模接近/超过现有最好单模即为成功。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"

# #17 现行配置：v7@320 + v72@320 + v31(384训)@512
MEMBERS = {
    "v7": "v7_cnxT_320_light_valid_fp16.npz",
    "v72": "v72_cnxT_320_ema_auc_s33_valid_fp16.npz",
    "v31_512": "fixres_v31_512_valid_fp16.npz",
}
BASELINE = ["v7", "v72", "v31_512"]
TARGET_LO = 0.8075      # 当前最好单模（v72）
TARGET_FUSE = 0.8134    # 当前融合（#17）


def load(name):
    p = CACHE / name
    if not p.exists():
        raise SystemExit(f"缺缓存 {p}，先跑 tools/cache_valid_pred.py")
    z = np.load(p)
    return z["p"].astype(np.float64), z["y"].astype(np.float64), z["sid"]


def study_score(p, y, sid):
    ys, ps = aggregate_study(y, p, list(sid))
    auc, _ = macro_auc(ys, ps)
    return float(auc), ys, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="v90_kd448_s44_valid_fp16.npz")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="额外的 npz 文件名（可选），用于一次性比多个学生")
    args = ap.parse_args()

    pool = dict(MEMBERS)
    for e in args.extra:
        pool[Path(e).stem.replace("_valid_fp16", "")] = e
    pool["KD学生"] = args.student

    P, Y, SID = {}, None, None
    for k, f in pool.items():
        p, y, sid = load(f)
        if Y is None:
            Y, SID = y, sid
        else:
            if y.shape != Y.shape or not np.array_equal(y, Y):
                raise SystemExit(f"{k} 的标签/形状与其他缓存不一致")
            if not np.array_equal(sid, SID):
                raise SystemExit(f"{k} 的 Study 顺序与其他缓存不一致")
        P[k] = p

    # ---- 单模 ----
    solo = {}
    for k in pool:
        auc, _, _ = study_score(P[k], Y, SID)
        solo[k] = auc
    top = max(solo.values())
    print("=== 单模（859 Study, macro-AUC）===")
    for k, auc in solo.items():
        print(f"  {k:<10} {auc:.6f}{' ★最高' if auc == top else ''}")

    base_auc, ys, ps = study_score(np.mean([P[k] for k in BASELINE], 0), Y, SID)
    print(f"\n=== 基线 #17（{' + '.join(BASELINE)}）===  {base_auc:.6f}"
          f"  （登记表 0.8134，差 {base_auc-0.8134:+.4f}）")

    # ---- 组合 ----
    combos = {
        "四成员等权（三成员+学生）": BASELINE + ["KD学生"],
        "学生替 v7（去掉 view 选点那份）": ["KD学生", "v72", "v31_512"],
        "学生替 v72": ["v7", "KD学生", "v31_512"],
        "学生替 v31_512": ["v7", "v72", "KD学生"],
        "学生 + v72（两成员）": ["KD学生", "v72"],
    }
    print("\n=== 组合 ===")
    rows = []
    for name, ks in combos.items():
        auc, _, _ = study_score(np.mean([P[k] for k in ks], 0), Y, SID)
        rows.append((name, auc, auc - base_auc))
        print(f"  {auc:.6f}  (Δ{auc-base_auc:+.4f})  {name}")

    # ---- 判决 ----
    s = solo["KD学生"]
    best_combo = max(rows, key=lambda r: r[1])
    print("\n=== 判决 ===")
    print(f"  学生单模 {s:.4f}  vs 门槛 {TARGET_LO:.4f} → "
          f"{'过' if s >= TARGET_LO else '未过'}")
    print(f"  最好组合 {best_combo[1]:.4f}（Δ{best_combo[2]:+.4f}）  {best_combo[0]}")
    if s >= TARGET_LO and best_combo[2] > 0:
        print("  ⇒ ★ 进池：可作为候选成员，下一步做留出法成员搜索 + 线上验证")
    elif best_combo[2] >= 0.0037:
        print("  ⇒ ★ 单模未过门槛，但融合增益够 0.78 缺口，值得单独送一发")
    else:
        print("  ⇒ 不进池：蒸馏未兑现，维持 #17 配置")


if __name__ == "__main__":
    main()
