"""全成员两两/三三枚举：在**已有 valid 缓存**上找最强的 2 前向 / 3 前向组合（零 GPU）。

为什么值得枚举
--------------
提交的硬约束是官方 T4 上 100ms/张。现行双模实测 61ms（P95 72.7），
第三个成员大致 +12~18ms → 仍在限内。所以"能装进延迟预算的成员数"是 2~3，
而我们手上有 13 个已缓存的成员。两两之和 / 三三之和能不能超过现役
`v7 + v31_auc` 的 0.8106，是个纯算术问题，不该靠猜。

口径：一律用 `runs/.cache_valid_pred/*_valid_fp16.npz`（图级概率），
Study 级取同 Study 均值后再算逐类 AUC，macro 取十类平均——
与 `soup_scan.py`、`v31_fusion.json` 同口径（已用 v7 / v31 单模
0.8043 / 0.8043 复算对齐过）。

用法：python tools/pair_enum.py [--top 15] [--max-members 3]
"""
import argparse
import glob
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from soup_scan import study_auc  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"

# 排除：soup 权重（已判死）、fuse_ 系列（本身是组合）、fixres（另属外推实验）
# ref_ / FIX_ 也是"别人算好的融合结果"，混进成员表会让"3 前向"实际是 4 个模型
SKIP_PREFIX = ("soup", "fuse_", "fixres_", "ref_", "FIX_")


def load_all():
    out = {}
    for f in sorted(glob.glob(str(CACHE / "*_valid_fp16.npz"))):
        tag = os.path.basename(f).replace("_valid_fp16.npz", "")
        if tag.startswith(SKIP_PREFIX) or "+" in tag:
            continue
        if not (ROOT / "runs" / tag / "meta.json").is_file():
            continue   # 不是一次真实训练产物，不能当成员
        d = np.load(f, allow_pickle=True)
        out[tag] = (d["p"].astype(np.float32), d["y"], d["sid"])
    return out


_AGG = {}


def _prep(sid, y):
    """把 Study 聚合预先做成一个 (n_study, n_img) 的指示矩阵，避免每次组合重算。

    第一版直接在组合循环里对每个 Study 走 python 循环（859 Study × 10 类 × 286 组合
    = 240 万次切片），三分钟就被 SIGTERM 掉了。这里改成 `Ind @ p` 一次矩阵乘。
    """
    u, inv = np.unique(sid, return_inverse=True)
    ind = np.zeros((len(u), len(sid)), np.float32)
    ind[inv, np.arange(len(sid))] = 1.0
    cnt = ind.sum(1, keepdims=True)
    ind /= cnt
    uy = np.zeros((len(u), y.shape[1]), np.float32)
    np.maximum.at(uy, inv, y.astype(np.float32))
    ok = (uy.min(0) < uy.max(0))
    return ind, uy, ok


def macro_of(p, y, sid):
    """Study 级 macro-AUC（与 study_auc 同口径，但直接吃数组省 IO）。"""
    from sklearn.metrics import roc_auc_score
    key = id(sid)
    if key not in _AGG:
        _AGG[key] = _prep(sid, y)
    ind, uy, ok = _AGG[key]
    ps = ind @ p                       # (n_study, 10)
    vals = [roc_auc_score(uy[:, c], ps[:, c]) for c in range(p.shape[1]) if ok[c]]
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--max-members", type=int, default=3)
    a = ap.parse_args()

    mem = load_all()
    tags = list(mem)
    ref_y, ref_sid = mem[tags[0]][1], mem[tags[0]][2]
    for t in tags:  # 对齐硬校验：行序错了所有组合都会假高分/假低分
        assert np.array_equal(mem[t][1], ref_y) and np.array_equal(mem[t][2], ref_sid), \
            f"{t} 与 {tags[0]} 行序不一致，禁止比较"

    print(f"[成员] {len(tags)} 个，行数 {len(ref_y)}，Study {len(np.unique(ref_sid))}")
    solo = {t: macro_of(mem[t][0], ref_y, ref_sid) for t in tags}
    for t, v in sorted(solo.items(), key=lambda x: -x[1]):
        print(f"  {t:<26}{v:.4f}")
    best_solo = max(solo.values())

    combos = []
    for k in range(2, a.max_members + 1):
        for c in itertools.combinations(tags, k):
            p = sum(mem[t][0] for t in c) / k
            combos.append((macro_of(p, ref_y, ref_sid), c))
        print(f"[枚举] 已算完 {k} 成员组合")

    combos.sort(reverse=True)
    print("\n" + "=" * 78)
    print(f"{'#':>2} {'macro':>8} {'Δ vs 单模':>10}  组合")
    for i, (v, c) in enumerate(combos[: a.top], 1):
        print(f"{i:>2} {v:8.4f} {v - best_solo:+10.4f}  {' + '.join(c)}")

    best2 = max((v, c) for v, c in combos if len(c) == 2)
    best3 = max(((v, c) for v, c in combos if len(c) == 3), default=(float("nan"), ()))
    print(f"\n最强 2 前向：{best2[0]:.4f}   {' + '.join(best2[1])}")
    if best3[1]:
        print(f"最强 3 前向：{best3[0]:.4f}   {' + '.join(best3[1])}"
              f"   （Δ vs 2 前向 {best3[0] - best2[0]:+.4f}）")
    print(f"现役 #12（v7 + v31_auc）= 0.8106 作对照")

    json.dump({"solo": solo, "top": [{"macro": v, "members": list(c)}
                                     for v, c in combos[:50]]},
              open(ROOT / "runs/pair_enum.json", "w"), ensure_ascii=False, indent=1)
    print(f"\n写出 runs/pair_enum.json")
    print("⚠️ 组合数是 78/286 量级，挑最高必然吃到选择偏差。"
          "valid 只有 859 Study（患者级 sd 0.019），所以**上尾高估**约 0.003~0.005。"
          "判读要看'是不是同一族反复上榜'，不要只看第一名。")


if __name__ == "__main__":
    main()
