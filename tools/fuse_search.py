"""在干净 valid 缓存上搜索融合权重 / 秩平均，找能超过 0.8117 的组合。

背景（2026-11-02 晚）
--------------------
· #14 线上 0.7749（新高），有效 gap −0.0368；要 0.79 需本地 0.8268，天花板 0.8115，差 +0.0153。
· 八条腿 + train+valid 全部判负；AdaBN 因 ConvNeXt 用 LayerNorm（0 个 BN）结构上不适用。
· 于是唯一还剩的、能在**无新训练**前提下挤出分的手段：**加权融合 / 秩平均**——
  `50` 号的 41 成员枚举全是**等权平均**，权重维度从未搜过。

口径
----
· 只用 `runs/.cache_valid_pred/*_valid_fp16.npz`（干净 valid，859 Study / 1422 图），零 GPU。
· 成员按 sid 对齐，逐 Study 取均值概率后再算 macro-AUC（与 predict.py 的聚合一致）。
· 自检：`path_B_320_448`（v7@320 + v31@448 等权）必须复现 0.8117，否则拒绝出结果。

用法
----
    python tools/fuse_search.py                # 全量搜索
    python tools/fuse_search.py --top 20
"""
import argparse
import hashlib
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs/.cache_valid_pred"
sys.path.insert(0, str(ROOT / "code"))
from metrics import macro_auc  # noqa: E402

# 成员 → 缓存名（缓存名里已含推理尺寸语义：fixres_X_448 = X@448）
MEMBERS = {
    "v7@320": "v7_cnxT_320_light",
    "v31@448": "fixres_v31_448",
    "v31@384": "v31_384ema_auc",
    "v31@320": "fixres_v31_320",
    "v31@512": "fixres_v31_512",
    "v40s11": "v40_384ema_s11",
    "v40s12": "v40_384ema_s12",
    "v40s21": "v40_384ema_s21",
    "v40s22": "v40_384ema_s22",
    "v10@384": "v10_cnxT_384_ema",
    "v24@384": "v24_cnxT_384",
    "v13@320": "v13_cnxT_320_in12k",
    "v25b@320": "v25b_320_ema",
    "v22s1": "v22_v7seed1",
    "v22s2": "v22_v7seed2",
    "cnxB@320": "v21_cnxB_320_clean",
}


# 衍生品前缀：这些缓存本身是「多成员融合/权重汤」的产物，当成员用会重复计数、污染搜索
DERIVED_PREFIX = ("fuse", "soup", "ref_", "path_", "ablate", "blend")

# 自动发现的成员先过一道单模门槛：低于这条线的成员在 `50` 的 41 成员枚举里贡献为负，
# 留着只把组合数放大一个数量级，并把搜索时间从 1 分钟拖到 5 分钟。
MIN_SOLO = 0.795


def _sig(p):
    """预测矩阵指纹：形状 + 内容 sha1（统一到 float32 逐位比较）"""
    a = np.ascontiguousarray(p, dtype=np.float32)
    return f"{a.shape}-{hashlib.sha1(a.tobytes()).hexdigest()}"


def discover_extra():
    """自动发现 MEMBERS 里没登记的单模型缓存（新训练出来的成员）。

    label 直接用缓存名（与 `predict.py --tag` 一致，人能对上）。不参与自检门。
    只认 run-tag 形态的缓存；`fuse_*` / `soup*` / `ref_*` / `path_*` 这类衍生品一律跳过。

    **内容去重**：跨机互备会让同一份预测以两个文件名同时存在（例：队长的
    `fixres_v31_448` 与队员B 的 `v31_384ema_auc@448`，逐位相同）。两个都进池等于
    自己和自己平均——权重 0.5/0.5 时看着像融合，其实什么也没加。所以按 `p` 数组的
    sha1 做一次内容去重，先到先得（手写 MEMBERS 优先）。
    """
    known = set(MEMBERS.values())
    seen = {}
    for name in known:
        d = load(name)
        if d is not None:
            seen[_sig(d[0])] = name
    extra, dup = {}, []
    for f in sorted(CACHE.glob("*_valid_fp16.npz")):
        name = f.name[: -len("_valid_fp16.npz")]
        if name in known:
            continue
        if any(name.startswith(p) for p in DERIVED_PREFIX):
            continue
        d = load(name)
        if d is None:
            continue
        s = _sig(d[0])
        if s in seen:
            dup.append(f"{name}(≡{seen[s]})")
            continue
        seen[s] = name
        extra[name] = name
    if dup:
        print(f"[去重] {len(dup)} 个与已有成员逐位相同的副本，已跳过（防自己和自己平均）：")
        for x in dup:
            print(f"        {x}")
    return extra


def load(name):
    f = CACHE / f"{name}_valid_fp16.npz"
    if not f.is_file():
        return None
    d = np.load(f, allow_pickle=True)
    return d["p"], d["y"], d["sid"]


def study_level(p, y, sid, order):
    idx = {s: i for i, s in enumerate(order)}
    ps = np.zeros((len(order), p.shape[1]), np.float64)
    ys = np.zeros((len(order), p.shape[1]), np.float64)
    cnt = np.zeros(len(order))
    for i, s in enumerate(sid):
        j = idx[s]
        ps[j] += p[i]
        ys[j] += y[i]
        cnt[j] += 1
    return ps / cnt[:, None], (ys / cnt[:, None]) > 0.5


def rank_avg(mat):
    """逐类做秩归一化（0~1）后平均 —— 对概率尺度/单调变形免疫"""
    out = np.empty_like(mat, dtype=np.float64)
    for k in range(mat.shape[1]):
        v = mat[:, k]
        r = np.argsort(np.argsort(v)).astype(np.float64)
        out[:, k] = r / max(len(v) - 1, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()

    # 自检：等权 path_B 必须复现 0.8117
    ref = load("path_B_320_448")
    if ref is None:
        raise SystemExit("!!! 缺 path_B_320_448 缓存，无法自检")
    order = list(dict.fromkeys(ref[2].tolist()))   # 图级 sid 有重复（一个 Study 多图），必须去重
    ps, ys = study_level(*ref, order)
    auc_ref, _ = macro_auc(ys, ps)
    print(f"[自检] path_B(v7@320+v31@448 等权) = {auc_ref:.4f}（应 ≈ 0.8117）")
    if abs(auc_ref - 0.8117) > 0.002:
        raise SystemExit("!!! 自检未过 —— 缓存口径变了，先查清楚再搜")

    P, Y = {}, None
    pool = dict(MEMBERS)
    extra = discover_extra()
    if extra:
        pool.update(extra)
        print(f"[自动发现] {len(extra)} 个未登记的单模型缓存：{' '.join(extra)}")
    for label, name in pool.items():
        d = load(name)
        if d is None:
            continue
        p, y, sid = d
        if list(dict.fromkeys(sid.tolist())) != order:
            print(f"  ! {label} sid 顺序不一致，跳过")
            continue
        s_p, s_y = study_level(p, y, sid, order)
        P[label] = s_p
        Y = s_y

    print(f"[成员] {len(P)} 个：{' '.join(P)}\n")
    print("=== 单成员 ===")
    singles = []
    for k, v in P.items():
        auc, _ = macro_auc(Y, v)
        singles.append((auc, k))
    if extra:
        solo = {k: a for a, k in singles}
        drop = [k for k in list(P) if k in extra and solo[k] < MIN_SOLO]
        if drop:
            for k in drop:
                P.pop(k)
            singles = [s for s in singles if s[1] not in drop]
            print(f"[门槛] 剔除 {len(drop)} 个弱单模（<{MIN_SOLO}）：{' '.join(drop)}")
            print(f"[成员] 搜索池 {len(P)} 个")
    for auc, k in sorted(singles, reverse=True)[:8]:
        print(f"  {k:<10} {auc:.4f}")

    results = []

    print("\n=== 两成员加权（步长 0.1）===")
    for ka, kb in itertools.combinations(P, 2):
        for w in np.arange(0.1, 1.0, 0.1):
            m = w * P[ka] + (1 - w) * P[kb]
            auc, _ = macro_auc(Y, m)
            results.append((auc, f"{w:.1f}*{ka} + {1-w:.1f}*{kb}"))
    for auc, desc in sorted(results, reverse=True)[:6]:
        print(f"  {auc:.4f}  {desc}")

    print("\n=== 三成员加权（步长 0.1，权重和=1）===")
    top2 = sorted(P, key=lambda k: -dict((s[1], s[0]) for s in singles)[k])[:8]
    tri = []
    for ka, kb, kc in itertools.combinations(top2, 3):
        for w1 in np.arange(0.1, 0.9, 0.1):
            for w2 in np.arange(0.1, 1.0 - w1, 0.1):
                w3 = 1 - w1 - w2
                if w3 < 0.05:
                    continue
                m = w1 * P[ka] + w2 * P[kb] + w3 * P[kc]
                auc, _ = macro_auc(Y, m)
                tri.append((auc, f"{w1:.1f}*{ka} + {w2:.1f}*{kb} + {w3:.1f}*{kc}"))
    for auc, desc in sorted(tri, reverse=True)[:6]:
        print(f"  {auc:.4f}  {desc}")

    print("\n=== 秩平均（等权，对尺度免疫）===")
    for ka, kb in itertools.combinations(P, 2):
        m = rank_avg(P[ka]) + rank_avg(P[kb])
        auc, _ = macro_auc(Y, m)
        results.append((auc, f"rank({ka},{kb})"))

    print("\n=== 总榜 ===")
    allres = sorted(results + tri, reverse=True)[:a.top]
    for auc, desc in allres:
        flag = " ★超天花板" if auc > 0.8117 else ""
        print(f"  {auc:.4f}  {desc}{flag}")


if __name__ == "__main__":
    main()
