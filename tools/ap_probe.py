"""AP 体位短板溯源探针（零 GPU，只用已有 valid 预测缓存）

要回答的问题
------------
`36` 号已经确认：AP 是全项目最弱体位，10 类无一例外平均低 0.11。
但"为什么低"决定了要不要花算力去治它，有三种互斥的解释：

  H1 样本量不足     —— AP 的 study/正例太少，模型没学够
  H2 病人群混杂     —— 拍 AP 的多是卧床/重症病人，本身就病更重、影像更差
  H3 几何或信息本身 —— AP 投照下纵隔/膈肌/心影的投影关系不同，部分征象物理上不可见

判据（本脚本按此顺序逐条检验，任一成立即可排除对应假设）
  T1 样本量计数         AP 的 study 数与正例数是否真的更少（H1 的必要条件）
  T2 等样本量重采样     把样本多的一组降到另一组的规模，200 次；若差距仍在 → 不是样本量
  T3 阳性率对比         AP 组逐类 prevalence；若普遍更高 → H2 成立
  T4 全类均匀性         Δ=AP−PA 的符号与离散度；10/10 同号且量级接近 → H3
  T5 大类/小类分层      按全库正例数分大/小类，看 Δ 是否只砸在正例少的类上
  T6 图级 vs Study 级    valid 有 44.6% 的 Study 含多体位，Study 级聚合会稀释体位差异，
                        必须用图级（每张图自己的 ViewPosition）复算一遍

另外两项直接读数
  T7 预测分布           AP/PA 的预测均值与离散度：是"排序变差"还是"整体偏移"
  T8 既有干预对照        v19(view_cond 条件化) 在 AP 内部是否真的更好

口径声明
--------
· 全部只用 valid 集，不碰 test 集，不涉及任何参数拟合 → 规则第 5 条合规。
· 本脚本只做诊断，不改变任何候选方案，不产生选优依据。
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))

from data import CLASS_NAMES, study_views  # noqa: E402
from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = os.path.join(ROOT, "runs", ".cache_valid_pred")
RNG = np.random.default_rng(20261101)

# 参与诊断的模型：三个主力 + 两个对照（v19 体位条件化，v25b 320+EMA）
MODELS = {
    "v7_cnxT_320_light": "320 基线（#03 成员）",
    "v10_cnxT_384_ema": "384+EMA（#03 成员）",
    "v24_cnxT_384": "384 无 EMA（#11）",
    "v25b_320_ema": "320+EMA",
    "v19_cnxT_320_viewcond": "体位条件化 FiLM",
}


def load(tag):
    """→ dict(y, p, sid, vp) 图级；缺失/坏缓存返回 None"""
    path = os.path.join(CACHE, f"{tag}_valid_fp16.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    if not {"p", "y", "sid", "vp"} <= set(z.keys()):
        return None
    return {k: z[k] for k in ("p", "y", "sid", "vp")}


def study_pack(d, sample_idx=None):
    """图级 → Study 级（mean 聚合 + 主导体位）

    sample_idx: 只取部分图（图级分析时按体位筛选后传入）
    返回 y, p, sid, vname
    """
    y, p = d["y"], d["p"].astype(np.float64)
    sid, vp = d["sid"], d["vp"]
    if sample_idx is not None:
        y, p, sid, vp = y[sample_idx], p[sample_idx], sid[sample_idx], vp[sample_idx]
    view = study_views(sid, vp)
    ys, ps = aggregate_study(y, p, sid)
    # aggregate_study 的 groupby 保持首次出现顺序
    order = list(dict.fromkeys(sid))
    assert len(order) == len(ys), f"Study 顺序长度不符 {len(order)} vs {len(ys)}"
    vname = np.array([view.get(s, "NA") for s in order])
    return ys, ps, np.array(order), vname


def per_class_auc(y, p):
    """逐类 AUC；某类全 0/全 1 → None（与 metrics.macro_auc 同规则）"""
    out = []
    for k in range(y.shape[1]):
        yt = y[:, k]
        out.append(None if yt.min() == yt.max() else float(roc_auc_score(yt, p[:, k])))
    return out


def counts(y):
    """逐类 (正例, 负例)"""
    return [(int(y[:, k].sum()), int(len(y) - y[:, k].sum())) for k in range(y.shape[1])]


def downsample_paired(y_hi, p_hi, y_lo, n_rep=200):
    """把 hi 组降到 lo 组的 (正例数, 负例数) 规模，重采 n_rep 次

    回答："样本少"能不能解释差距。若降采样后仍显著更高 → 不能。
    返回 {k: (mean, p05, p95, n_pos, n_neg)}，跳过正例<2 或负例<2 的类。
    """
    tgt = counts(y_lo)
    out = {}
    for k in range(y_hi.shape[1]):
        npos, nneg = tgt[k]
        hp = np.where(y_hi[:, k] > 0.5)[0]
        hn = np.where(y_hi[:, k] <= 0.5)[0]
        if npos < 2 or nneg < 2 or len(hp) < 2 or len(hn) < 2:
            out[k] = None
            continue
        aucs = []
        for _ in range(n_rep):
            sp = RNG.choice(hp, npos, replace=False) if len(hp) >= npos else np.r_[hp, RNG.choice(hp, npos - len(hp))]
            sn = RNG.choice(hn, nneg, replace=False) if len(hn) >= nneg else np.r_[hn, RNG.choice(hn, nneg - len(hn))]
            idx = np.r_[sp, sn]
            try:
                aucs.append(roc_auc_score(y_hi[idx, k], p_hi[idx, k]))
            except ValueError:
                pass
        out[k] = (float(np.mean(aucs)), float(np.percentile(aucs, 5)),
                  float(np.percentile(aucs, 95)), npos, nneg) if aucs else None
    return out


def main():
    print("=" * 78)
    print("AP 体位短板溯源（零 GPU，仅 valid，不拟合任何参数）")
    print("=" * 78)

    data = {}
    for tag in MODELS:
        d = load(tag)
        if d is None:
            print(f"[跳过] {tag}: 缓存缺失或字段不全")
            continue
        data[tag] = d
    assert data, "没有任何可用缓存"
    base = next(iter(data))
    ref_sid = set(data[base]["sid"].tolist())

    res = {"models": list(data), "note": "零GPU诊断，仅用 valid"}

    # ---------- 分组规模（图级 + Study 级）----------
    print("\n【T1】样本量：AP 到底是不是「样本少」？")
    print("-" * 78)
    d0 = data[base]
    view_map = study_views(d0["sid"], d0["vp"])
    st_view = np.array([view_map[s] for s in dict.fromkeys(d0["sid"].tolist())])
    img_view = np.array(["AP" if v == 1 else "PA" if v == 2 else "LATERAL" if v == 3
                         else "LL" if v == 4 else "NA" for v in d0["vp"]])
    print(f"  图级 (n={len(img_view)}):   " + "  ".join(
        f"{v}={int((img_view == v).sum()):>4}" for v in ["AP", "PA", "LATERAL", "LL", "NA"]))
    print(f"  Study 级 (n={len(st_view)}): " + "  ".join(
        f"{v}={int((st_view == v).sum()):>4}" for v in ["AP", "PA", "LATERAL", "LL", "NA"]))
    res["counts_img"] = {v: int((img_view == v).sum()) for v in ["AP", "PA", "LATERAL", "LL", "NA"]}
    res["counts_study"] = {v: int((st_view == v).sum()) for v in ["AP", "PA", "LATERAL", "LL", "NA"]}

    # ---------- 训练集 vs valid 的体位构成 ----------
    print("\n  训练/valid 体位构成（看模型是不是在 AP 上训练不足）：")
    import pandas as pd
    try:
        for split in ["train", "valid", "test"]:
            f = os.path.join(ROOT, "data", "raw", "cxr_first", f"{split}.csv")
            df = pd.read_csv(f)
            g = df.groupby("Study_id").ViewPosition.agg(list).map(
                lambda vs: __import__("data").dominant_view(vs))
            vc = g.value_counts(normalize=True)
            print(f"    {split:6} study={len(g):>5}  " +
                  "  ".join(f"{v}={vc.get(v, 0) * 100:>5.1f}%" for v in ["AP", "PA", "LATERAL", "LL", "NA"]))
            res.setdefault("split_view_share", {})[split] = {
                v: round(float(vc.get(v, 0)), 4) for v in ["AP", "PA", "LATERAL", "LL", "NA"]}
    except Exception as e:  # noqa: BLE001
        print(f"    [warn] 读取 split csv 失败: {e}")

    # ---------- 逐模型：图级 AP vs PA ----------
    print("\n【T6】图级分组（每张图用自身的 ViewPosition；不受多体位 Study 稀释）")
    print("-" * 78)
    model_tables = {}
    for tag, d in data.items():
        m_ap = img_view == "AP"
        m_pa = img_view == "PA"
        y_ap, p_ap, _, _ = study_pack(d, np.where(m_ap)[0])
        y_pa, p_pa, _, _ = study_pack(d, np.where(m_pa)[0])
        a_ap, a_pa = per_class_auc(y_ap, p_ap), per_class_auc(y_pa, p_pa)
        model_tables[tag] = {"ap": (y_ap, p_ap, a_ap), "pa": (y_pa, p_pa, a_pa)}

    print(f"\n  图级 AUC：{list(model_tables)[0]} 为例")
    tag0 = list(model_tables)[0]
    y_ap, p_ap, a_ap = model_tables[tag0]["ap"]
    y_pa, p_pa, a_pa = model_tables[tag0]["pa"]
    print(f"  {'类别':<16}{'AP auc':>8}{'n+/n-':>11}{'PA auc':>8}{'n+/n-':>11}{'Δ':>9}")
    deltas = []
    for k, name in enumerate(CLASS_NAMES):
        ca, cp = counts(y_ap)[k], counts(y_pa)[k]
        if a_ap[k] is None or a_pa[k] is None:
            print(f"  {name:<16}{'—':>8}{'':>11}{'—':>8}{'':>11}{'—':>9}")
            continue
        dlt = a_ap[k] - a_pa[k]
        deltas.append(dlt)
        print(f"  {name:<16}{a_ap[k]:>8.4f}{ca[0]:>5}/{ca[1]:<5}{a_pa[k]:>8.4f}"
              f"{cp[0]:>5}/{cp[1]:<5}{dlt:>+9.4f}")
    ma_ap, ma_pa = macro_auc(y_ap, p_ap)[0], macro_auc(y_pa, p_pa)[0]
    print(f"  {'MACRO':<16}{ma_ap:>8.4f}{len(y_ap):>5}{'':<5}{ma_pa:>8.4f}{len(y_pa):>5}{'':<5}"
          f"{ma_ap - ma_pa:>+9.4f}")
    deltas = np.array(deltas)
    print(f"\n  Δ 统计：mean={deltas.mean():+.4f}  median={np.median(deltas):+.4f}  "
          f"sd={deltas.std(ddof=1):.4f}  同号 {int((deltas < 0).sum())}/{len(deltas)} 为负")
    res["img_level"] = {tag: {
        "ap_macro": float(macro_auc(t["ap"][0], t["ap"][1])[0]),
        "pa_macro": float(macro_auc(t["pa"][0], t["pa"][1])[0]),
        "ap_n": int(len(t["ap"][0])), "pa_n": int(len(t["pa"][0])),
        "per_class_ap": t["ap"][2], "per_class_pa": t["pa"][2],
    } for tag, t in model_tables.items()}

    # ---------- T2 等样本量重采样 ----------
    print("\n【T2】等样本量重采样：把样本多的一组降到另一组规模（200 次）")
    print("-" * 78)
    y_ap, p_ap, a_ap = model_tables[tag0]["ap"]
    y_pa, p_pa, a_pa = model_tables[tag0]["pa"]
    ap_big = len(y_ap) >= len(y_pa)
    if ap_big:
        print(f"  AP(n={len(y_ap)}) 更大 → 把 AP 降到 PA(n={len(y_pa)}) 的逐类正负例规模")
        ds = downsample_paired(y_ap, p_ap, y_pa)
        print(f"  {'类别':<16}{'AP 全':>8}{'AP 降采均值':>11}{'[p5,p95]':>18}{'PA 全':>8}")
        still_lower = 0
        tot = 0
        for k, name in enumerate(CLASS_NAMES):
            if a_ap[k] is None or a_pa[k] is None or ds[k] is None:
                continue
            m, lo, hi, _, _ = ds[k]
            tot += 1
            still_lower += int(m < a_pa[k])
            print(f"  {name:<16}{a_ap[k]:>8.4f}{m:>11.4f}  [{lo:.4f},{hi:.4f}]{a_pa[k]:>8.4f}")
        print(f"  → 降采样后 AP 仍低于 PA 的类：{still_lower}/{tot}")
        res["downsample"] = {"direction": "AP→PA规模", "still_lower": still_lower, "total": tot}
    else:
        print(f"  PA(n={len(y_pa)}) 更大 → 把 PA 降到 AP(n={len(y_ap)}) 的逐类正负例规模")
        ds = downsample_paired(y_pa, p_pa, y_ap)
        print(f"  {'类别':<16}{'PA 全':>8}{'PA 降采均值':>11}{'[p5,p95]':>18}{'AP 全':>8}")
        still_higher = 0
        tot = 0
        for k, name in enumerate(CLASS_NAMES):
            if a_ap[k] is None or a_pa[k] is None or ds[k] is None:
                continue
            m, lo, hi, _, _ = ds[k]
            tot += 1
            still_higher += int(m > a_ap[k])
            print(f"  {name:<16}{a_pa[k]:>8.4f}{m:>11.4f}  [{lo:.4f},{hi:.4f}]{a_ap[k]:>8.4f}")
        print(f"  → 降采样后 PA 仍高于 AP 的类：{still_higher}/{tot}")
        res["downsample"] = {"direction": "PA→AP规模", "still_higher": still_higher, "total": tot}

    # ---------- T3 阳性率 ----------
    print("\n【T3】阳性率：AP 组的病人是不是「病更重」？")
    print("-" * 78)
    ca_all, cp_all = counts(y_ap), counts(y_pa)
    print(f"  {'类别':<16}{'AP 阳性率':>10}{'PA 阳性率':>10}{'差':>9}")
    prev_gap = []
    for k, name in enumerate(CLASS_NAMES):
        ra = ca_all[k][0] / max(len(y_ap), 1)
        rp = cp_all[k][0] / max(len(y_pa), 1)
        prev_gap.append(ra - rp)
        flag = " ←" if abs(ra - rp) > 0.05 else ""
        print(f"  {name:<16}{ra * 100:>9.1f}%{rp * 100:>9.1f}%{(ra - rp) * 100:>+8.1f}pp{flag}")
    print(f"  平均 |Δprevalence| = {np.mean(np.abs(prev_gap)) * 100:.1f}pp")
    res["prevalence"] = {"ap": [c[0] / len(y_ap) for c in ca_all],
                         "pa": [c[0] / len(y_pa) for c in cp_all]}

    # ---------- T5 大类/小类 ----------
    print("\n【T5】大类/小类分层（按全库 AP+PA 合计正例数）")
    print("-" * 78)
    tot_pos = [ca_all[k][0] + cp_all[k][0] for k in range(10)]
    big = [k for k in range(10) if tot_pos[k] >= 100]
    small = [k for k in range(10) if tot_pos[k] < 100]
    for nm, grp in [("大类 (n+>=100)", big), ("小类 (n+<100)", small)]:
        dsub = [deltas[[i for i in range(10) if i in grp and i < len(deltas)][0]] if False else
                a_ap[k] - a_pa[k] for k in grp if a_ap[k] is not None and a_pa[k] is not None]
        if dsub:
            print(f"  {nm:<16} {len(dsub)} 类  mean Δ={np.mean(dsub):+.4f}  sd={np.std(dsub, ddof=1):.4f}")
    print("  各类正例数: " + "  ".join(f"{CLASS_NAMES[k]}={tot_pos[k]}" for k in range(10)))

    # ---------- T7 预测分布 ----------
    print("\n【T7】预测分布：AP 是「排序变差」还是「整体偏移」？")
    print("-" * 78)
    print(f"  {'':<16}{'AP mean':>10}{'AP sd':>8}{'PA mean':>10}{'PA sd':>8}")
    print(f"  {'全体概率':<14}{p_ap.mean():>10.4f}{p_ap.std():>8.4f}{p_pa.mean():>10.4f}{p_pa.std():>8.4f}")
    print(f"  {'按类均值范围':<12}" + f"  AP[{p_ap.mean(0).min():.3f},{p_ap.mean(0).max():.3f}]"
          f"  PA[{p_pa.mean(0).min():.3f},{p_pa.mean(0).max():.3f}]")
    res["pred_dist"] = {"ap_mean": float(p_ap.mean()), "ap_sd": float(p_ap.std()),
                        "pa_mean": float(p_pa.mean()), "pa_sd": float(p_pa.std())}

    # ---------- T8 既有干预：v19 条件化在 AP 上是否更好 ----------
    print("\n【T8】既有干预对照：体位条件化(v19) 在 AP 内部有没有更好？")
    print("-" * 78)
    if "v19_cnxT_320_viewcond" in model_tables and "v7_cnxT_320_light" in model_tables:
        ya, pa_, aa = model_tables["v7_cnxT_320_light"]["ap"]
        yb, pb_, ab = model_tables["v19_cnxT_320_viewcond"]["ap"]
        print(f"  图级 AP 内 macro: v7={macro_auc(ya, pa_)[0]:.4f}  "
              f"v19(view_cond)={macro_auc(yb, pb_)[0]:.4f}  "
              f"Δ={macro_auc(yb, pb_)[0] - macro_auc(ya, pa_)[0]:+.4f}")
        print(f"  图级 PA 内 macro: v7={macro_auc(*model_tables['v7_cnxT_320_light']['pa'][:2])[0]:.4f}  "
              f"v19={macro_auc(*model_tables['v19_cnxT_320_viewcond']['pa'][:2])[0]:.4f}")
    print("\n  （注：v19 的 best_ep 是按 view 口径选的，属历史违规，只作机制参考不作选优依据）")

    # ---------- 各模型 AP−PA 差距稳定性 ----------
    print("\n【稳健性】各模型的图级 AP−PA（macro）")
    print("-" * 78)
    for tag in model_tables:
        a = res["img_level"][tag]
        print(f"  {tag:<26} AP={a['ap_macro']:.4f}(n={a['ap_n']})  "
              f"PA={a['pa_macro']:.4f}(n={a['pa_n']})  Δ={a['ap_macro'] - a['pa_macro']:+.4f}")

    out = os.path.join(ROOT, "runs", "ap_probe.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=lambda o: None)
    print(f"\n[写出] {out}")


if __name__ == "__main__":
    main()
