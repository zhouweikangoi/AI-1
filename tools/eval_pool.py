"""融合池离线评估：任意模型组合 × 四种评价口径（不产生提交，只给决策依据）

输入是 runs/.cache_valid_pred/<tag>_valid_fp16.npz（图级概率缓存，含 p/y/sid/vp），
不需要 GPU，几秒钟跑完所有组合。

为什么要四种口径（2026-10-28 晚的教训）
--------------------------------------
官方评分是 **Study 级** macro-AUC（submission.csv 每行 = Study×类别），
所以「分布对齐」的目标分布也必须是 **Study 级** 体位构成，不是图级。
test 图级 AP 49.1% 但 Study 级 AP 62.6% —— 差 14 个点，因为 AP 多为单图床旁检查，
PA/LATERAL 常是一个 Study 里正面+侧面两张。上一轮把选优口径改成图级是改错了方向。

四种口径：
  image       图级 macro-AUC（未聚合，仅作参考）
  study       Study 级 macro-AUC（= 官方指标的计算方式）
  study_view  Study 级、按 test Study 级体位构成加权（选优/预估线上用这个）
  image_view  图级、按 test 图级体位构成加权（旧口径，保留作对照）

用法
----
  python tools/eval_pool.py                      # 全部单模型 + 两两 + 三模型
  python tools/eval_pool.py --tags v2_b0_320_reg v5_cnxT_320_ap
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from metrics import aggregate_study, macro_auc  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"


def view_dist(data_root, split="test", level="study"):
    """目标体位构成。level=study 用 Study 主导体位（data.dominant_view，全项目统一口径），
    level=image 用图级。"""
    from data import dominant_view

    df = pd.read_csv(Path(data_root) / f"{split}.csv", encoding="utf-8-sig", dtype=str)
    df["ViewPosition"] = df.ViewPosition.fillna("NA")
    if level == "image":
        s = df.ViewPosition
    else:
        s = pd.Series({sid: dominant_view(list(g))
                       for sid, g in df.groupby("Study_id", sort=False).ViewPosition})
    return s.value_counts(normalize=True).to_dict()


def stratified(y, p, vp, target, min_n=20):
    """按体位分层算 macro-AUC 再加权；样本太少的层跳过并按权重归一"""
    vp = np.asarray(vp)
    num = den = 0.0
    for v, w in target.items():
        k = vp == v
        if k.sum() < min_n:
            continue
        a, _ = macro_auc(y[k], p[k])
        if np.isnan(a):
            continue
        num += a * w
        den += w
    return num / den if den > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=None, help="缺省用缓存目录里全部")
    ap.add_argument("--data-root", default="data/raw/cxr_first")
    ap.add_argument("--max-models", type=int, default=3, help="最多几模型融合")
    args = ap.parse_args()

    tags = args.tags or sorted(p.name.split("_valid_")[0]
                               for p in CACHE.glob("*_valid_fp16.npz"))
    D = {}
    for t in tags:
        z = np.load(CACHE / f"{t}_valid_fp16.npz", allow_pickle=True)
        D[t] = {k: z[k] for k in z.files}
        print(f"[加载] {t:22s} {D[t]['p'].shape}")
    ref = D[tags[0]]
    for t in tags:
        assert np.array_equal(D[t]["sid"], ref["sid"]), f"{t} 样本顺序不一致"

    tgt_study = view_dist(args.data_root, "test", "study")
    tgt_image = view_dist(args.data_root, "test", "image")
    print(f"[目标] test Study级: {({k: round(v*100,1) for k,v in tgt_study.items()})}")
    print(f"[目标] test 图级  : {({k: round(v*100,1) for k,v in tgt_image.items()})}")

    # Study 级聚合一次（所有组合共用标签与体位）
    sid = ref["sid"]
    df_sid = pd.DataFrame({"sid": sid})
    first = df_sid.groupby("sid", sort=False).indices
    order = list(first.keys())
    idx = np.array([v[0] for v in first.values()])

    # ⚠️ 2026-10-29 修正：npz 里的 ref["vp"] 是 diag_view.py 里
    # `vp_of.setdefault(Study_id, ...)` 展开出来的**Study 首图体位**，
    # 不是图级真实体位。对它再取众数仍是首图体位，等于没做众数。
    # 实测后果（v2+v7）：首图口径 study_view=0.7893，真实众数=0.7741，
    # 而线上实测 0.7650 —— 首图口径把落差虚高到 0.024，真实口径只剩 0.009。
    # 因此这里改为直接从 csv 读图级真实体位，重建两套标签。
    _vdf = pd.read_csv(Path(args.data_root) / "valid.csv",
                       encoding="utf-8-sig", dtype=str)
    assert np.array_equal(_vdf["Study_id"].values, sid), "valid.csv 行序与 npz 不一致"
    vp_img_real = _vdf["ViewPosition"].fillna("NA").values          # 图级真实体位
    # Study 级：统一走 data.dominant_view（众数 + 前位优先），与 train.py /
    # tools/eval_viewcond.py 同口径。dict 按首次出现顺序插入，
    # 与 metrics.aggregate_study 的 groupby(sort=False) 顺序严格一致
    from data import dominant_view

    _g = {}
    for _s, _v in zip(sid, vp_img_real):
        _g.setdefault(_s, []).append(_v)
    vp_study = np.array([dominant_view(_g[s]) for s in _g])
    print(f"[体位] 图级真实值 off-by-Study 修正: npz首图 vs csv真实 不一致 "
          f"{int((np.array(ref['vp']).astype(str) != vp_img_real).sum())} 处")

    rows = []
    for r in range(1, args.max_models + 1):
        for combo in itertools.combinations(tags, r):
            p_img = np.mean([D[t]["p"] for t in combo], axis=0)
            y_img = ref["y"]
            a_img, _ = macro_auc(y_img, p_img)
            a_iv = stratified(y_img, p_img, vp_img_real, tgt_image)
            y_stu, p_stu = aggregate_study(y_img, p_img, sid)
            a_stu, per = macro_auc(y_stu, p_stu)
            a_sv = stratified(y_stu, p_stu, vp_study, tgt_study)
            rows.append(dict(combo="+".join(c.split("_")[0] for c in combo),
                             n=r, study=a_stu, study_view=a_sv,
                             image=a_img, image_view=a_iv))
            assert len(order) == len(y_stu) and len(idx) == len(y_stu)

    out = pd.DataFrame(rows).sort_values("study_view", ascending=False)
    pd.set_option("display.width", 160, "display.max_rows", 200)
    print("\n=== 按 study_view（推荐选优口径）排序 ===")
    print(out.to_string(index=False,
                        float_format=lambda v: f"{v:.4f}",
                        columns=["combo", "n", "study", "study_view", "image", "image_view"]))
    out.to_csv(ROOT / "runs" / "pool_eval.csv", index=False, encoding="utf-8-sig")
    print(f"\n[保存] runs/pool_eval.csv  共 {len(out)} 组")


if __name__ == "__main__":
    main()
