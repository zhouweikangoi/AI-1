"""Study 聚合方式离线对比（mean / max / median / 体位加权），不需要 GPU。

背景：官方按 Study 评分，同 Study 多图要聚合成一个概率。一直默认 mean，
但 test 有 45.2% 的 Study 是多图的，聚合方式直接影响近一半样本的排序。
这是零训练成本的杠杆，改的只是 submission 生成方式（cost.py 必须同步改，
否则一致性校验会挂）。

用法：python tools/eval_agg.py --tags v2_b0_320_reg v5_cnxT_320_ap
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from metrics import macro_auc  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"


def aggregate(y, p, sid, how):
    df = pd.DataFrame(p, columns=[f"p{k}" for k in range(p.shape[1])])
    df["sid"] = sid
    df["y"] = [tuple(map(int, r)) for r in y]
    g = df.groupby("sid", sort=False)
    cols = [f"p{k}" for k in range(p.shape[1])]
    if how == "mean":
        prob = g[cols].mean().to_numpy()
    elif how == "max":
        prob = g[cols].max().to_numpy()
    elif how == "median":
        prob = g[cols].median().to_numpy()
    elif how.startswith("mean_top"):  # 只平均置信度最高的前 k 张
        k = int(how[-1])
        prob = np.array([np.sort(b[cols].to_numpy(), axis=0)[-k:].mean(axis=0)
                         for _, b in g])
    else:
        raise ValueError(how)
    yy = np.array(g["y"].first().tolist(), dtype=np.float32)
    return yy, prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    args = ap.parse_args()
    D = [np.load(CACHE / f"{t}_valid_fp16.npz", allow_pickle=True) for t in args.tags]
    p = np.mean([z["p"] for z in D], axis=0)
    y, sid = D[0]["y"], D[0]["sid"]
    n_img = pd.Series(sid).value_counts()
    print(f"组合 {'+'.join(t.split('_')[0] for t in args.tags)} ｜ "
          f"{len(np.unique(sid))} Study，多图 Study {(n_img > 1).sum()} 个")

    rows = []
    for how in ["mean", "max", "median", "mean_top2", "mean_top3"]:
        yy, pp = aggregate(y, p, sid, how)
        a, per = macro_auc(yy, pp)
        # 单图 Study 不受聚合方式影响，作对照；多图 Study 才是真正被改变的部分
        multi = pd.Series(sid).map(n_img).to_numpy() > 1
        sids_arr = np.array(list(pd.unique(sid)))
        mask = pd.Series(sids_arr).isin(pd.Series(sid)[multi].unique()).to_numpy()
        a_multi, _ = macro_auc(yy[mask], pp[mask])
        rows.append((how, a, a_multi))
        print(f"{how:10s} 全部Study {a:.4f} ｜ 仅多图Study {a_multi:.4f} ｜ "
              f"逐类 {[round(v,3) if v else None for v in per]}")
    best = max(rows, key=lambda r: r[1])
    print(f"\n最优：{best[0]}  {best[1]:.4f}（mean 为 {rows[0][1]:.4f}，"
          f"差 {best[1]-rows[0][1]:+.4f}）")


if __name__ == "__main__":
    main()
