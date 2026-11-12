"""找与 #17 预测最不相关的成员（无标签准则）。

为什么用相关性而不是 valid AUC：
  按 §92/§98，在 valid 上挑高 AUC 会引入选择偏差（argmax 虚高 +0.004）。
  但「与现有组合的预测相关性最低」这个准则**完全不用标签**，只是测模型输出
  的相似度 -> 不构成选择偏差，是干净的多样性度量。

#27 (=77.73) 之所以成功：它把 r=0.9771 的两个源做了等权平均。
所以这里要找 r 更低的第三个源。
"""
from pathlib import Path

import numpy as np

C = Path("runs/.cache_valid_pred")


def study_pool(d):
    """图级 -> Study 级均值池化。"""
    sid = d["sid"]
    p = d["p"].astype(np.float64)
    us, inv = np.unique(sid, return_inverse=True)
    acc = np.zeros((len(us), p.shape[1]))
    np.add.at(acc, inv, p)
    acc /= np.bincount(inv)[:, None]
    y = np.zeros((len(us), p.shape[1]))
    seen = np.zeros(len(us), bool)
    for i, s in enumerate(inv):
        if not seen[s]:
            y[s] = d["y"][i]
            seen[s] = True
    return us, acc, y


def load(tag):
    f = C / f"{tag}_valid_fp16.npz"
    if not f.exists():
        return None
    d = np.load(f, allow_pickle=True)
    return study_pool(d)


def main():
    # #17 的三个成员
    base_tags = ["v7_cnxT_320_light", "v72_cnxT_320_ema_auc_s33", "fixres_v31_512"]
    got = {}
    for t in base_tags:
        r = load(t)
        if r is None:
            print(f"[缺] {t}")
            return
        got[t] = r

    us = got[base_tags[0]][0]
    for t in base_tags[1:]:
        if not np.array_equal(got[t][0], us):
            print(f"[中止] Study 顺序不一致: {t}")
            return

    Y = got[base_tags[0]][2]
    ref = sum(got[t][1] for t in base_tags) / 3.0     # #17 的 valid 组合
    print(f"#17 三成员池化完成，{len(us)} Study\n")

    rows = []
    for f in sorted(C.glob("*_valid_fp16.npz")):
        tag = f.name.replace("_valid_fp16.npz", "")
        if tag in base_tags:
            continue
        r = load(tag)
        if r is None or not np.array_equal(r[0], us):
            continue
        p = r[1]
        if not np.isfinite(p).all():
            continue
        rows.append((np.corrcoef(ref.ravel(), p.ravel())[0, 1], tag))

    rows.sort()
    print("=== 与 #17 预测相关性最低的 20 个成员（越靠前越异构）===")
    print(f"{'r':>8}  tag")
    for r, tag in rows[:20]:
        print(f"{r:8.5f}  {tag}")
    print(f"\n对比：#17 与队友 best-auc 的 test 面 r = 0.97713（#27 就是这么来的）")
    print(f"池内最低 {rows[0][0]:.5f}，共扫 {len(rows)} 个成员")

    np.save("runs/_diverse_ref.npy", ref)


if __name__ == "__main__":
    main()
