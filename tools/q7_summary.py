#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pad 配对汇总：机器校验 pack/img/ema，口径不一致的配对一律拒收。

用法（在仓库根目录）：
    python tools/q7_summary.py            # 只看 384 配对表
    python tools/q7_summary.py --pad320   # 附带 320 段

为什么要有这个文件（2026-11-02 00:25 事故）：
  `48` §3 的基线表写成"队友自己的 s21/s22"，实际 v31_384ema_s21/s22 是
  主机上用 pack448 跑的。拿 pack384 的 pad 结果减 pack448 的 crop 结果
  = 混 pack 配对，`48` §4 第 1 条明令禁止。
  根因是"基线靠人记"。所以这里改成从 meta.json 读，并强制校验
  pack / img_size / ema 三项，不一致就拒收、不计入统计。
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

# (seed, crop 基线 tag, pad tag)
PAIRS = [
    ("11", "v40_384ema_s11", "v42_pad384_s11"),
    ("12", "v40_384ema_s12", "v42_pad384_s12"),
    ("21", "v40_384ema_s21", "v42_pad384_s21"),
    ("22", "v40_384ema_s22", "v42_pad384_s22"),
]
EXTRA_PAD = ["v42_pad384_s42"]          # 无基线，仅列单点
PAD320 = ["v43_pad320_s11", "v43_pad320_s12", "v43_pad320_s42"]


def load(tag):
    m = os.path.join("runs", tag, "meta.json")
    if not os.path.exists(m):
        return None
    try:
        j = json.load(open(m, encoding="utf-8"))
    except Exception:
        return None
    a = j.get("args", {}) or {}
    return {
        "auc": j.get("best_auc"),
        "ep": j.get("best_epoch"),
        "pack": os.path.basename(str(a.get("pack") or "")),
        "img": a.get("img_size"),
        "ema": bool(a.get("ema")),
        "seed": a.get("seed"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pad320", action="store_true", help="附带 320 段读数")
    args = ap.parse_args()

    print("\n=== pad vs crop 配对（384 / pack384 / EMA）===")
    print("%5s%9s%9s%9s   %s" % ("seed", "crop", "pad", "Δ", "基线"))
    ds, bad, missing = [], [], []
    for s, btag, ptag in PAIRS:
        b, p = load(btag), load(ptag)
        if b is None:
            missing.append(btag)
            pad_s = "---" if p is None else "%.4f" % p["auc"]
            print("%5s%9s%9s%9s   !!! 缺基线 runs/%s" % (s, "---", pad_s, "", btag))
            continue
        if p is None:
            print("%5s%9.4f%9s%9s   %s（pack=%s）"
                  % (s, b["auc"], "---", "", btag, b["pack"]))
            continue
        why = []
        if b["pack"] != p["pack"]:
            why.append("pack %s≠%s" % (b["pack"], p["pack"]))
        if b["img"] != p["img"]:
            why.append("img %s≠%s" % (b["img"], p["img"]))
        if b["ema"] != p["ema"]:
            why.append("ema %s≠%s" % (b["ema"], p["ema"]))
        if why:
            bad.append((s, why))
            print("%5s%9.4f%9.4f%9s   ⚠️ %s" % (s, b["auc"], p["auc"], "拒收", "，".join(why)))
            continue
        d = p["auc"] - b["auc"]
        ds.append(d)
        print("%5s%9.4f%9.4f%+9.4f   %s" % (s, b["auc"], p["auc"], d, btag))

    for tag in EXTRA_PAD:
        p = load(tag)
        if p is not None:
            print("%5s%9s%9.4f%9s   无基线，单点（可作融合成员）"
                  % ("42", "---", p["auc"], ""))
            break

    if bad:
        print("\n⚠️ 以下配对口径不一致，已拒收（不得计入结论）：")
        for s, why in bad:
            print("   seed %s: %s" % (s, "，".join(why)))
    if missing:
        print("\n缺这些基线：%s" % ", ".join("runs/%s" % t for t in missing))

    if ds:
        n = len(ds)
        pos = sum(1 for d in ds if d > 0)
        sd = st.stdev(ds) if n > 1 else float("nan")
        print("\n有效配对 %d 对：均值 %+.4f   sd %.4f   同向 %d/%d"
              % (n, st.mean(ds), sd, pos, n))
        if n >= 4:
            ok = pos >= 3 and st.mean(ds) >= 0.003
            print("判读：%s" % ("✅ pad 成立 —— 进融合并押配额" if ok
                              else "❌ pad 不成立 —— 当场砍掉，省配额"))
        else:
            print("判读：只有 %d 对，达不到 4 对判据 —— 先补基线，别下结论" % n)
    else:
        print("\n没有任何有效配对。检查 runs/ 下的基线是否真来自本机 pack384。")

    # 顺便列出所有可白捡的 384/pack384/EMA crop 基线
    extra = []
    for m in sorted(glob.glob(os.path.join("runs", "*", "meta.json"))):
        tag = os.path.basename(os.path.dirname(m))
        j = load(tag)
        if not j or j["img"] != 384 or j["pack"] != "pack384" or not j["ema"]:
            continue
        if tag.startswith(("v42_pad", "v43_pad")):
            continue
        if any(tag == t for _, t, _ in PAIRS):
            continue
        extra.append((tag, j["seed"], j["auc"], j["ep"]))
    print("\n=== 其它可用的 384/pack384/EMA crop 基线（每个都是白捡的一对）===")
    if extra:
        for tag, sd_, a, ep in extra:
            print("  %-24s seed=%-4s %.4f@ep%s" % (tag, sd_, a, ep))
    else:
        print("  （无）")

    if args.pad320:
        print("\n=== 320 段（pack320 / 无 EMA 才可与主机 v36 对齐）===")
        print("%-20s%10s%6s%10s%8s" % ("tag", "best_auc", "ep", "pack", "ema"))
        for tag in PAD320:
            j = load(tag)
            if j is None:
                print("%-20s%10s" % (tag, "---"))
                continue
            flag = "" if (j["pack"] == "pack320" and not j["ema"]) else "  ⚠️口径不符"
            print("%-20s%10.4f%6s%10s%8s%s"
                  % (tag, j["auc"], j["ep"], j["pack"], j["ema"], flag))
    return 0


if __name__ == "__main__":
    sys.exit(main())
