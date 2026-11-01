#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""crop_lo 单因子配对汇总：机器校验 pack/img/ema/crop_lo，口径不符一律拒收。

用法（仓库根目录）：
    python tools/crop_summary.py                 # 默认看队友机的 4 对（pack384, seed 11/12/21/22）
    python tools/crop_summary.py --host          # 看主机（pack448, seed42, v38/v40/v39）

背景（台账 §59）：pad(=不放大) 比 crop 0.85 差 0.011 → 上限可能随放大强度上升。
本工具汇总把 --crop-lo 从 0.85 往下推的结果。
"""
import argparse
import json
import os
import sys

# (label, 基线 tag, 实验 tag)  —— 队友机：384 / pack384 / EMA
PAIRS_TEAM = [
    ("s11", "v40_384ema_s11", "v44_crop75_s11"),
    ("s12", "v40_384ema_s12", "v44_crop75_s12"),
    ("s21", "v40_384ema_s21", "v44_crop75_s21"),
    ("s22", "v40_384ema_s22", "v44_crop75_s22"),
]
# 主机：384 / pack448 / EMA / seed42，全部对标 v31
BASE_HOST = "v31_384ema_auc"
PAIRS_HOST = [
    ("1.00", None,               "v40_crop100"),          # 对照：不裁剪
    ("0.75", BASE_HOST,          "v38_crop75"),
    ("0.70", BASE_HOST,          "v39_crop70"),
]


def load(tag):
    if tag is None:
        return None
    m = os.path.join("runs", tag, "meta.json")
    if not os.path.exists(m):
        return None
    try:
        j = json.load(open(m, encoding="utf-8"))
    except Exception:
        return None
    a = j.get("args", {}) or {}
    return {
        "auc": j.get("best_auc"), "ep": j.get("best_epoch"),
        "pack": os.path.basename(str(a.get("pack") or "")),
        "img": a.get("img_size"), "ema": bool(a.get("ema")),
        "crop_lo": a.get("crop_lo"), "pad": bool(a.get("pad_aug")),
        "seed": a.get("seed"),
    }


def check(b, p):
    """返回 (是否可用, 不一致原因列表)"""
    why = []
    if b is None or p is None:
        return False, ["缺 run"]
    if b["pack"] != p["pack"]:
        why.append("pack %s≠%s" % (b["pack"], p["pack"]))
    if b["img"] != p["img"]:
        why.append("img %s≠%s" % (b["img"], p["img"]))
    if b["ema"] != p["ema"]:
        why.append("ema %s≠%s" % (b["ema"], p["ema"]))
    if p["pad"]:
        why.append("实验组误开 --pad-aug")
    return (len(why) == 0), why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", action="store_true", help="汇总主机（pack448 / seed42）")
    args = ap.parse_args()

    if args.host:
        print("\n=== 主机：放大强度扫描（384 / pack448 / EMA / s42）===")
        base = load(BASE_HOST)
        b0 = base["auc"] if base else None
        print("基线 %s = %s\n" % (BASE_HOST, "---" if b0 is None else "%.4f@ep%s" % (b0, base["ep"])))
        print("%6s%9s%9s%9s   %s" % ("crop_lo", "best", "ep", "Δ", "tag"))
        for cl, btag, ptag in PAIRS_HOST:
            p = load(ptag)
            if p is None:
                print("%6s%9s%9s%9s   %s（未跑）" % (cl, "---", "", "", ptag))
                continue
            got = "%.2f" % p["crop_lo"] if p["crop_lo"] is not None else "?"
            if abs(float(got) - float(cl)) > 1e-6:
                print("%6s%9.4f%9s%9s   %s  ⚠️ meta 里 crop_lo=%s，参数没接上！"
                      % (cl, p["auc"], p["ep"], "拒收", ptag, got))
                continue
            d = "" if b0 is None else "%+.4f" % (p["auc"] - b0)
            print("%6s%9.4f%9s%9s   %s" % (got, p["auc"], p["ep"], d, ptag))
        print("\n判读：配对 2sd ≈ 0.012。0.75/0.70 若 > +0.006 → 加强放大成立；"
              "< −0.006 → 峰值在 0.85；中间 → 读不出。")
        print("对照逻辑：crop_lo=1.00（完全不裁）应显著低于 0.85，"
              "否则说明「放大」不是活性成分、整个梯度解读作废。")
        return 0

    print("\n=== 队友机：crop 0.85 → 0.75（384 / pack384 / EMA）===")
    print("%5s%9s%9s%9s   %s" % ("seed", "crop.85", "crop.75", "Δ", "基线"))
    ds, bad, miss = [], [], []
    for label, btag, ptag in PAIRS_TEAM:
        b, p = load(btag), load(ptag)
        if b is None:
            miss.append(btag)
            print("%5s%9s%9s%9s   !!! 缺基线 runs/%s" % (label, "---", "---", "", btag))
            continue
        if p is None:
            print("%5s%9.4f%9s%9s   %s（pack=%s）" % (label, b["auc"], "---", "", btag, b["pack"]))
            continue
        ok, why = check(b, p)
        if not ok:
            bad.append((label, why))
            print("%5s%9.4f%9.4f%9s   ⚠️ %s" % (label, b["auc"], p["auc"], "拒收", "，".join(why)))
            continue
        d = p["auc"] - b["auc"]
        ds.append(d)
        print("%5s%9.4f%9.4f%+9.4f   %s" % (label, b["auc"], p["auc"], d, btag))

    if bad:
        print("\n⚠️ 口径不一致，已拒收（不得计入结论）：")
        for label, why in bad:
            print("   %s: %s" % (label, "，".join(why)))
    if miss:
        print("\n缺基线：%s" % ", ".join("runs/%s" % t for t in miss))

    if ds:
        import statistics as st
        n = len(ds)
        pos = sum(1 for d in ds if d > 0)
        mu = st.mean(ds)
        print("\n有效配对 %d 对：均值 %+.4f   sd %s   同向 %d/%d"
              % (n, mu, ("%.4f" % st.stdev(ds)) if n > 1 else "n/a", pos, n))
        if n >= 4:
            if pos >= 3 and mu >= 0.003:
                print("判读：✅ 加强放大成立 —— 进融合、可押配额")
            elif mu <= -0.003:
                print("判读：❌ 加强放大更差 —— 峰值就在 0.85，方向关闭")
            else:
                print("判读：⚠️ 均值在 ±0.003 内 —— 读不出，不要发配额")
        else:
            print("判读：只有 %d 对，达不到 4 对判据" % n)
    else:
        print("\n没有有效配对。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
