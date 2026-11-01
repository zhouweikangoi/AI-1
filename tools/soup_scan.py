"""权重平均（soup）扫描：把同配方不同 seed 的成员合成**一个**模型，换取零延迟的融合收益。

为什么现在做这个
----------------
提交有硬延迟上限：官方 T4 上 100ms/张（`tools/bench_latency.py`）。现行双模
（320+384）实测 61ms，**只剩约 39ms**，再加第三、第四个成员就贴线或超限。
于是"多成员融合"这条路被延迟卡死——本地 9 成员能到 0.8118，但发不出去。

soup 换了个维度：在**权重空间**平均，推理仍是 1 次前向。同配方同 seed 系的成员
（v31_auc / s21 / s22 只差 seed）本该落在同一损失盆地，是最适合 soup 的对象。
这样 2 个前向就能装下 5~6 个成员的多样性。

⚠️ 2026-11-02 修：本脚本第一版把 `SOUPS`（**成员列表**，用于建 soup）和
   `EVAL`（**待评估的权重路径**，用于建缓存）混成一张表，结果 `soup384_seed3`
   那一行实际算的是"3 个成员的概率融合"，不是 soup 权重。这是本项目第五次
   同族错误（tag/口径互换），所以现在两张表**物理分开**并互相校验。

用法
----
    python tools/soup_scan.py --build      # 建 soup 权重
    python tools/soup_scan.py --eval       # 跑 valid 缓存 + 算 AUC
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
PY = sys.executable
CACHE = ROOT / "runs" / ".cache_valid_pred"
R = "runs"

# ---------------------------------------------------------------- 建 soup 用
# 只在 --build 里被读；键 = soup 目录名，值 = **成员权重**（不是 soup 路径）
SOUP_BUILD = {
    "soup384_seed3": [f"{R}/v31_384ema_auc/best.pt", f"{R}/v31_384ema_s21/best.pt",
                      f"{R}/v31_384ema_s22/best.pt"],
    "soup384_seed4": [f"{R}/v31_384ema_auc/best.pt", f"{R}/v31_384ema_s21/best.pt",
                      f"{R}/v31_384ema_s22/best.pt", f"{R}/v10_cnxT_384_ema/best.pt"],
    "soup320_v7v32": [f"{R}/v7_cnxT_320_light/best.pt", f"{R}/v32_v7_auc42/best.pt"],
}

# ---------------------------------------------------------------- 评估用
# 键 = 缓存 tag，值 = **推理时真正要加载的权重路径**（1 个 = 单模，2 个 = 双模融合）
EVAL = {
    # 参照：复算历史最优双模，确认本通路与历史口径一致（应 ≈0.8100）
    "ref_v7_v31auc":  [f"{R}/v7_cnxT_320_light/best.pt", f"{R}/v31_384ema_auc/best.pt"],
    # soup 单模（1 次前向，延迟与普通单模相同）
    "soup384_seed3":  [f"{R}/soup384_seed3/best.pt"],
    "soup384_seed4":  [f"{R}/soup384_seed4/best.pt"],
    "soup320_v7v32":  [f"{R}/soup320_v7v32/best.pt"],
    # soup 双模融合（2 次前向 = 现行 61ms 量级）
    "fuse_soup_s3":   [f"{R}/soup320_v7v32/best.pt", f"{R}/soup384_seed3/best.pt"],
    "fuse_soup_s4":   [f"{R}/soup320_v7v32/best.pt", f"{R}/soup384_seed4/best.pt"],
}

# ⚠️ 2026-11-02 修正（队友在 c3fc407 抓出）：这里原来手写了一套类名，
# 与 code/data.py 的 CLASS_NAMES **10 个全错位**（还凭空多了 Fibrosis / Emphysema /
# Pleural_Other 三个本赛题不存在的类）。后果：`50` §5 的逐类表整体错位，
# "Emphysema 被标签锁死 0.718" 实际那一列是 idx7 = LungOpacity。
# 修法：类名只有一个来源，绝不手写第二份。
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "code"))
from data import CLASS_NAMES as CLASSES  # noqa: E402


def study_auc(npz_path):
    from sklearn.metrics import roc_auc_score
    d = np.load(npz_path, allow_pickle=True)
    p, y, sid = d["p"], d["y"], d["sid"]
    usids = np.unique(sid)
    out = []
    for c in range(p.shape[1]):
        ups = np.array([p[sid == s, c].mean() for s in usids])
        uy = np.array([float(y[sid == s, c].max()) for s in usids])
        out.append(float("nan") if uy.min() == uy.max()
                   else roc_auc_score(uy, ups))
    return float(np.nanmean(out)), out


def build():
    for tag, members in SOUP_BUILD.items():
        missing = [m for m in members if not (ROOT / m).is_file()]
        if missing:
            print(f"=== skip {tag}：缺成员 {missing}")
            continue
        print(f"=== build {tag}（{len(members)} 个成员）")
        r = subprocess.run(
            [PY, str(ROOT / "tools/model_soup.py"), "--out", f"runs/{tag}",
             "--ckpts"] + members, cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            print("  FAIL", r.stderr[-600:])
            continue
        # 硬校验：soup 目录里的 meta 必须记着成员数，否则和成员融合混淆
        meta = json.loads((ROOT / "runs" / tag / "meta.json").read_text("utf-8"))
        assert len(meta["soup_of"]) == len(members), "soup_of 成员数对不上"
        print(f"  ok  soup_of={len(meta['soup_of'])} 个  "
              f"size={meta.get('args', {}).get('img_size')}")


def cache_one(tag, ckpts):
    cmd = [PY, str(ROOT / "tools/cache_valid_pred.py"), "--tag", tag,
           "--ckpt", ",".join(ckpts), "--force"]
    print(f"=== cache {tag}（{len(ckpts)} 个前向）")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print("  FAIL", (r.stderr or r.stdout)[-800:])
        return None
    f = CACHE / f"{tag}_valid_fp16.npz"
    return f if f.exists() else None


def evaluate():
    rows = []
    for tag, ckpts in EVAL.items():
        missing = [c for c in ckpts if not (ROOT / c).is_file()]
        if missing:
            print(f"=== skip {tag}：缺权重 {missing}")
            continue
        f = cache_one(tag, ckpts)
        if f is None:
            continue
        auc, per = study_auc(f)
        rows.append((tag, len(ckpts), auc, per))
        print(f"  -> {tag}  macro={auc:.4f}")

    ref = next((a for t, _, a, _ in rows if t == "ref_v7_v31auc"), None)
    print("\n" + "=" * 86)
    print(f"{'tag':<18}{'前向':>5}{'macro':>9}{'vs 单模0.8063':>14}"
          f"{'vs 双模参照':>14}   最弱三类")
    for tag, n, auc, per in sorted(rows, key=lambda x: -x[2]):
        weak = sorted(range(10), key=lambda i: per[i])[:3]
        d1 = auc - 0.8063
        d2 = f"{auc - ref:+.4f}" if ref else "   -"
        print(f"{tag:<18}{n:>5}{auc:>9.4f}{d1:>+14.4f}{d2:>14}   "
              + " ".join(f"{CLASSES[i][:9]}:{per[i]:.3f}" for i in weak))
    json.dump({t: {"n_fwd": n, "macro": a, "per_class": per} for t, n, a, per in rows},
              open(ROOT / "runs/soup_scan.json", "w"), ensure_ascii=False, indent=1)
    print("\n门槛：配对 2sd ≈ 0.012（44 §4）。|Δ|<0.006 读不出，只能靠多个同向。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    if a.eval:
        evaluate()
    if not (a.build or a.eval):
        ap.print_help()
