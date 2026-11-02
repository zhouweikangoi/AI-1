"""候选身份链核验 —— 防 D4a 型「成员错位」事故复发。

背景（2026-11-03 01:20 发现，见 `66`）
------------------------------------
`63` 候选表写 "v7@320 + s22@384 + v31auc@448 = 0.8121"，其中 0.8121 是用
`v31_384ema_s22` 算的；但日历脚本填成了 `v40_384ema_s22`（另一台机器的 seed），
两者单模差 0.0070，实际融合只有 0.8096 —— **虚标 +0.0025**。

根因不是手滑：文档用简称「s22」，仓里有两个 s22，跨文档传递时限定词丢了。
旧核验（`night17B.md` B4）只查「文件存在 / 尺寸 / EMA」→ 全部绿灯，照样出事。

本工具把候选表改成结构化（`runs/candidates.tsv`），每行写死
`权重tag::缓存名`（**不允许任何简称，也不允许脚本拼接尺寸后缀**——
缓存命名有两套 `tag@size` / `fixres_short_size`，拼接会静默回退成原生尺寸，
把「384 算出的分」贴上「512」的标签）。

逐项比对：
  1. 权重 `runs/<tag>/best.pt` 存在
  2. meta.json 的 img_size 与推理尺寸不矛盾（推理 ≥ 训练）
  3. 缓存文件存在 + sha256（npz 无 CRLF 问题，裸 sha 可用作跨机身份）
  4. 缓存重算的 Study 序列与基准一致（换 pack 会在这里暴露）
  5. 三成员等权融合分 vs 候选表 label，Δ 超容差即报警
  6. submission csv：14140 数据行 / 表头 / 无缺失 / 归一化 sha

用法
    python tools/verify_candidates.py                 # 全部
    python tools/verify_candidates.py --only D4a_fix
    python tools/verify_candidates.py --tol 0.0002    # 收紧容差
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

import importlib.util

_spec = importlib.util.spec_from_file_location("fs", ROOT / "tools" / "fuse_search.py")
_fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fs)

from metrics import macro_auc  # noqa: E402

CACHE = ROOT / "runs" / ".cache_valid_pred"
TSV = ROOT / "runs" / "candidates.tsv"

# 全仓 85 个 run 的统一配方。老 run（v7/v13/v22 等）历史上用 select_by=view / 无 EMA，
# 那是既成事实而不是错位 —— 只提示，不判错。真正该硬卡的是「推理尺寸 < 训练尺寸」。
EXPECT = {"ema": True, "select_by": "auc", "pos_weight_cap": 5.0}
OLD_RUNS = ("v7_", "v13_", "v22_", "v10_", "v24_", "v25b", "v21_")


def norm_sha(p: Path) -> str:
    """CRLF→LF 后的 sha256（跨平台可比）。见 `64a`。"""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for line in f:
            h.update(line.rstrip(b"\r\n") + b"\n")
    return h.hexdigest()[:16]


def cache_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def read_tsv():
    rows = []
    for line in TSV.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.startswith("date"):
            continue
        parts = line.split("\t")
        if len(parts) < 6:
            print(f"!! 候选表列数不足（要 6 列）：{line!r}")
            continue
        pairs = []
        for m in parts[3].split():
            if "::" not in m:
                print(f"!! {parts[1]}: 成员 `{m}` 缺 `::` 分隔（必须写 tag::缓存名，不许简称）")
                continue
            pairs.append(tuple(m.split("::", 1)))
        rows.append(
            {
                "date": parts[0].strip(),
                "cand": parts[1].strip(),
                "sizes": [int(x) for x in parts[2].split(",")],
                "pairs": pairs,
                "label": float(parts[4]),
                "file": parts[5].strip(),
            }
        )
    return rows


def get_order():
    for name in ("path_B_320_448", "ref_v7_v31auc", "v7_cnxT_320_light"):
        d = _fs.load(name)
        if d is not None:
            return list(dict.fromkeys(d[2].tolist())), name
    raise SystemExit("!! 找不到任何 valid 缓存做对齐基准 —— 先跑 tools/cache_valid_pred.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--tol", type=float, default=0.0005, help="融合分与标注的容差")
    args = ap.parse_args()

    order, base = get_order()
    print(f"[基准] Study 序列来自 {base}（{len(order)} 个 Study）\n")

    rows = read_tsv()
    if args.only:
        rows = [r for r in rows if r["cand"] == args.only]
        if not rows:
            raise SystemExit(f"!! candidates.tsv 里没有 {args.only}")

    hard = 0   # 会让候选不可用的问题
    soft = 0   # 只提示
    report = []

    for r in rows:
        issues, warns, solos, probs, cids = [], [], [], [], []
        Y = None

        if len(r["pairs"]) != len(r["sizes"]):
            issues.append(f"成员数 {len(r['pairs'])} ≠ 尺寸数 {len(r['sizes'])}")

        for (tag, cname), size in zip(r["pairs"], r["sizes"]):
            # --- 1. 权重 ---
            wp = ROOT / "runs" / tag / "best.pt"
            if not wp.exists():
                issues.append(f"{tag}: 缺 runs/{tag}/best.pt")
            # --- 2. meta ---
            meta_p = ROOT / "runs" / tag / "meta.json"
            msize = None
            if not meta_p.exists():
                issues.append(f"{tag}: 缺 meta.json")
            else:
                meta = json.loads(meta_p.read_text(encoding="utf-8-sig"))
                a = meta.get("args", {})
                msize = a.get("img_size") or meta.get("img_size")
                if msize is None:
                    issues.append(f"{tag}: meta 无 img_size")
                elif size < int(msize):
                    issues.append(f"{tag}: 推理 {size} < 训练 {msize}")
                elif size > int(msize):
                    warns.append(f"{tag}: 外推 {msize}→{size}（FixRes，合法但要记录）")
                if not tag.startswith(OLD_RUNS):
                    for k, v in EXPECT.items():
                        got = a.get(k, meta.get(k))
                        if got is None:
                            continue
                        ok = (abs(float(got) - v) < 1e-6) if isinstance(v, float) else (got == v)
                        if not ok:
                            issues.append(f"{tag}: {k}={got} ≠ {v}")
                else:
                    for k, v in EXPECT.items():
                        got = a.get(k, meta.get(k))
                        if got is not None and got != v:
                            warns.append(f"{tag}: 老配方 {k}={got}")
            # --- 3/4/5. 缓存 ---
            cf = CACHE / f"{cname}_valid_fp16.npz"
            if not cf.exists():
                avail = sorted(p.name[: -len("_valid_fp16.npz")] for p in CACHE.glob("*.npz"))
                near = [x for x in avail if tag.split("_")[0] in x]
                issues.append(f"{cname}: 缺缓存（同名近似：{near or '无'}）")
                continue
            cids.append(f"{cname}:{cache_sha(cf)}")
            d = _fs.load(cname)
            if d is None:
                issues.append(f"{cname}: 读不出来")
                continue
            p, y, sid = d
            if list(dict.fromkeys(sid.tolist())) != order:
                issues.append(f"{cname}: Study 序列与基准不一致（换 pack？）")
                continue
            s_p, s_y = _fs.study_level(p, y, sid, order)
            auc, _ = macro_auc(s_y, s_p)
            solos.append(f"{tag.split('_')[0]}@{size}={auc:.4f}")
            probs.append(s_p)
            Y = s_y

        fuse = delta = None
        if probs and len(probs) == len(r["pairs"]):
            fuse, _ = macro_auc(Y, np.mean(np.stack(probs), axis=0))
            delta = fuse - r["label"]
            if abs(delta) > args.tol:
                issues.append(f"融合 {fuse:.4f} vs 标注 {r['label']:.4f} → Δ{delta:+.4f}")

        # --- 6. csv ---
        fp = ROOT / r["file"]
        if fp.exists():
            raw = fp.read_bytes()
            nline = raw.count(b"\n")
            ndata = nline - 1 if raw.endswith(b"\n") else nline
            frow = f"{ndata}行/{norm_sha(fp)}"
            if ndata != 14140:
                issues.append(f"csv 数据行 {ndata} ≠ 14140")
            head = raw.split(b"\n", 1)[0]
            if b"Study" not in head and b"study" not in head:
                warns.append(f"csv 表头异常：{head[:60]!r}")
        else:
            frow = "未构建"

        st = "✅" if not issues else "❌"
        hard += 1 if issues else 0
        soft += 1 if warns else 0
        report.append((r["date"], r["cand"], st, fuse, delta, solos, frow, cids, issues, warns))

    # ---- 输出 ----
    print("=" * 112)
    print(f"{'日':<7}{'候选':<10}{'态':<3}{'融合实测':>9}{'标注':>8}{'Δ':>9}   {'文件':<20}")
    print("=" * 112)
    for date, cand, st, fuse, delta, solos, frow, cids, issues, warns in report:
        fs = f"{fuse:.4f}" if fuse is not None else "  —  "
        ds = f"{delta:+.4f}" if delta is not None else "   —  "
        lb = f"{dict((x[1], x[4]) for x in report)[cand]:.4f}"
        print(f"{date:<7}{cand:<10}{st:<3}{fs:>9}{lb:>8}{ds:>9}   {frow:<20}")
    print()

    for date, cand, st, fuse, delta, solos, frow, cids, issues, warns in report:
        if not issues and not warns:
            continue
        print(f"--- {st} {date} {cand}   单模: {' '.join(solos)}")
        for c in cids:
            print(f"      缓存 {c}")
        for i in issues:
            print(f"      ❌ {i}")
        for w in warns:
            print(f"      ⚠️ {w}")

    print()
    print("=" * 112)
    if hard:
        print(f"❌ {hard}/{len(report)} 个候选**有硬问题** —— 有问题的那个不要发")
        return 1
    print(f"✅ 全部 {len(report)} 个候选身份链完整（成员/配方/缓存/融合分/行数全过）"
          + (f"；{soft} 个带提示" if soft else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
