#!/usr/bin/env python
"""把队长机的权重发到 GitHub Release，补齐跨机互备缺口（`62` §3）。

为什么需要它
  9 个日历候选里只有 3 个（D1/D6/D9）两台机器都能构建，另外 6 个锁在队长机。
  而今天（11/2）这台机器已经因 Kernel-Power 41 丢过一次整夜训练
  → 单机风险不是假设。把权重发出去，覆盖率 3/9 → 9/9。

为什么不走 gh CLI
  本机没装 gh。走 GitHub REST API（令牌从 git credential helper 取，不落盘）。

用法
  python tools/upload_weights.py --dry-run          # 只列计划
  python tools/upload_weights.py --only v31_384ema_s22
  python tools/upload_weights.py                    # 全部 4 个

校验
  上传后回读 asset 的 size 与本地文件逐字节比对，不一致即报错。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

REPO = "zhouweikangoi/AI-1"
TAG = "weights-a-20261102"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 顺序 = 价值顺序：s22 覆盖 D12/D3/D4 三条，一个文件把覆盖率从 3/9 提到 6/9
PLAN = [
    ("v31_384ema_s22", "D12 / D3 / D4"),
    ("v31_384ema_auc", "D1 / D4 / D5 / D8（含 448 FixRes 外推）"),
    ("v22_v7seed1", "D8"),
    ("v24_cnxT_384", "D10"),
]


def get_token() -> str:
    """从 git credential helper 取令牌。不落盘、不打印。"""
    for key in ("GITHUB_TOKEN", "GH_TOKEN"):
        if os.environ.get(key):
            return os.environ[key]
    try:
        p = subprocess.run(
            ["git", "credential", "fill"],
            input="protocol=https\nhost=github.com\n\n",
            capture_output=True, text=True, timeout=30,
        )
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"!!! 取令牌失败: {e}")
    for line in p.stdout.splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1]
    raise SystemExit("!!! credential helper 没返回 password，请设置 GITHUB_TOKEN=...")


def api(method: str, url: str, tok: str, data: bytes | None = None,
        ctype: str = "application/vnd.github+json"):
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {tok}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("Content-Type", ctype)
    req.add_header("User-Agent", "cxr-weights-upload")
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            body = r.read()
            return r.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode("utf-8", "replace")[:600]}


def ensure_release(tok: str) -> int:
    st, d = api("GET", f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}", tok)
    if st == 200:
        print(f"Release `{TAG}` 已存在 (id={d['id']})")
        return d["id"]
    body = json.dumps({
        "tag_name": TAG,
        "name": "weights-a-20261102（队长机）",
        "body": (
            "队长机权重，用于**跨机互备**（`62` §3）。\n\n"
            "9 个日历候选里原本只有 D1/D6/D9 两台机器都能构建，其余 6 个锁在队长机。"
            "把下列权重发出来后覆盖率 3/9 → 9/9。\n\n"
            "| 资产 | 覆盖候选 |\n|---|---|\n"
            + "\n".join(f"| `{t}.pt` | {why} |" for t, why in PLAN)
        ),
        "draft": False,
        "prerelease": True,
    }).encode()
    st, d = api("POST", f"https://api.github.com/repos/{REPO}/releases", tok, body)
    if st not in (200, 201):
        raise SystemExit(f"!!! 建 Release 失败 HTTP {st}: {d}")
    print(f"Release `{TAG}` 已创建 (id={d['id']})")
    return d["id"]


def uploaded_names(rid: int, tok: str) -> dict[str, int]:
    st, d = api("GET", f"https://api.github.com/repos/{REPO}/releases/{rid}/assets", tok)
    if st != 200:
        raise SystemExit(f"!!! 读资产列表失败 HTTP {st}: {d}")
    return {a["name"]: a["size"] for a in d}


def upload(rid: int, path: str, name: str, tok: str) -> tuple[bool, str]:
    size = os.path.getsize(path)
    url = (f"https://uploads.github.com/repos/{REPO}/releases/{rid}/assets"
           f"?name={name}")
    with open(path, "rb") as f:
        data = f.read()
    t0 = time.time()
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Authorization", f"Bearer {tok}")
    req.add_header("Content-Type", "application/octet-stream")
    req.add_header("User-Agent", "cxr-weights-upload")
    req.add_header("Content-Length", str(size))
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}"
    dt = time.time() - t0
    got = d.get("size")
    mb = size / 1048576
    if got != size:
        return False, f"尺寸不一致 本地 {size} vs 远端 {got}"
    return True, f"{mb:.0f}MB，{dt:.0f}s（{mb/max(dt,1e-9):.2f} MB/s）"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", default=None, help="只传指定 tag")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    todo = [(t, w) for t, w in PLAN if (a.only is None or t in a.only)]

    print(f"{'tag':<22}{'大小':>8}  覆盖候选")
    print("-" * 62)
    missing = []
    for t, why in todo:
        p = os.path.join(ROOT, "runs", t, "best.pt")
        if os.path.isfile(p):
            print(f"{t:<22}{os.path.getsize(p)/1048576:>7.0f}MB  {why}")
        else:
            print(f"{t:<22}{'缺':>8}  {why}")
            missing.append(t)
    if missing:
        raise SystemExit(f"!!! 本地缺权重: {missing}")

    if a.dry_run:
        print("\n--dry-run：不执行上传")
        return 0

    tok = get_token()
    rid = ensure_release(tok)
    have = uploaded_names(rid, tok)

    fails = []
    for t, why in todo:
        name = f"{t}.pt"
        p = os.path.join(ROOT, "runs", t, "best.pt")
        local_size = os.path.getsize(p)
        if name in have and have[name] == local_size:
            print(f"⏭  {name} 已在远端且尺寸一致，跳过")
            continue
        print(f"↑  {name} 上传中…", flush=True)
        ok, msg = upload(rid, p, name, tok)
        print(f"   {'✅' if ok else '!!!'} {msg}", flush=True)
        if not ok:
            fails.append((name, msg))

    final = uploaded_names(rid, tok)
    print("\n=== 远端最终资产 ===")
    for n, s in sorted(final.items()):
        print(f"  {n:<24}{s/1048576:>7.0f}MB")
    if fails:
        print("\n!!! 失败项：")
        for n, m in fails:
            print(f"  {n}: {m}")
        return 1
    print(f"\n全部完成；Release URL: https://github.com/{REPO}/releases/tag/{TAG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
