"""队友机器自检：环境、数据、折文件、预测缓存四项一次性核对。

用法：
    python tools/selfcheck.py

输出可直接整段粘贴回传。任何一项 FAIL 都不要开始训练——
数据或折文件不一致会让 5 个 fold 的 OOF 无法合并，白跑两小时。
第 4 项（预测缓存）是 2026-10-30 补的：当时发现 5 个
`*_valid_fp16.npz` 的字节头是 `Subject_`，实际是误写进去的 submission CSV，
`np.load` 直接抛 UnpicklingError，却一直到跑融合评估才暴露。
"""
import hashlib
import sys
from pathlib import Path

PACK = Path("data/pack320")
CV = Path("runs/cv")

ok = True


def mark(cond, msg):
    global ok
    print(("  [OK]   " if cond else "  [FAIL] ") + msg)
    if not cond:
        ok = False


def head_tail_hash(p: Path, n: int = 1 << 20) -> str:
    """首尾各取 1MiB 做指纹：8.7GB 全量 md5 要 1~2 分钟，首尾足够发现截断/换文件。"""
    h = hashlib.sha256()
    size = p.stat().st_size
    with open(p, "rb") as f:
        h.update(f.read(n))
        if size > n:
            f.seek(max(size - n, 0))
            h.update(f.read(n))
    h.update(str(size).encode())
    return h.hexdigest()[:16]


print("=" * 62)
print("1/4 环境")
print("=" * 62)
try:
    import torch
    import torchvision
    import numpy
    import pandas
    print(f"  python      {sys.version.split()[0]}")
    print(f"  torch       {torch.__version__}  (cuda {torch.version.cuda})")
    print(f"  torchvision {torchvision.__version__}")
    print(f"  numpy       {numpy.__version__}")
    print(f"  pandas      {pandas.__version__}")
    mark(sys.version_info[:2] == (3, 10), "Python 3.10（3.11+ 可能有兼容问题）")
    mark(torch.__version__.startswith("2."), "torch 2.x")
    mark(torch.cuda.is_available(), "CUDA 可用")
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        vram = prop.total_memory / 2**30
        print(f"  GPU         {prop.name}  {vram:.1f} GiB")
        if vram < 7.0:
            print("  >> 显存 < 7GiB：把 --batch-size 改成 8，其余参数不要动")
        else:
            print("  >> 显存足够：用 --batch-size 16")
except Exception as e:
    mark(False, f"导入失败 {e}")

print()
print("=" * 62)
print("2/4 数据")
print("=" * 62)


def npy_meta(p: Path):
    import numpy as np
    with open(p, "rb") as f:
        ver = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, ver)
    return shape, dtype


# train.npy 只校 shape/dtype/量级：自己打包出来的文件头和预分配空间可能差几 MB，
# 但 (30344, 320, 320, 3) uint8 这个形状是不可变的硬约束。
EXPECT_SHAPE = {"train.npy": (30344, 320, 320, 3),
                "test.npy": (2218, 320, 320, 3),
                "valid.npy": (1422, 320, 320, 3)}
for name in ["train.npy", "train_index.csv", "test.npy", "valid.npy"]:
    p = PACK / name
    if not p.exists():
        mark(False, f"缺 {p}")
        continue
    sz = p.stat().st_size
    if name.endswith(".npy"):
        try:
            shape, dtype = npy_meta(p)
            mark(tuple(shape) == EXPECT_SHAPE[name],
                 f"{name}  shape={tuple(shape)} dtype={dtype}  {sz/2**30:.2f} GiB")
        except Exception as e:
            mark(False, f"{name} 无法读取 {e}")
    else:
        print(f"  [--]   {name}  {sz:,} 字节  {head_tail_hash(p)}")

if (PACK / "train_index.csv").exists():
    try:
        import pandas as pd
        idx = pd.read_csv(PACK / "train_index.csv", encoding="utf-8-sig",
                          keep_default_na=False,
                          dtype={"Subject_id": str, "Study_id": str,
                                 "Predict_class": str})
        n_study = idx.Study_id.nunique()
        n_pat = idx.Subject_id.nunique()
        print(f"  索引        {len(idx)} 图 / {n_study} Study / {n_pat} 患者")
        mark(len(idx) == 30344, "索引行数 = 30344")
        mark(n_study == 18513, "Study 数 = 18513")
        mark(n_pat == 11055, "患者数 = 11055")
    except Exception as e:
        mark(False, f"索引读取失败 {e}")

print()
print("=" * 62)
print("3/4 折文件（必须与我这边 sha 一致）")
print("=" * 62)
EXPECT = {3: ("3386beb8", 3702), 4: ("849c1e57", 3702)}
import numpy as np
for k, (sha_want, n_study_want) in EXPECT.items():
    f = CV / f"fold{k}.npz"
    if not f.exists():
        mark(False, f"缺 {f}")
        continue
    z = np.load(f)
    va = z["valid_rows"]
    sha = hashlib.sha1(np.ascontiguousarray(va).tobytes()).hexdigest()[:8]
    mark(sha == sha_want, f"fold{k} valid_rows sha={sha}（要求 {sha_want}）")
    print(f"         训练 {len(z['train_rows'])} 图 / 验证 {len(va)} 图")

print()
print("=" * 62)
print("4/4 预测缓存（runs/.cache_valid_pred，缺目录不算错）")
print("=" * 62)
CACHE = Path("runs/.cache_valid_pred")
if not CACHE.is_dir():
    print("  [--]   没有缓存目录，跳过（只有做融合评估时才需要）")
else:
    n_ok = 0
    bad = []
    for f in sorted(CACHE.glob("*_valid_fp16.npz")):
        try:
            z = np.load(f, allow_pickle=True)
        except Exception as e:
            # 最常见：被 submission CSV 覆盖。文件头是 "Subject_" 而不是 "PK"。
            with open(f, "rb") as fh:
                head = fh.read(8)
            bad.append(f"{f.name}（头={head!r}，{type(e).__name__}）")
            continue
        need = {"p", "y", "sid"}
        miss = need - set(z.files)
        if miss:
            bad.append(f"{f.name}（缺键 {sorted(miss)}）")
        else:
            n_ok += 1
    mark(not bad, f"缓存 {n_ok} 个有效" + (f"，{len(bad)} 个损坏" if bad else ""))
    for b in bad:
        print(f"         损坏：{b}")
        print("         → 这是缓存，删掉重跑推理即可，不影响任何历史结论")

print()
print("=" * 62)
print("结论：" + ("全部通过，可以开始训练" if ok else "存在 FAIL，先解决再训练"))
print("=" * 62)
