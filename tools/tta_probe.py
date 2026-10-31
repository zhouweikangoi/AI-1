"""TTA 探针：在 valid 上做「同模型 + hflip」的配对检验。

为什么放在 valid 而不是五折 OOF
------------------------------
五折 OOF 的分辨力是 0.001–0.002，本来是判 TTA 的正确场所，但仓库**一个 `.pt` 都没有**
（五折权重从未入库），重训 5 折要 3 小时。

而 valid 的问题是**绝对分 sd 0.0160**（859 Study，136 患者）。所以这里不做绝对值比较，
只做**配对**：同一个 checkpoint、同一批图、同一条解码通路，唯一差别是前向时多一次 hflip。
配对差值的 sd 远小于绝对值 sd（历史数据：同模型不同 seed 的成对差值 sd 是 0.0087）。

⚠️ 边界：valid 只有 136 名患者，患者级 cluster bootstrap 的重采样单位是患者而非 Study，
所以 CI 会比按 Study 重采样更宽 —— 这是刻意保守。

用法：
    python tools/tta_probe.py --ckpt runs/v7_cnxT_320_light/best.pt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from data import CLASS_NAMES, XrayDataset          # noqa: E402
from predict import get_val_fast, load_models     # noqa: E402
from xray_io import read_image_sized              # noqa: E402


@torch.inference_mode()
def run(ckpt, data_root, split, amp=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, sizes, metas, device = load_models(ckpt, device, amp=amp)
    size = max(sizes)
    ds = XrayDataset(data_root, split=split, size=size, train=False)
    items = [(ds.img_root / rel, sid, lab) for rel, sid, lab in ds.rows]
    n = len(items)
    print(f"[{split}] {n} 张图 / {len({s for _, s, _ in items})} Study | size={size}")

    p_raw = np.zeros((n, 10), np.float32)
    p_tta = np.zeros((n, 10), np.float32)
    y = np.zeros((n, 10), np.float32)
    sid = np.empty(n, dtype=object)

    # 患者级 bootstrap 的重采样单位是 Subject_id（不是 Study）。
    # ⚠️ 不能用文件名 split("_") 推导 —— 路径里第一个 "_" 之前是目录，
    # 会把所有图映射成同一个"患者"，bootstrap 退化成 1500 次相同结果（sd=0）。
    import pandas as pd
    meta = pd.read_csv(Path(data_root) / f"{split}.csv",
                       usecols=["Subject_id", "Study_id"], dtype=str)
    s2p = dict(zip(meta["Study_id"], meta["Subject_id"]))
    print(f"[患者] {len(set(meta['Study_id']))} Study → {meta['Subject_id'].nunique()} 名患者")
    tf = get_val_fast(size)
    t0 = time.perf_counter()
    use_amp = amp and device.type == "cuda"

    with torch.amp.autocast("cuda", enabled=use_amp):
        for i, (path, s, lab) in enumerate(items):
            img = read_image_sized(Path(path), target=size)
            if img is None:
                raise RuntimeError(f"读不到 {path}")
            x = tf(img).unsqueeze(0).to(device, non_blocking=True)
            xf = torch.flip(x, dims=[-1])          # 水平翻转（通道维不变）
            assert x.shape == xf.shape, (x.shape, xf.shape)
            acc_r = acc_t = None
            for m in models:
                pr = torch.sigmoid(m(x).float())
                pt = torch.sigmoid(m(xf).float())
                acc_r = pr if acc_r is None else acc_r + pr
                acc_t = pt if acc_t is None else acc_t + pt
            p_raw[i] = (acc_r / len(models))[0].cpu().numpy()
            p_tta[i] = ((acc_r + acc_t) / (2 * len(models)))[0].cpu().numpy()
            y[i] = lab
            sid[i] = s
            if (i + 1) % 300 == 0 or i + 1 == n:
                el = time.perf_counter() - t0
                print(f"  {i+1}/{n}  {el:.0f}s  ({(i+1)/el:.1f} 张/s)")
    sid = sid.astype(str)
    pid = np.array([s2p.get(s, s) for s in sid])   # 缺失时退化成 Study 级（保守）
    return p_raw, p_tta, y, sid, pid


def to_study(p, y, sid):
    u, inv = np.unique(sid, return_inverse=True)
    P = np.zeros((len(u), 10)); Y = np.zeros((len(u), 10)); c = np.zeros(len(u))
    np.add.at(P, inv, p.astype(np.float64))
    np.add.at(Y, inv, y)
    np.add.at(c, inv, 1.0)
    return P / c[:, None], (Y > 0).astype(np.float64), u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", default=str(ROOT / "data/raw/cxr_first"))
    ap.add_argument("--split", default="valid")
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    ap.add_argument("--boot", type=int, default=1500)
    args = ap.parse_args()

    p_raw, p_tta, y, sid, pid = run(args.ckpt, args.data_root, args.split, args.amp)

    # 一致性自检：raw 通路必须与已入库缓存逐位可比，否则说明本脚本与唯一通路不一致
    print("\n[自检] 概率层 raw vs TTA 相关系数 %.6f" % np.corrcoef(
        p_raw.ravel().astype(np.float64), p_tta.ravel().astype(np.float64))[0, 1])
    print("[自检] 平均绝对差 %.6f（hflip 确实改变输出，0.02 量级属正常）"
          % np.abs(p_raw - p_tta).mean())

    # 与已入库缓存对拍：证明本脚本的 raw 通路 == 唯一通路（predict.py 的 predict_file_ens）
    tag = Path(args.ckpt.split(",")[0]).parent.name
    cached = ROOT / "runs" / ".cache_valid_pred" / f"{tag}_{args.split}_fp16.npz"
    if cached.exists():
        zc = np.load(cached)
        if zc["p"].shape == p_raw.shape:
            dmax = float(np.abs(zc["p"] - p_raw).max())
            print(f"[自检] 与缓存 {cached.name} 对拍：max|Δp| = {dmax:.2e}"
                  f"  {'✅ 同一通路' if dmax < 1e-5 else '⚠️ 通路不一致，AUC 不可直接比'}")
            # 用缓存的 p 做 AUC，保证与历史数字同源
            p_raw = zc["p"]
        else:
            print(f"[自检] 缓存形状 {zc['p'].shape} 与本次 {p_raw.shape} 不同，跳过对拍")
    else:
        print(f"[自检] 无缓存 {cached.name}，跳过对拍")

    P_raw, Y, u = to_study(p_raw, y, sid)
    P_tta, _, _ = to_study(p_tta, y, sid)
    # 患者 id 映射到 Study（同一患者的多个 Study 要一起重采样）
    sid2pid = {}
    for s, p in zip(sid, pid):
        sid2pid[s] = p
    upid = np.array([sid2pid[s] for s in u])

    a_raw = [roc_auc_score(Y[:, k], P_raw[:, k]) for k in range(10)]
    a_tta = [roc_auc_score(Y[:, k], P_tta[:, k]) for k in range(10)]

    print("\nidx  类名             raw       TTA       Δ")
    for k in range(10):
        print("%d    %-13s %.4f   %.4f   %+.4f"
              % (k, CLASS_NAMES[k], a_raw[k], a_tta[k], a_tta[k] - a_raw[k]))
    m_raw, m_tta = float(np.mean(a_raw)), float(np.mean(a_tta))
    print("\nmacro  %.6f   %.6f   %+.6f" % (m_raw, m_tta, m_tta - m_raw))

    # 患者级 cluster bootstrap（同一患者的 Study 整体进出）
    rng = np.random.default_rng(42)
    pats = np.unique(upid)
    idx_by_pat = {p: np.where(upid == p)[0] for p in pats}
    dm = []
    for _ in range(args.boot):
        pick = rng.choice(pats, len(pats), replace=True)
        ii = np.concatenate([idx_by_pat[p] for p in pick])
        Yb = Y[ii]
        try:
            br = [roc_auc_score(Yb[:, k], P_raw[ii, k]) for k in range(10)]
            bt = [roc_auc_score(Yb[:, k], P_tta[ii, k]) for k in range(10)]
        except ValueError:
            continue
        dm.append(np.mean(bt) - np.mean(br))
    dm = np.array(dm)
    lo, hi = np.percentile(dm, [2.5, 97.5])
    print("macro Δ 患者级 bootstrap: 观测 %+.6f  CI [%+.4f, %+.4f]  "
          "P(>0)=%.1f%%  sd=%.4f  有效B=%d"
          % (m_tta - m_raw, lo, hi, (dm > 0).mean() * 100, dm.std(), len(dm)))
    pos = sum(1 for k in range(10) if a_tta[k] > a_raw[k])
    print("逐类同向：%d/10 类为正" % pos)


if __name__ == "__main__":
    main()
