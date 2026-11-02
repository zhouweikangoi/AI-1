"""AdaBN 探针：把 BN 统计重估到目标域，看域偏移到底有多少是"统计量错位"造成的。

为什么做这个（2026-11-02 晚）
------------------------------
线上 0.7749 之后，有效 gap 已定的 −0.0368，而本地天花板 0.8115
→ 要到 0.79 需要本地 0.8268，**差 +0.0153**。融合、分辨率、增强、容量、
train+valid 全部判负（`50`/`51`/`62`），剩下的只能是**改域适配方式**本身。

而 `51`/`53` 已经把 gap 拆到：体位构造 −0.0135（可算、与候选无关）+
残差 −0.0237（未知）。`53` §1 排掉了全局低层统计（亮度/对比度/尺寸 |d|≤0.20），
§3 排掉了概率校准（对 AUC 恒等）。**唯一还没试的、机理上直接对口的一条是：
BN 的 running_mean/var 是源域（train）的统计量，在目标域上就是错的。**

这就是 AdaBN（Li et al. 2016）：不动任何权重参数、不用任何标签，
只把 BN 的 running 统计量重估到目标域图像上。

**今晚先在"train → valid"上做代理实验**：valid 是被证实的"另一批次"（`33.1` 符号相反），
把它当目标域、标签只用于评测（不参与重估），所以这个实验是**无泄漏**的。
- 若 valid AUC 明显上升（≥ +0.003）→ 机制成立，明天可以在 test 上做同样的事（合规需确认，见下）。
- 若不动或下降 → BN 统计这条也关掉，gap 只剩"标注口径/扫描协议"这类不可操作的解释。

⚠️ 合规判定（2026-11-02 19:15，队员 B `57` 号**已判死**；本条取代此前所有"待确认"措辞）
  `09` 三处原文，任一条都够：
    · §三 第 5 条：**不得**用测试集估计归一化统计量…
    · §三 第 6 条：禁止测试集统计量拟合、**跨样本自适应**；统计量全部冻结
    · §四 #9：**不得用测试/验证集重估**   ← 连 valid 估、套到 test 也违法
  → **AdaBN 的任何推理前重估形态都不合规**，增益再高也写不进提交（第 11 条列为
    "测试集泄漏 → 取消成绩"）。唯一合法形态是"valid 并入训练后重训"= `v42_all`，
    而 `#14` 已把这条判负（机制效应 −0.0002）。
  → 本脚本降级为**机制观察**：Δ 只记录，**不进任何提交决策**。

用法
----
    python tools/bn_adapt.py --tag v31_384ema_auc --size 448
    python tools/bn_adapt.py --tag v7_cnxT_320_light --size 320 --target valid
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from data import XrayDataset, set_norm                      # noqa: E402
from metrics import aggregate_study, macro_auc              # noqa: E402
from predict import load_model                              # noqa: E402


def evaluate(model, loader, device, amp=True):
    """返回 (Study 级 macro-AUC, 图级概率, study_id 列表, 标签)"""
    model.eval()
    ps, ys, sids = [], [], []
    with torch.inference_mode():
        for x, y, sid in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(amp and device.type == "cuda")):
                p = model(x)
            ps.append(torch.sigmoid(p.float()).cpu().numpy())
            ys.append(y.numpy())
            sids.extend(list(sid))
    p = np.concatenate(ps)
    y = np.concatenate(ys)
    y_stu, p_stu = aggregate_study(y, p, sids)
    auc, _ = macro_auc(y_stu, p_stu)
    return auc, p, sids, y


def reset_bn_to_target(model, loader, device, amp=True, passes=1):
    """AdaBN：清零所有 BN 的 running 统计并设 momentum=None（累积平均），
    用目标域图像前向若干遍把统计量重估出来。**不更新任何参数、不用标签。**"""
    bn = [m for m in model.modules()
          if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d,
                            torch.nn.SyncBatchNorm))]
    for m in bn:
        m.reset_running_stats()
        m.momentum = None          # 累积移动平均，与 batch 划分无关
    n = 0
    model.train()                  # 只为了 BN 走 batch 统计；参数无梯度
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.inference_mode():
        for _ in range(passes):
            for x, _y, _sid in loader:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(amp and device.type == "cuda")):
                    model(x)
                n += x.shape[0]
    return len(bn), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="runs/ 下的成员名（含 @epXX 可钉轮次）")
    ap.add_argument("--data-root", default=str(ROOT / "data/raw/cxr_first"))
    ap.add_argument("--target", default="valid", help="目标域 split：valid（代理实验）或 test")
    ap.add_argument("--size", type=int, default=None, help="推理尺寸；默认取 meta 的 img_size")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--passes", type=int, default=1, help="目标域前向遍数（累积平均）")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    base, _, ep = a.tag.partition("@")
    ck = ROOT / "runs" / base / (f"{ep}.pt" if ep else "best.pt")
    if not ck.is_file():
        raise SystemExit(f"!!! 缺权重 {ck}")
    meta = json.loads((ck.parent / "meta.json").read_text("utf-8"))
    ma = meta.get("args", {})
    size = a.size or int(ma.get("img_size") or 320)
    set_norm(ma.get("norm", "imagenet"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, device, ma, _meta = load_model(ck, device=device, amp=True)

    ds = XrayDataset(a.data_root, split=a.target, size=size, train=False)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                        num_workers=a.workers, pin_memory=True)

    print(f"\n=== {a.tag} @{size}px ｜ 目标域 {a.target} ｜ {len(ds)} 图 ===")
    auc0, p0, sids, y = evaluate(model, loader, device)
    print(f"[基线] 用源域(train) BN 统计 → {a.target} Study-AUC = {auc0:.4f}")

    if a.target != "valid":
        print("!!! 目标域不是 valid，没有标签，只能输出概率，无法算 AUC")
    n_bn, n_img = reset_bn_to_target(model, loader, device, passes=a.passes)
    print(f"[AdaBN] 重估 {n_bn} 个 BN 层 ｜ 目标域前向 {n_img} 图 × {a.passes} 遍")
    auc1, p1, _s, _y = evaluate(model, loader, device)
    print(f"[AdaBN] 重估后 → {a.target} Study-AUC = {auc1:.4f}  "
          f"Δ = {auc1 - auc0:+.4f}")

    # 两种统计量各取一半做插值，看是不是"部分适配"更好（域偏移常是部分重叠）
    print("\n[结论] " + ("★ 机制成立：BN 统计错位是域偏移的一部分" if auc1 - auc0 > 0.003
                        else "机制不成立：BN 统计不是主因（或重估量不足）"))

    if a.out:
        np.savez(a.out, p_base=p0, p_adabn=p1, sid=np.array(sids), y=y,
                 auc_base=auc0, auc_adabn=auc1, size=size, tag=a.tag)
        print(f"[保存] {a.out}")


if __name__ == "__main__":
    main()
