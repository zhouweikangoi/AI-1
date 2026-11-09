"""关系层前置探针：在 valid 上拟合 10x10 线性共现矩阵 W，5 折 CV 测增益。

    logits' = logits + sigmoid(logits) @ W.T

W=0 时恒等。这里用 valid 标签**拟合** W（真实训练时 W 在 train 上拟合），
再 5 折 CV 评估 —— 如果连"用 valid 标签最优拟合 W"都拿不到增益，
那么训练侧加关系层就只剩下"骨干特征重组"这一条极弱的理由。

两种自由度分别测：
  A. 满 W（100 参数）
  B. 单参数 W[c8, c4]（c4=1 -> c8=1 条件共现 0.499，最强的一条）
  C. 上三角 9x9（36 参数，去掉 No Finding 与自环）
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "code"))
import triple_enum as T

torch.set_num_threads(4)
NC = 10
MEMBERS = {
    "v72@320": "v72_cnxT_320_ema_auc_s33",
    "v7@320": "v7_cnxT_320_light",
    "v31@384": "v31_384ema_auc",
}


def fit_w(LO, Y, mask, iters=400, lr=0.05, wd=1e-3):
    """在给定样本上拟合 W（mask 是 10x10 bool，控制哪些项可学）。"""
    lo = torch.tensor(LO, dtype=torch.float32)
    y = torch.tensor(Y, dtype=torch.float32)
    W = torch.zeros(NC, NC, requires_grad=True)
    opt = torch.optim.Adam([W], lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        p = torch.sigmoid(lo)
        out = lo + p @ (W * mask).T
        # 用不加 pos_weight 的 BCE：AUC 只关心排序，pos_weight 会放大尾部
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y)
        loss = loss + wd * (W * mask).pow(2).sum()
        loss.backward()
        opt.step()
    return (W * mask).detach()


def apply_w(LO, W):
    lo = torch.tensor(LO, dtype=torch.float32)
    with torch.no_grad():
        return (lo + torch.sigmoid(lo) @ W.T).numpy()


def main():
    d = T.load_all()
    Y = list(d.values())[0][1]
    masks = {
        "A_full": torch.ones(NC, NC),
        "B_single_c4->c8": torch.zeros(NC, NC).index_put_(
            (torch.tensor([7]), torch.tensor([3])), torch.tensor(1.0)),
        "C_offdiag": (1.0 - torch.eye(NC)),
    }

    print(f"{'member':>10} {'variant':>18} {'base':>8} {'fit_all':>8} {'cv5':>8} "
          f"{'cv_delta':>9} {'c8 base':>8} {'c8 cv':>7}")
    for name, tag in MEMBERS.items():
        if tag not in d:
            print(f"  !! 缺 {tag}")
            continue
        LO = d[tag][0]
        base = T.macro_auc(Y, torch.sigmoid(torch.tensor(LO)).numpy())[0]
        c8b = T.fast_auc(Y[:, 7], torch.sigmoid(torch.tensor(LO[:, 7])).numpy())
        for vname, mask in masks.items():
            W = fit_w(LO, Y, mask)
            fit_all = T.macro_auc(Y, torch.sigmoid(torch.tensor(apply_w(LO, W))).numpy())[0]
            # 5 折 CV：4 折拟合 → 1 折评估，OOF 拼起来
            rng = np.random.default_rng(0)
            perm = rng.permutation(len(Y))
            folds = np.array_split(perm, 5)
            oof = np.zeros_like(LO)
            for f in range(5):
                tr = np.concatenate([folds[j] for j in range(5) if j != f])
                te = folds[f]
                Wf = fit_w(LO[tr], Y[tr], mask)
                oof[te] = apply_w(LO[te], Wf)
            cv = T.macro_auc(Y, torch.sigmoid(torch.tensor(oof)).numpy())[0]
            c8cv = T.fast_auc(Y[:, 7], torch.sigmoid(torch.tensor(oof[:, 7])).numpy())
            print(f"{name:>10} {vname:>18} {base:8.4f} {fit_all:8.4f} {cv:8.4f} "
                  f"{cv-base:+9.4f} {c8b:8.4f} {c8cv:7.4f}")


if __name__ == "__main__":
    main()
