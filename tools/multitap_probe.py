#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多 tap 拼接探针（快速版）：用 lbfgs + Ridge，几分钟内给出结论。

为什么要多 tap：单 tap 探针全部低于训练头（s3 最好 0.7946 vs 头 0.8075）。
    但 s3(384) + s4(768) + glob(768) 拼接后维度 1920，线性模型能看到跨尺度组合，
    这是**换读出**里唯一还没被否掉的方向：如果它能单独超过 0.8075，
    就不需要 10% 混合那个小打小闹的增益。

liblinear 在 1920 维、18513 样本上单配置就要 10 分钟以上，故改用 lbfgs 与 Ridge。
Ridge 用 ±1 目标，只取排序（AUC 只吃排序，不需要概率标定）。
"""
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from upgrade_member import pool  # noqa: E402


def ma(yt, ys):
    return float(np.mean([roc_auc_score(yt[:, k], ys[:, k]) for k in range(yt.shape[1])
                          if yt[:, k].min() != yt[:, k].max()]))


def main():
    pre = sys.argv[1] if len(sys.argv) > 1 else "runs/.feat/v72"
    tr = np.load(f"{pre}_train@feat.npz")
    va = np.load(f"{pre}_valid@feat.npz")
    utr, _, ytr = pool(tr["sid"], tr["y"].astype(np.float32), tr["s3"])
    uva, _, yva = pool(va["sid"], va["y"].astype(np.float32), va["s3"])

    combos = [["s3"], ["s4"], ["s3", "s4"], ["s3", "s4", "glob"], ["s2", "s3", "s4", "glob"]]
    print(f"{'组合':<22}{'维度':>6}{'方法':>10}{'参数':>8}{'AUC':>12}{'秒':>7}")
    for combo in combos:
        Xtr = np.concatenate([pool(tr["sid"], tr["y"].astype(np.float32), tr[t])[1]
                              for t in combo], 1)
        Xva = np.concatenate([pool(va["sid"], va["y"].astype(np.float32), va[t])[1]
                              for t in combo], 1)
        sc = StandardScaler().fit(Xtr)
        X, V = sc.transform(Xtr), sc.transform(Xva)
        for meth, pname, mk in [
            ("lbfgs", "C=0.01", lambda C=0.01: LogisticRegression(
                C=C, class_weight="balanced", solver="lbfgs", max_iter=400)),
            ("ridge", "a=100", lambda C=100: Ridge(alpha=C)),
        ]:
            t0 = time.time()
            O = np.zeros((len(V), 10))
            for c in range(10):
                y = ytr[:, c]
                if y.min() == y.max():
                    continue
                m = mk()
                m.fit(X, y if meth == "lbfgs" else np.where(y > 0, 1.0, -1.0))
                O[:, c] = m.decision_function(V) if hasattr(m, "decision_function") \
                    else m.predict(V)
            print(f"{'+'.join(combo):<22}{X.shape[1]:>6}{meth:>10}{pname:>8}"
                  f"{ma(yva, O):>12.6f}{time.time() - t0:>7.1f}", flush=True)


if __name__ == "__main__":
    main()
