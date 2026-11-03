#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T3（--aux-orient）ckpt 的官方 valid 缓存生成器。

为什么需要
----------
T3 与 T2 同属「CE 辅助头」机制，ckpt 都比普通 ckpt 多三层
（`view_emb` / `view_film` / `aux_head`）。`code/predict.py:load_model()`
只在 `meta["args"]["view_cond"]` 为真时才重建这三层，所以 `--aux-orient`
训出来的 ckpt 直接加载会 `unexpected keys`。

队员B 的 `runs/valid_t2_local.py` 解决了 T2（`--aux-view`）这一路，
但 T3 不能直接套用，原因有两条，都会导致它崩：

1. `need_view = view_cond or aux_view > 0` —— T3 的 `aux_view` 是 0.0，
   `aux_orient` 是 0.2，于是它判定「不需要重建」→ 走原函数 → unexpected keys。
2. 即使强行重建，她的代码把 `aux_view=True` 固定、`n_aux` 缺省 = `len(VIEW_POSITIONS)=5`，
   而 T3 的 `aux_head` 是 **3 类**（NA / Recumbent / Erect）→ `aux_head.weight`
   形状 5x768 vs 3x768，`load_state_dict` 直接 size mismatch。

所以本文件把这两点参数化：`n_aux = len(ORIENTATIONS) if aux_orient > 0 else len(VIEW_POSITIONS)`，
其余（摘三层前断言 FiLM 全零、走 `cache_valid_pred.main()`）逐行照抄她的做法。
**不改 `code/` 任何文件**，只是本地分析包装。

判据背景（`90` 号）
------------------
队员B 已证：辅助头类机制在内部折 OOF 上是 +0.001~+0.002，到官方 valid 变 −0.005~−0.011，
两个家族（T1 MIL / T2 体位头）形状一致。她明确建议 T3 **不走 OOF 过闸，直接按官方 valid 判**。
本文件就是那条判据的执行工具。

用法
----
    python runs/valid_t3_local.py --ckpt runs/v88_orient_fold0/best.pt --tag v88_orient_fold0
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in ("code", "tools", "runs"):
    sys.path.insert(0, str(ROOT / _p))

import predict as _pred                                    # noqa: E402
from data import ORIENTATIONS, VIEW_POSITIONS, set_norm     # noqa: E402
from model import add_view_cond                             # noqa: E402

_ORIG = _pred.load_model


def _patched_load_model(ckpt: Path, device=None, amp: bool = True):
    ckpt = Path(ckpt)
    meta = json.loads(ckpt.with_name("meta.json").read_text("utf-8"))
    ma = meta["args"]

    aux_o = float(ma.get("aux_orient") or 0)
    aux_v = float(ma.get("aux_view") or 0)
    if not (bool(ma.get("view_cond")) or aux_v > 0 or aux_o > 0):
        # 普通 ckpt：完全走原函数，零风险
        return _ORIG(ckpt, device, amp=amp)

    n_aux = len(ORIENTATIONS) if aux_o > 0 else len(VIEW_POSITIONS)

    _nm, _ns = set_norm(ma.get("norm", "imagenet"))
    _pred._VF_CACHE.clear()
    _pred._TF_CACHE.clear()
    print(f"[归一化] {ma.get('norm', 'imagenet')} | mean={_nm} std={_ns}")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _pred.replace_head(_pred.build_model(ma["model"], False), ma["model"])
    model = add_view_cond(
        model,
        n_view=len(VIEW_POSITIONS),
        emb=int(ma.get("view_emb", 64)),
        aux_view=True,
        n_aux=n_aux,
    )
    model = model.to(device)
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    try:
        model.load_state_dict(sd)
    except RuntimeError as e:
        mk = model.state_dict().keys()
        print("[!!] 加载失败，键差异：")
        print("     模型有但 ckpt 没有：", sorted(set(mk) - set(sd))[:8])
        print("     ckpt 有但模型没有：", sorted(set(sd) - set(mk))[:8])
        raise e

    # 辅助头模式（训练时 vp 传 None → FiLM 保持恒等、梯度为 0）：
    # 先断言 FiLM 真没被训练，再把三层摘掉，让 predict_oof 的守卫走"不需要 vp"分支
    if not ma.get("view_cond"):
        mx = model.view_film.weight.abs().max().item()
        if mx != 0.0:
            raise RuntimeError(
                "view_film 非零（|w|max=%.3e）→ FiLM 被训练过，不能当作恒等，"
                "此时推理必须提供真实体位。请先确认训练侧 vp 传入逻辑。" % mx)
        model.view_film = None
        model.view_emb = None
        model.aux_head = None
        print(f"[patch] 辅助头模式（aux_orient={aux_o} / aux_view={aux_v}，n_aux={n_aux}）："
              "已摘除 view_film/view_emb/aux_head（FiLM 恒等，推理不需要体位）")

    model.eval()
    return model, device, ma, meta


if __name__ == "__main__":
    _pred.load_model = _patched_load_model
    print("[patch] load_model 已支持 aux_orient（仅本进程生效，未改 code/）")
    import cache_valid_pred as cvp                          # noqa: E402

    cvp.load_models = _pred.load_models
    cvp.main()
