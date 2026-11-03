#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""临时出数：让 predict_oof 能加载 --aux-view 训出来的 ckpt。

为什么需要这个
--------------
`--aux-view 0.2` 训出的 ckpt 多三个参数（view_emb / view_film / aux_head），
而 `code/predict.py:load_model()` 只在 `meta["args"]["view_cond"]` 为真时才重建这层结构：

    if ma.get("view_cond"):
        model = add_view_cond(...)

T2 的 `view_cond` 是 None、`aux_view` 是 0.2 → 不重建 → `load_state_dict(strict=True)`
直接 `unexpected keys` 崩掉。队长补丁（`68a` §4）在 11/4 11:30 前才推，
但 `68` §3.2 要 09:00 出 OOF 表，中间有 2.5 小时空档。

本文件用 monkey-patch 补上这一个条件判断，**不改 code/ 下任何文件**
（遵守 `68` §7「代码只有一份，禁止各写一份」——这只是本地分析包装，不进提交通路）。

与原函数的唯一差异
------------------
    - if ma.get("view_cond"):
    + if ma.get("view_cond") or float(ma.get("aux_view") or 0) > 0:

其余逐行照抄 `code/predict.py:42-70`。对 `aux_view=0` 的普通 ckpt，走原函数，行为完全不变。

作废条件
--------
队长补丁 push 后，本文件即可删除；届时用 `tools/predict_oof.py` 出数，
并与本文件的产物对拍（应逐位相同，`max|Δp| == 0`）。

用法（参数与 predict_oof 完全一致）
------------------------------------
    python runs/oof_t2_local.py --fold runs/cv/fold0.npz \
        --ckpt runs/t2_auxview_fold0/best.pt --out runs/cv/oof_t2_fold0.npz
"""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tools"))

import predict as _pred  # noqa: E402
from data import VIEW_POSITIONS, set_norm  # noqa: E402
from model import add_view_cond  # noqa: E402

_ORIG = _pred.load_model


def _patched_load_model(ckpt: Path, device=None, amp: bool = True):
    ckpt = Path(ckpt)
    meta = json.loads(ckpt.with_name("meta.json").read_text("utf-8"))
    ma = meta["args"]

    need_view = bool(ma.get("view_cond")) or float(ma.get("aux_view") or 0) > 0
    if not need_view:
        # 普通 ckpt：完全走原函数，零风险
        return _ORIG(ckpt, device, amp=amp)

    # ---- 以下照抄 code/predict.py:45-70，只保留 need_view 分支 ----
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
        aux_view=float(ma.get("aux_view") or 0) > 0,
    )
    model = model.to(device)
    sd = torch.load(ckpt, map_location=device, weights_only=True)
    try:
        model.load_state_dict(sd)
    except RuntimeError as e:
        # 不静默：把缺/多的键打出来再抛，便于判断是不是又换结构了
        mk = model.state_dict().keys()
        print("[!!] 加载失败，键差异：")
        print("     模型有但 ckpt 没有：", sorted(set(mk) - set(sd))[:8])
        print("     ckpt 有但模型没有：", sorted(set(sd) - set(mk))[:8])
        raise e

    # ---- 关键：aux_view 模式下把无用层摘掉 ----
    # `train.py:631` 明确写着「只开辅助头时传 None（FiLM 保持恒等）」，
    # 实测 view_film.weight / bias 全为 0（初始化即 0，且 vp=None 时不被调用 → 梯度为 0）。
    # 所以推理也不需要体位；把三层摘掉后，`predict_oof` 的守卫
    # （getattr(m,'view_film',None) is not None → 要求 vp）就会走正确分支。
    # 这正是 `68a` §4 说的「守卫改成只看 needs_vp」的等价实现。
    if float(ma.get("aux_view") or 0) > 0 and not ma.get("view_cond"):
        mx = model.view_film.weight.abs().max().item()
        if mx != 0.0:
            raise RuntimeError(
                "view_film 非零（|w|max=%.3e）→ FiLM 被训练过，不能当作恒等，"
                "此时推理必须提供真实体位。请先确认训练侧 vp 传入逻辑。" % mx)
        model.view_film = None
        model.view_emb = None
        model.aux_head = None
        print("[patch] aux_view 模式：已摘除 view_film/view_emb/aux_head（FiLM 恒等，推理不需要体位）")

    model.eval()
    return model, device, ma, meta


def main():
    _pred.load_model = _patched_load_model
    print("[patch] load_model 已支持 aux_view（仅本进程生效，未改 code/）")
    import predict_oof
    predict_oof.main()


if __name__ == "__main__":
    main()
