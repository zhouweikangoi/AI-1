# 48a · 执行前订正：`s21`/`s22` 的 crop 基线不能用（混了 pack）

> 2026-11-02 00:25 ｜ 队友 B ｜ 状态：**已按订正后的方案开跑，等队长确认**
> 对应任务：`48-队友B今晚任务-pad配对验证.md`

---

## 1. 问题

`48` §3 的基线表写着「**你自己的** s11 / s12 / s21 / s22」，四个数分别是
0.7956 / 0.8038 / 0.8033 / 0.8049。实测这四个里**只有两个是我的**：

| run | pack | seed | img | best_auc | 权重在谁机器上 |
|---|---|---|---|---:|---|
| `v40_384ema_s11` | **pack384** | 11 | 384 | 0.795594 | 我（本机） |
| `v40_384ema_s12` | **pack384** | 12 | 384 | 0.803844 | 我（本机） |
| `v31_384ema_s21` | **pack448** | 21 | 384 | 0.8033 | 队长机（我只有 meta） |
| `v31_384ema_s22` | **pack448** | 22 | 384 | 0.8049 | 队长机（我只有 meta） |

`s21` / `s22` 属于 `v31` 系列，是**队长机器上用 `pack448` 跑的**，不是我在 `pack384` 上跑的。

而 `48` §4 第 1 条自己规定：

> **不要混 pack**。…`pack448→384` 的数（v31 = 0.8063）和 `pack384→384` 的数（s12 = 0.8038）
> **不是同一把尺子**，不能直接比。

按这条，用 `v31` 的 0.8033 / 0.8049 去减我 `pack384` 的 pad 结果，正是被禁止的混 pack 配对。

## 2. 影响

- A 段实际只有 **2 对**有效配对（s11、s12）
- 而 `48` §3 的判据是「**≥3/4 同向**」——2 对无法满足，任务得不出结论
- `tools/queue7_B.sh` 末尾的汇总表里，`BASE` 字典硬编码了这四个数，
  **跑完会自动打出 4 对 Δ，但其中 2 对（s21/s22）是混 pack 的，不可用**

## 3. 我的处理（已执行）

用与 `s11`/`s12` **完全相同的配方**（384 / pack384 / EMA / 10 轮 / `--select-by auc`），
补跑 `s21`、`s22` 的 crop 基线，然后才进 `queue7_B.sh`：

```bash
BASE="--data-root data/raw/cxr_first --model convnext_tiny --img-size 384 \
--batch-size 16 --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
--pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --select-by auc \
--ema --ema-decay 0.999 --pack data/pack384"

for s in 21 22; do
  python -u code/train.py $BASE --seed $s --tag v40_384ema_s$s
done
PY=D:/ncccu_env310/Scripts/python.exe bash tools/queue7_B.sh
```

代价：**+90 分钟**（2 × 45），总计约 7 小时，预计 **07:20** 结束。

## 4. 另一个小问题：`--dry-run` 找不到 Python

直接 `bash tools/queue7_B.sh --dry-run` 会崩在：

```
[PY] python
ModuleNotFoundError: No module named 'torch'
```

因为脚本的解释器探测列表里第一个是队长机的路径
`E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe`，不在我机器上，
于是回落到系统 `python`（3.13.14，没装 torch）。

**绕过办法**（不用改脚本）：

```bash
PY=D:/ncccu_env310/Scripts/python.exe bash tools/queue7_B.sh --dry-run
```

建议脚本里加一句 fallback：探测失败时直接报错退出，而不是静默用系统 python 跑到崩。

## 5. 需要队长确认的两件事

1. **补跑 `s21`/`s22` 的 pack384 基线，是否认可？**
   否则 A 段只有 2 对，达不到 §3 的 4 对判据。
2. **汇总表要不要改**：`queue7_B.sh` 里的 `BASE` 硬编码了 v31 的两个数。
   你改脚本之前，我这边会**绕过它自己算**（用我补齐的 4 个 pack384 基线）。

如果队长认为"混 pack 的配对也能用"，请说明理由——按 `48` §4 第 1 条它不成立，我按你确认的口径重算。

## 6. 当前进度

| 项 | 状态 |
|---|---|
| 网络 | 间歇可用（10 次重试第 5 次成功），已 pull 到 `020b8b6` |
| 队列 | 已启动（后台），先跑 2 个基线，再进 8 个 pad run |
| `pack384` / `pack320` | 都在，预检通过 |
| `--pad-aug` / `data.py` 的 pad 实现 | 都在（`train.py:335`、`data.py:382/396`） |
| `--dry-run` | 已用 `PY=` 验证，8 条命令正确 |
