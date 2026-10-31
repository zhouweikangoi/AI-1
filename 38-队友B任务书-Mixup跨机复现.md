# 38 · 队友 B 任务书：Mixup 跨机独立复现

> 2026-10-31 20:10 ｜ 预计 3 小时（4 个 run，你机器 35–50 分钟/次）
> 触发：`36` 号诊断出「本地单次尺子 0.0119，所有候选效应 0.003」之后，
> 唯一还有量级空间、且规则明确允许的机制是 **Mixup**（台账第 1151 行我们自己标注过"从未做过"）。

---

## 0. 一句话

在你机器上跑 **1 个对照 + 3 个 Mixup**，用**你机内的配对 Δ** 判断 Mixup 是否真有收益。
我这边同时跑 4 个。**两边独立、同号，才算可信。**

---

## 1. 为什么必须是你跑（不是重复劳动）

| 理由 | 依据 |
|---|---|
| 跨机有 0.0035 量级的系统差异 | `27` 号：同一份 v7 权重，你机器推理 0.800780，我 0.804270 |
| 单机 4 对配对全正，可能是我机器/驱动的偶然 | 0.003 级别的效应，正是最容易跨机翻向的量级 |
| 今天的 σ=0.0053 只有 3 个自由度 | 只有多台机器 × 多个 seed 才能把 σ 估准 |

⚠️ **绝对分数不要和我比**（差 0.0035，比要测的效应还大）。
**只做你机内的配对**：`mixup(seed) − 对照(seed)`。

---

## 2. 前置（10 分钟）

```bash
cd <你的项目路径>
git pull            # 拉到合规闸门那一版
```

**两件事会变，先知道**：

1. `--select-by view` **已经不能用了**，会直接
   `error: argument --select-by: invalid choice: 'view'`。
   这是故意的：它按 test 体位构成选 ckpt，违反规则第 5 条「测试集不得用于 checkpoint 选择」。
   **如果你本地有旧脚本带这个参数，删掉它。**默认值 `auc` 就是合规口径。
2. `--view-match test` 会 `SystemExit` + 打印规则原文。同理。

如果你的机器还没有 pack320：

```bash
python tools/make_pack.py --data-root data/raw/cxr_first --out data/pack320 --size 320
# 你上次反馈约 11 分钟
```

---

## 3. 四个 run（配方逐字照抄 v7，只多一个 `--mixup`）

`COMMON` 部分**一个字都不要改**——lr / cap / dropout / epochs 动了，配对就失效了。

```bash
COMMON="--data-root data/raw/cxr_first --model convnext_tiny --img-size 320 \
--batch-size 16 --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
--pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --pack data/pack320 --select-by auc"

# ① 对照（无 mixup）—— 这是你机内的锚点，必须现跑，不能拿历史数字顶
python code/train.py $COMMON --seed 42 --tag b39_ctrl_s42

# ②③④ Mixup，alpha=0.4，seed 42 / 1 / 2
python code/train.py $COMMON --seed 42 --mixup 0.4 --tag b39_mixup_s42
python code/train.py $COMMON --seed 1  --mixup 0.4 --tag b39_mixup_s1
python code/train.py $COMMON --seed 2  --mixup 0.4 --tag b39_mixup_s2
```

**alpha 为什么是 0.4**：实现里 `lam = max(lam, 1-lam)`（保证原样本主导）。
α=0.2 时平均只混进约 5%，效应本来就测不出；α=0.4 约 13%。**别自己调大调小**——
要测的是"这一个开关"的效应，不是找最优 alpha。

**跑不动就砍**：时间不够时最低配置是 ① + ②③（1 对照 + 2 Mixup）。

---

## 4. 判据（我会把这套口径焊进工具，你先手算也行）

三个配对：

```
Δ₁ = b39_mixup_s42  − b39_ctrl_s42
Δ₂ = b39_mixup_s1   − b39_ctrl_s42
Δ₃ = b39_mixup_s2   − b39_ctrl_s42
```

- 门槛 = `2 · std(Δ₁..Δ₃)`（`31` 号算法；3 个样本的 std 很粗，所以**只看方向和量级，别抠小数**）
- **三个 Δ 同号** 且 |mean| ≥ 门槛 → 你这边判"Mixup 有效"
- 方向打散 → 判"噪声内"，与我这边的 4 个配对一起看

我这边的 4 对是：`v29_mixup_s42`↔`v7`、`_s1`↔`v22_v7seed1`、`_s2`↔`v22_v7seed2`、`_s3`↔`v22_v7seed3`。
**我们两边的 Δ 不是同一批模型**，只能比"符号与量级是否一致"，不能相加求平均。

---

## 5. 明确不做

| 不做 | 原因 |
|---|---|
| `--select-by view` | 已禁用，且违规 |
| `--view-match test` | 已禁用，违规（严重档：取消成绩并公示） |
| 拿 `0.800780` 当对照锚点 | 那是**跨机推理**同一个 v7 权重的结果，不是你自己训的模型，配对不成立 |
| 把绝对分数与我的 `0.8043` 比 | 跨机差 0.0035，比效应还大 |
| 调 alpha / 加 EMA / 换 cap | 会毁掉单变量 |
| 用 test.csv 的任何统计量做加权 | 规则第 5 条 |

---

## 6. 交付（一份 md + 三个数就够）

```
38a-Mixup跨机复现.md
- 三个 run 的 tag、best_auc、best epoch
- Δ₁ Δ₂ Δ₃、std、门槛、判定
- 逐类表（10 类的 Δ）——如果你的 pair_boot.py 已经接了 --per-class，直接跑
- 一句话结论
```

跑完直接 push，我明早合并。

---

## 7. 如果你现在只能做一件事

**先跑 ① 对照 + ② `b39_mixup_s42`**（约 1.5 小时）。
一个配对看不出统计效力，但能立刻回答"你机器上 Mixup 是正还是负"——
如果符号和我这边相反，那这个方向当场就该停，省下后面的 4 个小时。
