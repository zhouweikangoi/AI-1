# 49a · 队友 B：请停掉 pad 队列，改跑 crop 0.75

> 2026-11-02 02:20 ｜ **优先级：高** ｜ 如果你醒来看到这份，先做这一步再干别的
> 原因：pad 已在主机上判死，你现在跑的 8 个 run 会全部作废（约 4 小时）

---

## 1. 为什么停

主机两个 pad run 已出分（`49` 号文档）：

| 配置 | crop | pad | Δ |
|---|---:|---:|---:|
| 320 / pack320 / 无EMA / s42 | 0.8033 | 0.7919 | **−0.0114** |
| 384 / pack448 / EMA / s42 | 0.8063 | 0.8015 | **−0.0048** |

两种分辨率、两种 pack、有无 EMA，**全部同向为负**。逐轮曲线更狠：
pad 在 ep1 领先 +0.009，ep5 后被反超，之后一路落后 → pad 不是修了什么，
而是**删掉了一个真在起作用的正则项**（随机放大）。

所以你正在跑的 `v42_pad384_s11/12/21/22/42` 和 `v43_pad320_*` 已经问不出新东西了。
**能停就停，别浪费 4 小时。**

## 2. 怎么停

```bash
# 1) 找到正在跑的队列与训练进程
ps -W | grep -iE "bash|python"

# 2) 杀掉队列 bash 和训练 python（用 PS 输出里最后一列的 WINPID）
taskkill //PID <训练python的WINPID> //F
taskkill //PID <队列bash的WINPID> //F
```

⚠️ **别只杀 bash 不杀 python** —— python 会变成孤儿继续占显存，后面的 run 起不来。
杀完确认：`nvidia-smi --query-gpu=memory.used --format=csv,noheader` 应回落到 ~1.2G。

⚠️ 已经跑完的 run **不要删**，先把名字改成 `*_aborted_*` 隔离，防止被当成可用权重
（`gitignore` 已排除 `runs/*_aborted_*/`）。`v40_384ema_s21/s22` 那两个基线**保留**，
它们有用（见下）。

## 3. 改跑什么：`--crop-lo 0.75`

我加了 `--crop-lo`（已 push）：放大强度写成可调单因子。现行是 0.85（放大 1.000~1.085），
pad 相当于 1.00（不放大）且更差 → 顺着这条梯度往外推一格。

```bash
git pull    # 拿到 code/train.py 的 --crop-lo

PY=D:/ncccu_env310/Scripts/python.exe

BASE="--data-root data/raw/cxr_first --model convnext_tiny --img-size 384 \
--batch-size 16 --epochs 10 --warmup-epochs 1 --lr 2e-4 --weight-decay 1e-3 \
--pos-weight auto --pos-weight-cap 5.0 --dropout 0.15 --select-by auc \
--ema --ema-decay 0.999 --pack data/pack384 --crop-lo 0.75"

$PY -u code/train.py $BASE --seed 11 --tag v44_crop75_s11
$PY -u code/train.py $BASE --seed 12 --tag v44_crop75_s12
$PY -u code/train.py $BASE --seed 21 --tag v44_crop75_s21
$PY -u code/train.py $BASE --seed 22 --tag v44_crop75_s22
```

**配对结构很干净**：你已经有 `v40_384ema_s11`(0.7956) / `s12`(0.8038) / `s21` / `s22`
四个同 pack384、同配方、同 seed 的 crop 基线，唯一变量就是 `--crop-lo 0.85 → 0.75`。
这就是 4 对，正好达到判据（≥3/4 同向，符号检验 p=0.0625）。

每个约 45 分钟，4 个 ≈ 3 小时。

**校验（别跳过）**：每个 run 结束后看 meta 里 `"crop_lo": 0.75` 是否真的写进去了。
本机已经犯过三次"参数没接上但结果看起来正常"的静默 bug，这次一定核。

```bash
grep -o '"crop_lo": [0-9.]*' runs/v44_crop75_s11/meta.json
```

## 4. 汇总

```bash
PY=D:/ncccu_env310/Scripts/python.exe python tools/crop_summary.py
```

（我新加的小工具，会自动读 meta、校验 pack/img/ema，**还会核对 `crop_lo` 是否真是 0.75**
——参数没接上就直接打印"拒收"并说明原因。）

判读：配对 2sd ≈ 0.012。4 对同向且均值 ≥ +0.003 → 成立；均值 ≤ −0.003 → 砍掉；
在 ±0.003 之间 → 读不出，别下结论。

## 5. 如果你的队列已经跑到很后面

不用硬停。按这个优先级处理：

| 情况 | 处理 |
|---|---|
| 还在 A 段前半（s11/s12 那附近） | **停，改跑 §3** |
| A 段快跑完了 | 让它收尾，把 4 对表打出来当 pad 的确认证据（虽然方向已知），然后跑 §3 |
| 已经在 B 段（320） | **直接停**，320 段问了也没用（320 pad 已 −0.0114） |
