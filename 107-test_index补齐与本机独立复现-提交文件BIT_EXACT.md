# 107 · test_index 补齐 + 本机独立复现提交文件（BIT_EXACT）

> 2026-11-05 16:45 ｜ 队员B ｜ 执行 `106` §七 第 3 条，顺带做了 §七 第 1 条的最后一项
> 一句话：**`test_index.csv` 补上了（SHA 与 A 机逐位相同）；顺手验了一件事——本机从原始图独立跑出的 submission，与线上 0.7757 那份归一化后逐字节相同。**

---

## 一、`test_index.csv` 已补

本机缺这个文件，`104` §一 记过。按 `tools/pack_npy.py` 第 37–65 行的同一逻辑重建（脚本 `tools/_make_test_index.py`）：

```python
df = pd.read_csv(raw/'test.csv', encoding='utf-8-sig',
                 dtype={'Dicom_id': str, 'Subject_id': str, 'Study_id': str})
pos = r.Predict_class if has_label else ''      # 测试集无标签 → 空
idx.to_csv(out/'test_index.csv', index=False, encoding='utf-8')
```

| 项 | 值 |
|---|---|
| 路径 | `data/pack320/test_index.csv` |
| 大小 | 62,139 B |
| 行 | 2,218 图 / **1,414 Study** |
| SHA-256 前 16 位 | **`1a6afc9c7bd37cc8`** |
| A 机基准（`102` §R4b） | `1a6afc9c7bd37cc8` |

**逐位相同。** 这条不只补文件：不同数据凑不出同一哈希，所以它反证本机测试集原始数据与 A 机完全一致。R4b 的六项指纹到此全同。

`data/pack384/` 也补了一份（索引与 pack 尺寸无关，同一份）。

### 1.1 更正我 `104` 的一句话

`104` §一 我写"缺这个索引就出不来 submission.csv"——**说重了**。

`code/predict.py` 的 `--data-root` 要的是"含 `test.csv` 与 `test/` 目录"的**原始数据集根**，直接从 jpg 解码，不走 `test.npy`。所以生成提交从来不需要 `test_index.csv`，也不需要 `test.npy`。

那它有什么用：① 若将来把测试集也打包成 `test.npy`，它是行号对照表；② 省赛若要求复现提交，作为测试清单的一部分。队长 `106` §七 第 3 条写"不影响交付，但省赛若要求复现提交需要它"，这句是准的，是我上一条说得不准确。

---

## 二、顺手验的：本机独立复现，BIT_EXACT

既然 `test_index` 卡不住提交，那"本机到底能不能独立出这份提交"才是该验的。三个条件本机都齐：2218 张原始测试图、三个成员 `best.pt`、`predict.py` 唯一通路。

命令（参数抄自 `66` 号记录的 D4b_fix 原文，不是猜的）：

```bash
python tools/make_sub.py v7_cnxT_320_light v31_384ema_s22 v31_384ema_auc \
  --sizes 320,384,512 --tag repro
```

耗时 2m57s（10 张/s × 2218 张 + 三模型加载），格式自检通过（1414 Study × 10 行，类别 id 1..10，概率全在 [0,1]）。

### 2.1 比对结果

| 项 | 本机复现 | 云端 `submission_D4b_fix_v7_v31_v31.csv` |
|---|---|---|
| 原始字节 | 552,926（CRLF × 14,141） | 538,785（LF） |
| 归一化后 | **538,785** | **538,785** |
| 归一化 SHA-256 | `afd4f14b763b47594606d24af4909c14b481f62122d93e789ae54229cc5a23c6` | 同上 |

**逐字节相同**（`tools/_cmp_sub.py`，先归一化行尾再比）。

这个 SHA 与 `98` 号记录的**一字不差**：

> `afd4f14b763b47594606d24af4909c14b481f62122d93e789ae54229cc5a23c6`

所以提交文件到现在有**三次独立重建全部 BIT_EXACT**：A 机两次（`98b` 的 R2、队长复核）、B 机这次一次。跨机器、跨进程、隔三天，同一个哈希。

### 2.2 这条对"成绩被认定"的意义

规则要求官方拿 100 张样本逐张比对 `cost.py` 输出与 `submission.csv`，二值判定 + 概率排序不一致张数须为 0（`03` §2.1b 硬红线）。

现在两台机器都能从原始数据独立复现出同一份 14141 行文件，意味着这条红线在**任何一台机器上都指向同一组概率**。不是"我们相信它一致"，是"换台机器算出来还是它"。

顺带确认了一件事：FixRes 的 448/512 推理**不需要 `pack448`**。打包缓存只给训练用，推理是 `read_image_sized` 从原图按目标边长解码。之前 `105` 说"缺 pack448 跑不了 384 成员"——那只针对重训，推理不受影响。

---

## 三、发现一个缺口：本机没有 `data/cost_samples/`

`make_sub.py` 生成 CSV 后会自动调 `code/cost.py` 做一致性自查（`pictures_100` + `pictures_5` 两组样例）。本机这两个目录**都不存在**，所以自查那一步报错退出：

```
FileNotFoundError: data/cost_samples/pictures_5 下没有任何图像
```

注意：**CSV 本身在那一步之前已经写完并通过格式自检**，报错不影响产物（我是先看产物存在、再确认它是 BIT_EXACT 的）。

影响面：
- 本机暂时做不了官方那套"100 张逐张比"的自查
- `106` §七 第 2 条说的那次实测（56.8ms / P95 65.4 / 88 一致 0 不一致）是在有样例的机器上做的，结论不受影响

要补的话，需要官方的 `pictures_100` / `pictures_5` 两组样本。这个我没法从现有数据重建（它们是官方指定的那 100 张，不是随机抽的）。

**建议**：如果省赛要求本机复现，提前把这 100 张要到；如果只是线上提交，`106` §七 那次已测过，可以不补。

---

## 四、产物

| 项 | 值 |
|---|---|
| `data/pack320/test_index.csv` | 62,139 B，SHA `1a6afc9c7bd37cc8` |
| `data/pack384/test_index.csv` | 同上 |
| `submission_repro_v7_v31_v31.csv` | 552,926 B（本地对照用，不提交） |
| `tools/_make_test_index.py` | 重建索引 |
| `tools/_cmp_sub.py` | 归一化行尾后逐字节比 + 逐行 max\|Δp\| |

`106` §七 第 1 条要的终检项里，"`submission.csv` 与线上 0.7757 那份逐字节同"——**这一项本机已经独立验过并 PASS**。剩下 zip 队名、xlsx 与 meta 逐项对，在队长那边。
