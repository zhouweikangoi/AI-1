# 50a · 订正：`50` §5 逐类表的类名是第三套命名，与 `code/data.py` 10/10 错位

> 2026-11-02 06:40 ｜ 队友 B ｜ 起因：读 `50` §5 时拿正例数对了下表，发现对不上
> 影响面：**`50` §5 的病名全错，但 idx 与数值全对**；§5 的机理解释需要重写

---

## 1. 问题

`50` §5 的逐类表用的类名是这一套：

```
Fibrosis / Pleural_Other / Lung_Opacity / Edema / Emphysema
Pneumothorax / Consolidation / Atelectasis / Effusion / Cardiomegaly
```

而官方（`code/data.py:61` `CLASS_NAMES`，`00` 号 §8.1）是：

```
EnlargedCM / Pneumothorax / Consolidation / Pneumonia / Edema
Cardiomegaly / Atelectasis / LungOpacity / PleuralEff / NoFinding
```

**两套 10 个位置没有一个对得上。** 前一套里 `Fibrosis`（纤维化）、`Emphysema`（肺气肿）、
`Pleural_Other` 这三个类**在这道赛题里根本不存在**——这和第 `25` 号订正过的
`Fracture` / `LungLesion` 是同一类错误，只是换了一套名字。

根因在 `tools/soup_scan.py:61-62`：

```python
CLASSES = ["Cardiomegaly", "Effusion", "Atelectasis", "Consolidation", "Lung_Opacity",
           "Pneumothorax", "Edema", "Emphysema", "Fibrosis", "Pleural_Other"]
```

这是 `50` 号当天新建的工具，**没有继承 `0024e90` 那次"类名单一来源"的改动**——
当时把 `fusion_scan.py` / `stack_probe.py` 改成 `from data import CLASS_NAMES`，
但这个新文件又手写了一份。

## 2. 用正例数对齐（valid 859 Study，本机实测）

正例数是硬的，不会因为命名而变，可以当锚点：

| `50` 表里的名字 | 表里的正例数 | **实际的 idx** | **实际的类** | 实际正例数 |
|---|---:|---:|---|---:|
| Fibrosis | 260 | 8 | **PleuralEff 胸腔积液** | 260 |
| Pleural_Other | 306 | 9 | **NoFinding 无异常** | 306 |
| Lung_Opacity | 115 | 4 | **Edema 肺水肿** | 115 |
| Edema | 193 | 6 | **Atelectasis 肺不张** | 193 |
| **Emphysema** | **214** | **7** | **LungOpacity 肺部阴影** | **214** |
| Pneumothorax | 177 | 5 | **Cardiomegaly 心影扩大** | 177 |
| Consolidation | 68 | 3 | **Pneumonia 肺炎** | 68 |
| Atelectasis | 46 | 2 | **Consolidation 肺部实变** | 46 |
| **Effusion** | **37** | **1** | **Pneumothorax 气胸** | **37** |
| Cardiomegaly | 24 | 0 | **EnlargedCM 纵隔心影增大** | 24 |

十个正例数一一对应，**没有歧义**。

## 3. 对 `50` §5 两条核心结论的影响

### 3.1 "Emphysema 锁死 0.718" → 实际是 **idx7 LungOpacity 锁死 0.718**

数值没错：214 个正例、41 个模型落在 0.702~0.730、宽度 0.027，
和我 `31` 号表里 idx7 的 σ=0.0095 也对得上（一直是 10 类里第 2 差）。

**但机理解释必须换。** `50` 写的是：

> 单张正位胸片判肺气肿本就不可靠，金标准是 CT + 肺功能。

这条对 **Emphysema** 成立，对 **Lung Opacity** 不成立。
Lung Opacity 是"肺部阴影"这个泛化描述——它本身就是**报告里的兜底用词**，
任何肺部异常都可能被写一句 opacity，所以它的标签边界天然模糊、类间高度重叠
（这也是我 `30` 号那次想用标签相关性去救它的原因）。

**换成正确病名后，结论反而更站得住**：它不是"影像学判不了"，是"标签定义本身就宽"。

### 3.2 "Effusion 是唯一真有余量的一类（宽度 0.077）" → 实际是 **idx1 Pneumothorax**

气胸 37 个正例、跨度 0.783~0.859。这个类我们在 `21` §5.3 里记的是 0.8563（第 4 好），
确实存在成员间抖动大的现象（小样本 + 依赖肋膈角/胸膜线这类细结构）。

所以"唯一真有余量"这个判断**大概率仍然成立**，只是名字要从 Effusion 换成 Pneumothorax。

### 3.3 "Cardiomegaly 24 正例是假宽度" → 实际是 **idx0 EnlargedCM**

结论不变（24 个正例换 seed 就能飘 0.05），只是病名错。

## 4. 建议

1. **`tools/soup_scan.py` 改成 `from data import CLASS_NAMES`**（与 `fusion_scan.py` / `stack_probe.py` 一致）。
   `50` §6 自己写的处置原则正是"能写成断言的就不写成注释"，这里再加一条：
   **类名不许手写第二份，只能 import**。
2. `50` §5 的表格与"肺气肿金标准是 CT"那段机理，建议按上表重写。
3. 顺带一提：`50` §6 记了"第五次同族错误"，这次是**第六次**，而且和 `25` 号那次是同一个根因
   （tag / 类名靠人记）。同一根因出现两次，说明光靠"记得查"不管用，得靠 import 强制。

## 5. 边界

- 我**没有改动** `tools/soup_scan.py` 和 `50` 号原文（工具与文档都由队长维护）。
- `50` §1–§4、§7 的数字我未复核，本文只针对 §5 的类名。
- §5 的 **idx、AUC、范围、宽度全部可用**，只有名字要换。
