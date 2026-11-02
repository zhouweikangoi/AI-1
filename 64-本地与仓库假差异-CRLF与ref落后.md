# 64 · 本地与仓库"看着不一致"的两个真原因

> 日期：2026-11-03 01:10 ｜ 机器：第三台（RTX 4060 Laptop / torch 2.14.0+cu126）
> 起因：核对"今晚 29 个产物是否都已上传"时，出现 `ahead 1 / behind 2` 和一批 sha256 不符。
> 结论：**没有丢东西，也没有传错**。是两个与文件内容无关的机制在制造假差异。本文把两个机制拆开写清，
> 直接决定 **11/3 起 csv 级核验该用什么判据**。

---

## 0. 一句话

`ahead/behind` 是 **git ref 停在旧位置**（fetch 失败过，但 reset 还是执行了）；
`sha256 不符` 是 **`core.autocrlf=true`**（工作区 CRLF、仓库存 LF）。
两者都与文件内容无关。**二进制文件（`.npz` / `.pt`）不受影响，只有文本文件受影响。**

---

## 1. 原因一：git ref 落后，不是历史分叉

远端有两条提交是我走 **REST API** 直推的（`42ec917`、`1b610ec`），
本地另有一条走 **git** 提交的 `20f72b9`，装的是**同样两个文件**。

于是 `git` 看到的是"本地 1 条、远端 2 条"，实际内容完全一样。
不是分叉，是**同一份内容被两个通道各记了一次账**。

**为什么会走到这一步：**

```
git fetch origin | tail -2 && git reset --hard origin/main
                 ↑ 管道吞掉了 fetch 的退出码
```

fetch 因为代理断了而失败，但 `&&` 前面的退出码是 `tail` 的（成功），
于是 `reset --hard` 照样执行，而当时 `origin/main` 还停在旧的 `4d5cdc8`。
结果把已经补全的两个文件回退成了旧版。

**修法（这次已做）**：代理恢复后 `git fetch`（**不加管道，看真实退出码**）→
确认 `origin/main` 已更新 → 校验两条历史是同一份内容 → `git reset --hard origin/main`。

```
修复后：## main...origin/main        （无 ahead / behind）
        HEAD = 1b610ec
```

**纪律**：`git fetch` 永远不要接管道后再 `&&`。要判断成败就单独看 `$?`。

---

## 2. 原因二：`core.autocrlf=true`，裸 sha256 必然不同

本机 `git config --get core.autocrlf` = **`true`**。含义：

| 方向 | 行为 |
|---|---|
| 提交 | 工作区 `CRLF` → 仓库存 `LF` |
| 检出 | 仓库 `LF` → 工作区 `CRLF` |

所以**同一个文件，工作区与仓库的字节数天然不同**，差的就是行数 × 1 字节。

实测（`submission_13_v7_v31.csv`，就是 11/3 要发的那一发）：

```
工作区   552,926 字节
仓库     538,785 字节
差       +14,141 字节      行数 14,141      Δ/行 = +1.00 精确
CRLF→LF 归一后：完全相同 ✅
```

`submission_v10v7.csv` 同形同数，也是 +14,141 / 归一后相同。

**所以昨天那句"D1 与 `submission_13` 逐字节相同、sha `45b1ea90353a`"是对的，
但它成立的**口径**是"同为工作区文件"。拿这个 sha 去和 GitHub 上的 blob 比，必然报不同。**

### 2.1 仓库现在是混合状态

| 文件 | 推送通道 | 仓库内存储 |
|---|---|---|
| `63-…独立构建完成.md` | **REST API** | **CRLF**（126 个 `\r`） |
| `62b` / `61` / `60` / `59b` … | git | LF（0 个 `\r`） |

API 通道把本地的 CRLF 原样 base64 存了进去，**绕过了 autocrlf 的转换**。
因此仓库里两种存储形式并存。这不影响读，但**意味着不能用统一规则去比 sha**。

### 2.2 根因补充：`.gitattributes` 只保护了两个特定文件

仓库 11/1 就建了 `.gitattributes`（288 字节），但内容是：

```gitattributes
# Preserve the exact bytes used to identify the scored submission and its audit inputs.
submission_best_local.csv -text whitespace=cr-at-eol
runs/submissions/25322/** -text whitespace=cr-at-eol
# Shell 脚本必须 LF：CRLF 会让 bash 报 $'\r': command not found
*.sh text eol=lf
```

`-text` 的含义是**不做任何换行转换、保留原始字节**。但它是**逐个文件点名**的，
`submission_13_v7_v31.csv` **不在名单里**，所以走了 autocrlf 默认路径 → 存成 LF。

这就是"为什么偏偏这个文件的两边 sha 对不上"的直接答案。

**我没有扩大 `-text` 的范围**，理由见 §4。要保护一个新的提交文件，
照 §3 的判据比对就够了，不需要改 git 配置。

### 2.3 决定性验证：同内容、不同 sha，工具判 BIT_EXACT

拿 `submission_13_v7_v31.csv` 原样转成 LF，再和原 CRLF 版比：

| | 字节 | sha256 |
|---|---:|---|
| 工作区（CRLF） | 552,926 | `45b1ea90353a5cfc` |
| 转成 LF | 538,785 | `41df6fc337503b33` |

**两个 sha 完全不同**，但用 `tools/verify_submission.py` 比：

```
max|Δp| = 0.000e+00
二值判定(≥0.5) 不一致: 0 / 14140
【判定】BIT_EXACT
```

而且 LF 版的 sha `41df6fc33750` **正好等于 GitHub blob 的 sha**——闭环了：
仓库里存的就是 LF 版，工作区是 CRLF 版，两者内容同一份。

---

## 3. 对 11/3 起核验方法的直接影响（重要）

明天的核验是"拿队长推的 `submission_D*.csv` 和我本机重建的比"。
**判据必须换，不能用裸 sha256。**

| 判据 | 是否可用 | 说明 |
|---|---|---|
| 裸 `sha256` 比对 | ❌ **不可用** | 一方来自 git 检出（CRLF）、一方来自 API（可能 LF），必然假警报 |
| 字节比对（归一换行后） | ✅ 可用 | `data.replace(b'\r\n', b'\n')` 后再比 |
| **解析后逐行比 `max|Δp|`** | ✅ **首选** | 不受换行、不受浮点格式化影响，直接对准官方 `cost.py` 的判据 |
| 逐类 Spearman | ✅ 辅助 | 排序一致性，用于判断"是不是同一个模型" |

**首选方案的具体标准**（沿用 `62b` 已定的口径）：

```
行数 14,140 / Study 1,414 / 三列 ID 逐行一致
max|Δp| == 0        ← 不是 ≤1e-3，是等于 0
二值判定(≥0.5) 不一致行数 == 0
```

理由：`62b`（D1）与 `63`（D6）已经两次跨机、跨天做到 `max|Δp| = 0`，
说明这条通路在两台 4060 Laptop + torch 2.14+cu126 上是 bit-exact 的。
**一旦出现非零差值，那是配置变了，不是浮点噪声** —— 这比"落在容差内"有信息量得多。

### 3.1 落地成工具：`tools/verify_submission.py`

不用手工写比对脚本了，判据已经固化成工具：

```bash
# ① 与参考文件逐行比（最常用）
python tools/verify_submission.py --new submission_D3.csv --ref runs/verify_B/D3.csv

# ② 只做结构体检（14,140 行 / 1,414 Study / 列序 / 概率范围 / 类别 1..10）
python tools/verify_submission.py --new submission_D3.csv

# ③ 批量体检一个目录
python tools/verify_submission.py --dir runs/verify_B
```

输出分五档判定：

| 判定 | 含义 | 退出码 |
|---|---|---|
| `BIT_EXACT` | `max\|Δp\| == 0`，跨机应做到这个 | 0 |
| `FLOAT_FMT` | `0 < max\|Δp\| ≤ 1e-6`，仅小数位截断 | 0 |
| `TOLERANT` | `≤ 1e-3`，官方容差内，但跨机不该停在这 | 1 |
| `DIFFERENT` | `> 1e-3`，真实差异 | 1 |
| `STRUCT_MISMATCH` | 行数 / Study 集合不一致 | 1 |

另外会打印逐类 `max|Δp|` 与 Spearman、以及**最大差异落在哪个 Study 的哪一类**，便于定位。

自测（已跑）：

```
submission_13 vs 自己          → BIT_EXACT，10 类全部 1.000
submission_13 CRLF vs LF 版    → BIT_EXACT（sha 不同，数值相同）
runs/verify_B 批量             → 8/8 结构通过
D3 vs D9（故意比错）            → DIFFERENT，max|Δp|=3.742e-01，13526/14140 行超容差
```

**这个工具的存在本身就是 §2 的答案**：能不能判对，取决于比什么（数值），不取决于文件怎么存（字节）。

---

## 4. 边界

- 本文只解释**文本文件**的假差异。`.npz` / `.pt` 是二进制，autocrlf 不处理，
  实测 `v31_384ema_auc@448_valid_fp16.npz` 在两条历史间**完全一致**。
- 我没有改 `core.autocrlf`。改成 `false` 能让工作区与仓库统一，
  但会让**已在工作区的所有 CRLF 文件**在下次提交时产生"全文件重写"的 diff，
  把真实改动埋掉。**现在不改，靠判据绕开更安全。**
- 同样**没有**把 `-text` 扩大到 `*.csv`。理由同上：仓库里现存 18 个 `submission_*.csv`
  大部分是以 LF 存的，改成 `-text` 后它们在工作区会被当成"已修改"，
  一次性刷出 18 个 × 14,140 行的假 diff。而 §3 的判据已经足够判定对错，
  不需要动 git 层。
- `20f72b9` 这条提交在 `reset --hard` 后已消失，内容在 `42ec917` / `1b610ec` 里，
  归一换行后 sha 同为 `e977ad8d98901130`，零损失。
- **若哪天要改**：正确顺序是 `git add --renormalize .` 提交一次"纯归一化"的 commit
  （message 写明无内容变更），再改配置。不要直接改配置后跟普通业务改动混在一起提交。
