# 73 · B-3 双机对拍：D4a_fix / D4b_fix

> 2026-11-03 05:44 ｜ 队员B 自动守望生成（`runs/watch_d4fix.py`）
> 任务来源：`67` §3 B-3

---

## 结果

| 候选 | 远端文件 | `max\|Δp\|` | 判定 |
|---|---|---:|---|
| `D4a_fix` | `submission_D4a_fix_v7_v31_v31.csv` | **0.000e+00** | **`BIT_EXACT`** |
| `D4b_fix` | `submission_D4b_fix_v7_v31_v31.csv` | **0.000e+00** | **`BIT_EXACT`** |

## 判定口径

`BIT_EXACT` = `max|Δp| == 0`（跨机应做到）；`FLOAT_FMT` ≤ 1e-6（仅小数位截断）；
`TOLERANT` ≤ 1e-3（官方容差内，但跨机不该停在这）；`DIFFERENT` > 1e-3（真实差异）。

见 `64` / `72`。

## D4a_fix 完整输出

```
=== 结构体检：D:\ncccu\AI-1\runs\verify_B\remote_submission_D4a_fix_v7_v31_v31.csv ===
  ✅ remote_submission_D4a_fix_v7_v31_v31.csv    14140 行 1414 Study  概率 0.0002~0.9957

=== 结构体检：D:\ncccu\AI-1\runs\verify_B\D4a_fix.csv ===
  ✅ D4a_fix.csv                                 14140 行 1414 Study  概率 0.0002~0.9957

=== 逐行比对：D:\ncccu\AI-1\runs\verify_B\remote_submission_D4a_fix_v7_v31_v31.csv  vs  D:\ncccu\AI-1\runs\verify_B\D4a_fix.csv ===
max|Δp| = 0.000e+00
平均|Δp| = 0.000e+00
|Δp| > 1e-3 : 0 / 14140 行
|Δp| > 1e-4 : 0 行
|Δp| > 0    : 0 / 14140 行
二值判定(≥0.5) 不一致: 0 / 14140

  idx  类                 max|Δp|     最大值出现在 Spearman
  1    EnlargedCM      0.000e+00 study_2093  1.000
  2    Pneumothorax    0.000e+00 study_2093  1.000
  3    Consolidation   0.000e+00 study_2093  1.000
  4    Pneumonia       0.000e+00 study_2093  1.000
  5    Edema           0.000e+00 study_2093  1.000
  6    Cardiomegaly    0.000e+00 study_2093  1.000
  7    Atelectasis     0.000e+00 study_2093  1.000
  8    LungOpacity     0.000e+00 study_2093  1.000
  9    PleuralEff      0.000e+00 study_2093  1.000
  10   NoFinding       0.000e+00 study_2093  1.000

【判定】BIT_EXACT
  说明：数值完全一致。跨机同通路应当做到这个（62b/63 已两次达成）。
  注意：这不等于两个文件的 sha256 相同——换行不同会导致字节不同（见 64 号）。
```

## D4b_fix 完整输出

```
=== 结构体检：D:\ncccu\AI-1\runs\verify_B\remote_submission_D4b_fix_v7_v31_v31.csv ===
  ✅ remote_submission_D4b_fix_v7_v31_v31.csv    14140 行 1414 Study  概率 0.0003~0.9936

=== 结构体检：D:\ncccu\AI-1\runs\verify_B\D4b_fix.csv ===
  ✅ D4b_fix.csv                                 14140 行 1414 Study  概率 0.0003~0.9936

=== 逐行比对：D:\ncccu\AI-1\runs\verify_B\remote_submission_D4b_fix_v7_v31_v31.csv  vs  D:\ncccu\AI-1\runs\verify_B\D4b_fix.csv ===
max|Δp| = 0.000e+00
平均|Δp| = 0.000e+00
|Δp| > 1e-3 : 0 / 14140 行
|Δp| > 1e-4 : 0 行
|Δp| > 0    : 0 / 14140 行
二值判定(≥0.5) 不一致: 0 / 14140

  idx  类                 max|Δp|     最大值出现在 Spearman
  1    EnlargedCM      0.000e+00 study_2093  1.000
  2    Pneumothorax    0.000e+00 study_2093  1.000
  3    Consolidation   0.000e+00 study_2093  1.000
  4    Pneumonia       0.000e+00 study_2093  1.000
  5    Edema           0.000e+00 study_2093  1.000
  6    Cardiomegaly    0.000e+00 study_2093  1.000
  7    Atelectasis     0.000e+00 study_2093  1.000
  8    LungOpacity     0.000e+00 study_2093  1.000
  9    PleuralEff      0.000e+00 study_2093  1.000
  10   NoFinding       0.000e+00 study_2093  1.000

【判定】BIT_EXACT
  说明：数值完全一致。跨机同通路应当做到这个（62b/63 已两次达成）。
  注意：这不等于两个文件的 sha256 相同——换行不同会导致字节不同（见 64 号）。
```
