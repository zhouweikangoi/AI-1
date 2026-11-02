# 日历预生成清单（2026-11-02 夜）

> 由 `tools/queue17_calendar.sh` 自动追加。**候选表按 `63` §3 重排**（覆盖 `58` §3 的机制多样性表）。
> 判据来源：gap 残差不可预测（`63` §1）→ 唯一可靠信号是本地分 → **10 个位置全部落在 ≥0.8110 的带上**。
> 硬判据：cost.py 88 Study 一致 + P95 延迟 < 100ms + sha256 记录。任一不过 → 当天用 D1 兜底。

### 11/3 ｜ D1 ｜ v7@320 + v31auc@448 —— **现成** `submission_13_v7_v31.csv`（本地 0.8115、线上 0.7749 同源）

### 11/4 ｜ D4a ｜ v7_cnxT_320_light v40_384ema_s22 v31_384ema_auc ｜ sizes=320,384,448 ｜ 11-03 00:03
- 文件 `submission_D4a_v7_v40_v31.csv` ｜ sha256 `fb569065d44cd17b…` ｜ 一致性 88/88 ｜ 延迟 中位 71.2 P95 81.7 

### 11/5 ｜ D4b ｜ v7_cnxT_320_light v40_384ema_s22 v31_384ema_auc ｜ sizes=320,384,512 ｜ 11-03 00:06
- 文件 `submission_D4b_v7_v40_v31.csv` ｜ sha256 `5adc6fc7f397b4c2…` ｜ 一致性 88/88 ｜ 延迟 中位 69.4 P95 80.1 

### 11/6 ｜ D4c ｜ v7_cnxT_320_light v40_384ema_s21 v31_384ema_auc ｜ sizes=320,384,448 ｜ 11-03 00:10
- 文件 `submission_D4c_v7_v40_v31.csv` ｜ sha256 `205c06802ac1db41…` ｜ 一致性 88/88 ｜ 延迟 中位 72.2 P95 80.1 

### 11/7 ｜ D4d ｜ v7_cnxT_320_light v13_cnxT_320_in12k v31_384ema_auc ｜ sizes=320,320,448 ｜ 11-03 00:14
- 文件 `submission_D4d_v7_v13_v31.csv` ｜ sha256 `f697bcab5a81add3…` ｜ 一致性 88/88 ｜ 延迟 中位 64.8 P95 75.5 

### 11/8 ｜ D4e ｜ v7_cnxT_320_light v22_v7seed1 v31_384ema_auc ｜ sizes=320,320,448 ｜ 11-03 00:17
- 文件 `submission_D4e_v7_v22_v31.csv` ｜ sha256 `b95b7459f9ad3c14…` ｜ 一致性 88/88 ｜ 延迟 中位 70.0 P95 87.8 

### 11/9 ｜ D4f ｜ v7_cnxT_320_light v13_cnxT_320_in12k v31_384ema_auc ｜ sizes=320,320,512 ｜ 11-03 00:20
- 文件 `submission_D4f_v7_v13_v31.csv` ｜ sha256 `9190023f06659f62…` ｜ 一致性 88/88 ｜ 延迟 中位 74.5 P95 92.4 

### 11/10 ｜ D4g ｜ v7_cnxT_320_light v22_v7seed1 v31_384ema_auc ｜ sizes=320,320,512 ｜ 11-03 00:24
- 文件 `submission_D4g_v7_v22_v31.csv` ｜ sha256 `2dd304f77028a6b6…` ｜ 一致性 88/88 ｜ 延迟 中位 64.9 P95 76.0 

### 11/11 ｜ D4h ｜ v7_cnxT_320_light v10_cnxT_384_ema v31_384ema_auc ｜ sizes=320,384,512 ｜ 11-03 00:28
- 文件 `submission_D4h_v7_v10_v31.csv` ｜ sha256 `28cd5ebddfe0021c…` ｜ 一致性 88/88 ｜ 延迟 中位 65.9 P95 74.4 

### 11/12 ｜ D4i ｜ v7_cnxT_320_light v40_384ema_s12 v31_384ema_auc ｜ sizes=320,384,448 ｜ 11-03 00:31
- 文件 `submission_D4i_v7_v40_v31.csv` ｜ sha256 `a2a9c2b658385475…` ｜ 一致性 88/88 ｜ 延迟 中位 69.0 P95 79.8 

## 结束 11-03 00:35

校验口径提醒：`cost.py` 的比较基准是**官方 100 张样本**的独立重算（容差 1e-3）；
延迟红线 100ms 是平台上限，P95 才是要看的那一列。
