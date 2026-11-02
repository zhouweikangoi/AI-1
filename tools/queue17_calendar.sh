#!/usr/bin/env bash
# 队列 17（11/2 夜）：把 `58` §3 的 10 发日历**提前做成已核验的现成文件**
#
# 为什么不是训练队列
# ----------------
# 2026-11-02 一天之内判死四条（AdaBN 合规禁止、体位分组归一化 −0.024、
# 跨尺寸自集成 0.8067<0.8115、BiT 早已否证），加上台账里早已判死的 TTA（§45 +0.0004）、
# 体位过采样（v5）、五折（§28）、聚合方式（§39）——
# **模型侧已无合法且未验的正期望方向**。今晚再烧 14h 训练只会重复已知答案。
#
# 真正剩下的风险不在模型，在**每天只有一次提交、当天才发现文件构建失败**。
# 所以今晚的产出是：日历里 8 个候选全部提前生成 + cost.py 一致性 + 延迟 + sha256，
# 存成清单。之后每天只需上传，不成功也有 D1 现成文件兜底。
#
# 用法（00:00 队长确认后执行）
#   bash tools/queue17_calendar.sh
#   bash tools/queue17_calendar.sh --only D12      # 只补某一天
#
# 注意
#   · 每个候选都走 make_sub.py，它内部必跑 cost.py（88 Study 一致性 + 延迟），失败即中止该条
#   · 已存在的 submission 文件不会被覆盖（make_sub 硬拒），所以本脚本可重复执行
#   · D9 缺 v40_384ema_s12 的 best.pt（在队员 B 的 Release 里），默认跳过；
#     ${WEIGHTS_S12} 指向该权重时会自动纳入
set -u
cd "$(dirname "$0")/.." || exit 1
# 解释器：环境变量优先 → 队长机路径 → PATH 里的 python（两台机器都能直接用）
if [ -n "${PY:-}" ] && [ -x "${PY}" ]; then :
elif [ -x "E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe" ]; then
  PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
elif command -v python >/dev/null 2>&1; then PY="$(command -v python)"
elif command -v python3 >/dev/null 2>&1; then PY="$(command -v python3)"
else echo "!!! 找不到解释器：请用 PY=/path/to/python bash tools/queue17_calendar.sh"; exit 1
fi
echo "解释器：$PY"

MAN="runs/calendar_build.md"
WEIGHTS_S12="${WEIGHTS_S12:-}"

only=""
[ "${1:-}" = "--only" ] && only="${2:-}"

note() { echo "$*" | tee -a "$MAN"; }

build() {
  local day="$1" tag="$2" sizes="$3"; shift 3
  local members=("$@")
  [ -n "$only" ] && [ "$only" != "$day" ] && return 0
  echo "" | tee -a "$MAN"
  note "### $day ｜ $tag ｜ ${members[*]} ｜ sizes=$sizes ｜ $(date '+%m-%d %H:%M')"
  local log="runs/build_${tag}.log"
  if ! "$PY" -u tools/make_sub.py "${members[@]}" --sizes "$sizes" --tag "$tag" 2>&1 | tee "$log"; then
    note "!!! **$day 构建失败** —— 查看 $log。当天退回 D1（submission_13 现成文件）"
    return 1
  fi
  local f; f=$(grep -oE "submission_${tag}_[A-Za-z0-9_]+\.csv" "$log" | tail -1)
  local sha; sha=$(sha256sum "$f" 2>/dev/null | cut -c1-16)
  local ms; ms=$(grep -oE "P95[^0-9]*[0-9.]+|中位[^0-9]*[0-9.]+" "$log" | tr '\n' ' ')
  local ok; ok=$(grep -oE "[0-9]+/[0-9]+ (一致|个 Study)" "$log" | tail -1)
  note "- 文件 \`$f\` ｜ sha256 \`$sha…\` ｜ 一致性 $ok ｜ 延迟 $ms"
  return 0
}

note "# 日历预生成清单（2026-11-02 夜）"
note ""
note "> 由 \`tools/queue17_calendar.sh\` 自动追加。**候选表按 \`63\` §3 重排**（覆盖 \`58\` §3 的机制多样性表）。"
note "> 判据来源：gap 残差不可预测（\`63\` §1）→ 唯一可靠信号是本地分 → **10 个位置全部落在 ≥0.8110 的带上**。"
note "> 硬判据：cost.py 88 Study 一致 + P95 延迟 < 100ms + sha256 记录。任一不过 → 当天用 D1 兜底。"

# 11/3 D1 = submission_13_v7_v31.csv，**已存在且已核验**，不重建（make_sub 也会硬拒覆盖）
note ""
note "### 11/3 ｜ D1 ｜ v7@320 + v31auc@448 —— **现成** \`submission_13_v7_v31.csv\`（本地 0.8115、线上 0.7749 同源）"

# ---- 新表（`63` §3）：全部含 448/512 前向，第三成员轮换。
#      本地分来自 valid 缓存实测，单发 P(≥0.78) 见 `63` §3 表。
build 11/4 D4a "320,384,448" v7_cnxT_320_light v40_384ema_s22  v31_384ema_auc   # 0.8121
build 11/5 D4b "320,384,512" v7_cnxT_320_light v40_384ema_s22  v31_384ema_auc   # 0.8123（512 外推）
build 11/6 D4c "320,384,448" v7_cnxT_320_light v40_384ema_s21  v31_384ema_auc   # 0.8118（她机器的 seed）
build 11/7 D4d "320,320,448" v7_cnxT_320_light v13_cnxT_320_in12k v31_384ema_auc # 0.8117（换 320 侧）
build 11/8 D4e "320,320,448" v7_cnxT_320_light v22_v7seed1    v31_384ema_auc   # 0.8115（换 seed）
build 11/9 D4f "320,320,512" v7_cnxT_320_light v13_cnxT_320_in12k v31_384ema_auc # 0.8119
build 11/10 D4g "320,320,512" v7_cnxT_320_light v22_v7seed1    v31_384ema_auc   # 0.8114
build 11/11 D4h "320,384,512" v7_cnxT_320_light v10_cnxT_384_ema v31_384ema_auc # 0.8114

# 11/12 备用：需要队员 B 的 s12 权重（Release weights-b-20261102）
if [ -f runs/v40_384ema_s12/best.pt ] || { [ -n "$WEIGHTS_S12" ] && [ -f "$WEIGHTS_S12" ]; }; then
  mkdir -p runs/v40_384ema_s12
  [ -f runs/v40_384ema_s12/best.pt ] || cp "$WEIGHTS_S12" runs/v40_384ema_s12/best.pt
  build 11/12 D4i "320,384,448" v7_cnxT_320_light v40_384ema_s12 v31_384ema_auc  # 0.8112
else
  note ""
  note "### 11/12 ｜ D4i ｜ v7@320 + s12@384 + v31auc@448 —— **跳过**：缺 \`runs/v40_384ema_s12/best.pt\`"
  note "- 取到后：\`WEIGHTS_S12=/path/v40_384ema_s12.pt bash tools/queue17_calendar.sh --only 11/12\`"
  note "- 兜底：任一已构建的 D4* 文件都能顶上（彼此本地差 ≤0.0011，在噪声内）"
fi

note ""
note "## 结束 $(date '+%m-%d %H:%M')"
note ""
note "校验口径提醒：\`cost.py\` 的比较基准是**官方 100 张样本**的独立重算（容差 1e-3）；"
note "延迟红线 100ms 是平台上限，P95 才是要看的那一列。"
