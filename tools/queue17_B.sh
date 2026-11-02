#!/usr/bin/env bash
# 队列 17-B（11/2 夜，队员 B 的机器）
#
# 为什么和昨晚的任务完全不同
# ------------------------
# 你 19:10 那份 `57` 把 AdaBN 判死了（`09` 第 5/6 条 + §四 #9，连 valid 估也禁止）。
# 队长据此又实测判死三条（跨尺寸自集成 0.8067、体位分组归一化 −0.024、BiT 已在 archive/26），
# 见 `59` §1。结论：模型侧没有"合法 + 未验 + 正期望"的方向了，
# **今晚不再排训练**，改为把剩下的 10 发做成"已核验的现成文件 + 跨机互备"。
#
# 你的三件事（按顺序，前两件不占 GPU）
#   1) 停 BN 族队列（v60 跑完就停，不要接 r50 / dn121）
#   2) B2：补 s11/s21/s22 的 test 概率缓存  → 让后续候选两边都能独立构建
#   3) B4：零 GPU 配置复核（抓成员/尺寸错位，这是同族第 7、8 次事故）
#
# 用法
#   bash tools/queue17_B.sh
#   bash tools/queue17_B.sh --skip-cache      # 只做复核，不占 GPU
#
# 不要做的事
#   · 不要再跑 BN 族第三族（AdaBN 已废，单模 0.7954 追不上 0.8054）
#   · 不要重跑 BiT（archive/26 四个负证据）
#   · 不要跑 TTA（台账 §45：融合后零收益）
set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
[ -x "$PY" ] || { echo "!!! 找不到解释器 $PY"; exit 1; }
OUT="runs/night17B.md"
: > "$OUT"
note() { echo "$*" | tee -a "$OUT"; }

skip_cache=0
[ "${1:-}" = "--skip-cache" ] && skip_cache=1

note "# 11/2 夜班（队员 B）$(date '+%m-%d %H:%M')"
note ""
note "> 判据见 \`59\` §5；不再排训练的理由见 \`59\` §1–§2。"
note ""

# ---------------------------------------------------------------- 1. 停 BN 族
note "## 1. BN 族队列：跑完 v60 就停"
note "- 若 \`v60_B_effb0_384\` 还在跑：让它跑完（成本已沉没），**不要接 v61/v62**。"
note "- 若已经在跑 v61/v62：可以 kill，AdaBN 判死后它们只剩\"新骨干\"价值。"
note ""

# ---------------------------------------------------------------- 2. 补 test 缓存
if [ "$skip_cache" -eq 0 ]; then
  note "## 2. 补 test 概率缓存（s11 / s21 / s22；s12、s22 已有）$(date '+%H:%M')"
  for t in v40_384ema_s11 v40_384ema_s21 v40_384ema_s22; do
    ck="runs/$t/best.pt"
    if [ ! -f "$ck" ]; then
      note "- ⚠️ \`$t\` 缺 best.pt，跳过（请先确认权重在哪台机器）"
      continue
    fi
    note "- 生成 \`$t\` test 缓存…"
    if "$PY" -u tools/cache_valid_pred.py --ckpt "$ck" --tag "$t" --split test --force 2>&1 \
        | tail -3 | tee -a "$OUT"; then
      note "  ✅ $t"
    else
      note "  !!! $t 失败（不影响其他项）"
    fi
  done
  note ""
else
  note "## 2. 跳过缓存生成（--skip-cache）"
  note ""
fi

# ---------------------------------------------------------------- 3. 配置复核
note "## 3. B4：零 GPU 配置复核 $(date '+%H:%M')"
note ""
note "目标：只查**错位**（成员名/尺寸/EMA/权重是否存在），不重算分数。"
note ""
"$PY" - <<'PYEOF' 2>&1 | tee -a runs/night17B.md
import json, os, re, glob
# 日历（`58` §3 / `59` §3）：day → [(member, size)]
CAL = {
 "11/3 D1":  [("v7_cnxT_320_light",320),("v31_384ema_auc",448)],
 "11/4 D12": [("v13_cnxT_320_in12k",320),("v31_384ema_s22",384)],
 "11/5 D9":  [("v7_cnxT_320_light",320),("v40_384ema_s12",384)],
 "11/6 D6":  [("v7_cnxT_320_light",320),("v10_cnxT_384_ema",384)],
 "11/7 D3":  [("v7_cnxT_320_light",320),("v31_384ema_s22",384)],
 "11/8 D4":  [("v7_cnxT_320_light",320),("v31_384ema_auc",448),("v31_384ema_s22",384)],
 "11/9 D5":  [("v13_cnxT_320_in12k",320),("v31_384ema_auc",448)],
 "11/10 D8": [("v22_v7seed1",320),("v31_384ema_auc",448)],
 "11/11 D10":[("v7_cnxT_320_light",320),("v24_cnxT_384",384)],
}
print("| 日 | 成员 | 训练尺寸 | 推理尺寸 | 权重 | meta 存在 |")
print("|---|---|---:|---:|---|---|")
bad = []
for day, mem in CAL.items():
    for tag, sz in mem:
        mp = f"runs/{tag}/meta.json"
        if not os.path.exists(mp):
            print(f"| {day} | `{tag}` | ? | {sz} | ✗ | ✗ |"); bad.append((day,tag,"缺 meta")); continue
        j = json.load(open(mp)); a = j.get("args", {})
        w = os.path.exists(f"runs/{tag}/best.pt")
        ts = a.get("img_size")
        flag = ""
        if ts and sz < int(ts): flag = " ⚠️推理<训练"
        print(f"| {day} | `{tag}` | {ts} | {sz}{flag} | {'✅' if w else '✗'} | ✅ |")
        if not w: bad.append((day,tag,"缺 best.pt"))
print()
print("问题清单：")
if not bad: print("- 无（本机全部就绪）")
for d,t,r in bad: print(f"- {d} `{t}` → {r}")
print()
print("说明：本机没有的权重（v7/v13/v31/v10/v22/v24）属正常——那些在队长机器上。")
print("队长侧预生成的 csv 会在仓库根目录，文件名 `submission_D*.csv`；你只需核**成员与尺寸**对不对。")
PYEOF

note ""
note "## 4. B3：发权重（如果还没发）"
note ""
note "s11 / s21 / s22 的 best.pt 走 Release，一并发出来（D3/D12/D4 都会用到 s21/s22）。"
note "命令参考：\`gh release upload weights-b-20261102 runs/v40_384ema_s11/best.pt\`（你侧已配置好 gh）"
note ""
note "## 结束 $(date '+%m-%d %H:%M')"
