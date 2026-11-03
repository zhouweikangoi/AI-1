#!/usr/bin/env bash
# queue27 —— T3 官方 valid 评估 + 融合实测
#
# 等 queue26（T3 朝向头五折）收尾后自动接上：
#   1) 补 4 个基线官方 valid 缓存（v87_base_fold1..4；fold0 的 v83 已存在）
#   2) 生成 5 个 T3 官方 valid 缓存（走 runs/valid_t3_local.py，因 aux_orient 的 n_aux=3）
#   3) 五折折内配对表 → 按 92 号预注册判据自动下结论
#   4) 过判据才做同批融合枚举（含 T3 vs 不含）
#
# 判据（92 §2，写死，不接受事后改）：
#   进融合复测 = 均值 >= +0.0020 且 >= 4/5 为正
#   否则关闭 T3；边界灰区 +0.0015~+0.0025 且 4/5 正 → 打印"灰区，需人工"
#
# 注意：不等进程、只认日志收尾行（queue26 那次的教训）
set -u
cd "$(dirname "$0")/.." || exit 1

PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
OUT="runs/t3_valid_eval.txt"

# ─────────────────────────── 1. 等 T3 收尾 ───────────────────────────
echo "[等待] queue26（T3 朝向头）收尾… $(date '+%m-%d %H:%M:%S')"
for i in $(seq 1 96); do
  if grep -q "T3 朝向辅助头 配对汇总" runs/queue26.log 2>/dev/null; then
    echo "[等待] queue26 已收尾（第 ${i} 次检查）"; break
  fi
  newest=$(ls -t runs/v88_orient_fold*.log 2>/dev/null | head -1)
  if [ -n "$newest" ] && [ -n "$(find "$newest" -mmin +30 2>/dev/null)" ]; then
    echo "  [警告 $(date '+%H:%M')] $newest 超 30min 未更新 —— 人工检查（不退出，继续等）"
  fi
  if [ $((i % 6)) -eq 0 ]; then echo "  [心跳 $(date '+%H:%M')] 已等 $((i * 5)) 分钟"; fi
  sleep 300
done

# ─────────────────────────── 2. 生成缓存 ───────────────────────────
gen () {  # $1=tag  $2=模式(base|t3)
  local tag="$1" mode="$2"
  if [ -f "runs/.cache_valid_pred/${tag}_valid_fp16.npz" ]; then
    echo "[缓存] $tag 已存在，跳过"; return 0
  fi
  echo "[缓存] $tag 生成中… $(date '+%H:%M:%S')"
  if [ "$mode" = "t3" ]; then
    "$PY" -u runs/valid_t3_local.py --ckpt "runs/$tag/best.pt" --tag "$tag" \
      > "runs/cache_${tag}.log" 2>&1
  else
    "$PY" -u tools/cache_valid_pred.py --ckpt "runs/$tag/best.pt" --tag "$tag" \
      > "runs/cache_${tag}.log" 2>&1
  fi
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "!! $tag 缓存失败 rc=$rc，见 runs/cache_${tag}.log"; return 1
  fi
  echo "[缓存] $tag 完成 $(date '+%H:%M:%S')"
}

echo ""
echo "════════ 基线官方 valid 缓存（配对必需）════════"
for f in 1 2 3 4; do gen "v87_base_fold${f}" base || true; done

echo ""
echo "════════ T3 官方 valid 缓存 ════════"
for f in 0 1 2 3 4; do gen "v88_orient_fold${f}" t3 || true; done

# ─────────────────────────── 3. 折内配对 + 判据 ───────────────────────────
echo ""
echo "════════ T3 官方 valid 五折配对 $(date '+%m-%d %H:%M:%S') ════════"

"$PY" -u - <<'PYEOF' 2>&1 | tee -a "$OUT"
import sys, statistics as st
sys.path.insert(0, 'code'); sys.path.insert(0, 'tools')
from metrics import macro_auc
import fuse_search as fs

def auc_of(tag):
    d = fs.load(tag)
    if d is None:
        return None
    p, y, sid = d
    order = list(dict.fromkeys(sid.tolist()))
    s_p, s_y = fs.study_level(p, y, sid, order)
    a, _ = macro_auc(s_y, s_p)
    return a, order

rows, order_ref, missing = [], None, []
for f in range(5):
    b = 'v83_base_fold0' if f == 0 else f'v87_base_fold{f}'
    t = f'v88_orient_fold{f}'
    ab, at = auc_of(b), auc_of(t)
    if ab is None or at is None:
        missing.append((f, b if ab is None else None, t if at is None else None))
        continue
    if order_ref is None:
        order_ref = ab[1]
    if ab[1] != order_ref or at[1] != order_ref:
        print(f'  !! fold{f} Study 序列与基准不一致，跳过')
        continue
    rows.append((f, ab[0], at[0], at[0] - ab[0]))

print(f"{'折':<7}{'基线':>10}{'T3朝向头':>11}{'Δ':>10}")
print('-' * 40)
for f, ab, at_, d in rows:
    print(f'fold{f:<3}{ab:>10.4f}{at_:>11.4f}{d:>+10.4f}')

if missing:
    print(f'  [缺缓存] {missing}')

if len(rows) >= 4:
    ds = [r[3] for r in rows]
    m = st.mean(ds); sd = st.stdev(ds) if len(ds) > 1 else float('nan')
    se = sd / len(ds) ** 0.5
    pos = sum(1 for x in ds if x > 0)
    print('-' * 40)
    print(f'  均值 Δ = {m:+.4f}   sd = {sd:.4f}   SE = {se:.4f}   正号 {pos}/{len(ds)}')
    print(f'  95% 区间 ≈ {m - 2 * se:+.4f} ~ {m + 2 * se:+.4f}')
    if m >= 0.0020 and pos >= (4 if len(ds) == 5 else 3):
        verdict = 'PASS'
        print('  → 【进融合复测】过 92 §2 主判据')
    elif 0.0015 <= m <= 0.0025 and pos == 4:
        verdict = 'GRAY'
        print('  → 【灰区】需人工结合融合实测判断')
    else:
        verdict = 'FAIL'
        print('  → 【关闭 T3】未过 92 §2 主判据（均值 < +0.0020 或正号不足）')
    print(f'  VERDICT={verdict}')
    if verdict != 'PASS':
        print('\n  （不出融合枚举：92 §2 规定主判据不过不进二级闸门，避免事后挑尺子）')
        raise SystemExit(0)
else:
    print('  !! 有效折数不足 4，无法下结论')
    raise SystemExit(0)

# ─────────────────────────── 4. 融合实测（仅 PASS）───────────────────────────
print('\n════════ 同批融合枚举（含 T3 vs 不含）════════')
import itertools
import numpy as np

pool = ['v7_cnxT_320_light', 'v31_384ema_s22', 'v31_384ema_auc@448', 'fixres_v31_448',
        'v88_orient_fold0']
P, Y = {}, None
for n in pool:
    d = fs.load(n)
    if d is None:
        print(f'  [跳过] {n} 无缓存'); continue
    p, y, sid = d
    o = list(dict.fromkeys(sid.tolist()))
    if order_ref is not None and o != order_ref:
        print(f'  [跳过] {n} Study 序列不一致'); continue
    s_p, s_y = fs.study_level(p, y, sid, o)
    P[n] = s_p; Y = s_y

names = list(P)
res = []
for k in range(2, len(names) + 1):
    for c in itertools.combinations(names, k):
        f, _ = macro_auc(Y, np.mean(np.stack([P[x] for x in c]), axis=0))
        res.append((f, c))
res.sort(reverse=True)
t3 = 'v88_orient_fold0'
best_with = max([r for r in res if t3 in r[1]], default=None)
best_wo = max([r for r in res if t3 not in r[1]], default=None)
print(f"{'组合':<50}{'融合':>9}")
for f, c in res[:12]:
    tag = '+'.join(x.replace('_cnxT_320_light', '').replace('_384ema', '').replace('fixres_', '')
                   .replace('v88_orient_fold0', 'T3') for x in c)
    print(f'{tag:<50}{f:.4f}')
print('-' * 60)
if best_with and best_wo:
    print(f'  含 T3 最好 = {best_with[0]:.4f}   不含 T3 最好 = {best_wo[0]:.4f}   '
          f'Δ = {best_with[0] - best_wo[0]:+.4f}')
    if best_with[0] >= 0.8125:
        print('  → 【有信号】融合上界 ≥ 0.8125，可进候选池（仍需 verify_candidates 过成员链）')
    else:
        print('  → 【关闭】融合上界 < 0.8125（当前池顶 0.8123 / D4b_fix）')
PYEOF

echo ""
echo "════════ queue27 全部结束 $(date '+%m-%d %H:%M:%S') ════════"
