#!/usr/bin/env bash
# chain45：补算 9 个「训完、合规、但从未生成 valid 缓存」的成员
#
# 为什么会有这批漏网（2026-11-08 查账发现）
# ----------------------------------------
# 池子的成员来自 runs/.cache_valid_pred/*.npz。这个目录是**事后逐个手工补的**，
# 不是自动产物 —— 谁当时想着要进融合，谁才去补缓存。
# 结果：124 个 best.pt 里只有 115 个有缓存，而 `132` 的 C(107,3) 全枚举
# **只在有缓存的那批上做**，其余 9 个合法成员从没被枚举过。
#
# 入选条件（三条同时满足）：
#   ① data_root = data/raw/cxr_first（不是 data/mock → 排除 v21_cnxB_320、
#      cv_v7_fold*、cv2_fold*，那批是模拟数据，`123` 已判作废）
#   ② 无 --fold（排除 v86_sam_fold0~4，它们只训了 4/5 数据）
#   ③ history 满 epochs（排除 v35/v79/v80/v81/v99/v16 等未完训）
#   ④ 不是 valid 并入（排除 v42/v42b：官方 valid 读数 0.8950，污染分）
set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
CACHE="runs/.cache_valid_pred"

LIST="v33_cnxT_448_ema v32_v7_auc42 v34_cnxT_384_strong_ema v40_crop100 \
v39_crop70 v37_cnxT_384_pad_p448 v15_cnxT_320_wd5e2 v38_crop75 v36_cnxT_320_pad"

echo "=== CHAIN45 BACKFILL START $(date '+%m-%d %H:%M:%S') ==="
for T in $LIST; do
  if [ -f "$CACHE/${T}_valid_fp16.npz" ]; then
    echo "  [skip] $T 已有缓存"
    continue
  fi
  if [ ! -f "runs/$T/best.pt" ]; then
    echo "  [miss] $T 缺 best.pt，跳过"
    continue
  fi
  echo "  [run ] $T $(date '+%H:%M:%S')"
  "$PY" -u tools/cache_valid_pred.py --ckpt "runs/$T/best.pt" --tag "$T" \
    >> runs/chain45_backfill.log 2>&1
  if [ -f "$CACHE/${T}_valid_fp16.npz" ]; then
    echo "  [ ok ] $T"
  else
    echo "  [FAIL] $T 未生成缓存（详见 runs/chain45_backfill.log）"
  fi
done

echo "=== 补齐后的单模分 ==="
"$PY" -c "
import sys
sys.path.insert(0,'tools'); sys.path.insert(0,'code')
import triple_enum as T
d=T.load_all(); Y=list(d.values())[0][1]
new='''$LIST'''.split()
sc={n:T.macro_auc(Y,d[n][0])[0] for n in d}
for n in new:
    if n in sc: print(f'  {n:34s} {sc[n]:.6f}')
print()
ok=[n for n in sc if sc[n]>=0.785]
print('池内成员（>=0.785）:',len(ok),'  C(n,3) =',len(ok)*(len(ok)-1)*(len(ok)-2)//6)
" 2>&1 | tail -20
echo "=== CHAIN45 DONE $(date '+%m-%d %H:%M:%S') ==="
