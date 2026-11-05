#!/usr/bin/env bash
# queue31 · v7_clean_auc 的 valid 缓存 + 三成员融合判决
#
# 前提：queue30（v7 配方 + select_by=auc 重训）已结束，runs/v7_clean_auc/best.pt 就绪。
#
# 判决口径（来自 109 号）：
#   融合 >= 0.8124  → 采纳，发配额；线上若 >= 0.7757 则材料包随之替换，合规问题从根上消失
#   融合 <  0.8124  → 不采纳，退回申报方案，保住 0.7757
#
# 注意：GPU 独占，本脚本不要在 queue30 未结束时启动。

set -u
cd "$(dirname "$0")/.." || exit 1

TAG=v7_clean_auc
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"

echo "[queue31] $(date '+%m-%d %H:%M') 开始"
[ -f "runs/$TAG/best.pt" ] || { echo "[queue31] !!! 缺 runs/$TAG/best.pt"; exit 1; }

# 1) 官方 valid 缓存
if [ -f "runs/.cache_valid_pred/${TAG}_valid_fp16.npz" ]; then
  echo "[queue31] valid 缓存已存在，跳过"
else
  echo "[queue31] 生成 valid 缓存 ..."
  "$PY" -u tools/cache_valid_pred.py --tag "$TAG" --ckpt "runs/$TAG/best.pt" 2>&1 | tail -5
fi

# 2) 单模 + 三成员融合判决
"$PY" -u - << 'PYEOF'
import numpy as np, sys
sys.path.insert(0, 'code')
from metrics import aggregate_study, macro_auc

C = 'runs/.cache_valid_pred/'
def L(n):
    z = np.load(C + n, allow_pickle=True)
    return z['p'], z['y'], z['sid']

p7,  y, s   = L('v7_cnxT_320_light_valid_fp16.npz')
pc,  _, _   = L('v7_clean_auc_valid_fp16.npz')
ps,  _, _   = L('v31_384ema_s22_valid_fp16.npz')
pa,  _, _   = L('fixres_v31_512_valid_fp16.npz')

def m(p):
    Y, P = aggregate_study(y, p, s)
    return macro_auc(Y, P)[0]

print()
print('=== 单模 ===')
print('  v7 (320, view)      %.6f' % m(p7))
print('  v7_clean (320, auc) %.6f' % m(pc))
print('  v31_s22_384         %.6f' % m(ps))
print('  v31_auc_512         %.6f' % m(pa))
print()
base = m((p7 + ps + pa) / 3)
new  = m((pc + ps + pa) / 3)
print('=== 三成员融合 ===')
print('  现行（含 v7）        %.6f   线上实测 0.7757' % base)
print('  干净版（含 clean）   %.6f   预测线上 %.4f' % (new, new - 0.0367))
print('  Δ = %+.6f' % (new - base))
print()
print('=== 判决 ===')
if new >= 0.8124:
    print('  ★ PASS：>= 0.8124，采纳。下一步——出 submission、发配额、若线上 >=0.7757 则替换材料包并重跑逐位重建。')
else:
    print('  未过线（<0.8124）：不采纳，退回申报方案（109 号 §6 B 案），保住 0.7757。')

# 逐轮曲线对照
import json
h7 = json.load(open('runs/v7_cnxT_320_light/meta.json', encoding='utf-8-sig')).get('history') or []
hc = json.load(open('runs/v7_clean_auc/meta.json', encoding='utf-8-sig')).get('history') or []
print()
print('=== 逐轮曲线对照（auc_study）===')
print('  ep   v7       clean    Δ')
for i in range(max(len(h7), len(hc))):
    a = h7[i].get('auc_study') if i < len(h7) else None
    b = hc[i].get('auc_study') if i < len(hc) else None
    d = ('%+.4f' % (b - a)) if (a is not None and b is not None) else '-'
    print('  %-4d %-8s %-8s %s' % (i + 1,
          ('%.4f' % a) if a else '-', ('%.4f' % b) if b else '-', d))
PYEOF

echo "[queue31] $(date '+%m-%d %H:%M') 结束"
