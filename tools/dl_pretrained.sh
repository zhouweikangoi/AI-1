#!/usr/bin/env bash
# 下载合规「通用自然图像/公开文本」强预训练权重（2026-11-07）
#
# ★ 为什么改用 pytorch_model.bin（订正 `125` 的「权重不可达」）
#   11-06 全部失败测试的对象都是 model.safetensors —— 它走 xet CDN，
#   SSL 握手超时 / HTTP 429 / 单连接 29KB/s / 4 线程分段各 ~20KB/s。
#   pytorch_model.bin 302 到 cas-bridge.xethub.hf.co 直连，实测 373KB/s（快 13 倍），
#   Range 返回 206，文件头是合法 PyTorch zip。见 `127` §4。
#
# 合规边界（规则第 1、2 条）
#   ✅ timm/vit_base_patch16_clip_224.laion2b  LAION-2B 通用图文  apache-2.0
#   ✅ timm/vit_base_patch14_dinov2.lvd142m   LVD-142M 自然图像  apache-2.0
#   ❌ 严禁 RETFound / CheXpert / MIMIC / 任何医学主数据集权重；严禁 NC / gated
#   进材料包前须补 A2 链接 / A3 许可证全文 / A5 SHA-256 / model card
#
# 产物放 data/pretrained/（不入库，仅本机训练用）。断点续传用 curl -C -。
set -u
cd "$(dirname "$0")/.." || exit 1
PY="E:/python/project/zhoujingzhaopian/.venv/Scripts/python.exe"
D=data/pretrained
mkdir -p "$D"

dl() {
  local repo="$1" out="$2" want="$3" log="$4"
  local url="https://hf-mirror.com/$repo/resolve/main/pytorch_model.bin"
  echo "=== START $out want=$want $(date '+%m-%d %H:%M:%S') ==="
  curl -sL --retry 10 --retry-all-errors --retry-delay 5 --max-time 2400 \
       -C - -o "$D/$out" \
       -w "http=%{http_code} size=%{size_download} speed=%{speed_download}B/s time=%{time_total}s\n" \
       "$url"
  local sz
  sz=$(stat -c%s "$D/$out" 2>/dev/null || echo 0)
  echo "=== DONE $out size=$sz want=$want $(date '+%m-%d %H:%M:%S') ==="
  [ "$sz" = "$want" ] || echo "!!! 大小不符，需要续传"
}

dl timm/vit_base_patch16_clip_224.laion2b clip_b16_laion2b.bin 344829806 runs/dl_clip.log \
  > runs/dl_clip.log 2>&1 &
P1=$!
dl timm/vit_base_patch14_dinov2.lvd142m  dinov2_b14_lvd142m.bin 346381893 runs/dl_dino.log \
  > runs/dl_dino.log 2>&1 &
P2=$!
wait "$P1" "$P2"

echo "=== 两份下载结束，开始结构校验 $(date '+%m-%d %H:%M:%S') ===" | tee -a runs/dl_verify.log
"$PY" -u -c "
import torch, os
for f, want in [('data/pretrained/clip_b16_laion2b.bin', 344829806),
                ('data/pretrained/dinov2_b14_lvd142m.bin', 346381893)]:
    sz = os.path.getsize(f) if os.path.exists(f) else -1
    print('---', f, 'size', sz, 'want', want, 'OK' if sz == want else 'MISMATCH', flush=True)
    if sz != want:
        continue
    sd = torch.load(f, map_location='cpu', weights_only=True)
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    ks = list(sd.keys())
    print('   keys', len(ks), 'first5', ks[:5], flush=True)
    print('   has pos_embed', any('pos_embed' in k for k in ks),
          'has patch_embed', any('patch_embed' in k for k in ks), flush=True)
" 2>&1 | tee -a runs/dl_verify.log
echo "=== ALL_DONE $(date '+%m-%d %H:%M:%S') ==="
