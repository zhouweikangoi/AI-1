#!/usr/bin/env bash
# 把不可再生的模型权重备份到 GitHub Release（不进 git 历史，仓库是 private）。
#
# 为什么用 Release 而不是 git push：
#   权重 106 MB/个，进 git 会让仓库永久膨胀、每次 clone 都要拉一遍。
#   Release 附件独立存储，可单独下载，且不增加 clone 体积。
#
# 幂等：重复执行会跳过已上传成功的 asset，只补缺失的。
#
# 用法：
#   bash tools/backup_weights.sh           # 默认 tag weights-20261030
#   bash tools/backup_weights.sh another   # 指定 tag
set -uo pipefail

OWNER="zhouweikangoi"
REPO="AI-1"
TAG="${1:-weights-20261030}"

# 不可再生权重清单。格式：本地路径|上传后的文件名
WEIGHTS=(
  "runs/v7_cnxT_320_light/best.pt|v7_cnxT_320_light.pt"
  "runs/v10_cnxT_384_ema/best.pt|v10_cnxT_384_ema.pt"
  "runs/v13_cnxT_320_in12k/best.pt|v13_cnxT_320_in12k.pt"
  "runs/cv_v7_fold0/best.pt|cv_v7_fold0.pt"
  "runs/cv_v7_fold1/best.pt|cv_v7_fold1.pt"
  "runs/cv_v7_fold2/best.pt|cv_v7_fold2.pt"
)

cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/.tmp
API="https://api.github.com/repos/$OWNER/$REPO"

TOK=$(printf 'protocol=https\nhost=github.com\n\n' | git credential fill 2>/dev/null \
      | grep '^password=' | cut -d= -f2-)
if [ -z "${TOK:-}" ]; then
  echo "[失败] 取不到 GitHub 凭据" >&2
  exit 1
fi
AUTH="Authorization: token $TOK"

# 解析 JSON 一律走 python，不用 grep：GitHub 返回里 body 含中文，
# locale 非 UTF-8 时 grep 会把输入判定为 binary，只吐 "Binary file matches"，解析静默失败。
jsonq() { python -c "import json,sys; print(json.load(open(sys.argv[1],encoding='utf-8'))$1)" "$2"; }

# ---------- 1. release（存在则复用） ----------
echo "[1/3] 查询 release: $TAG"
RID=""
if curl -s -H "$AUTH" "$API/releases/tags/$TAG" -o runs/.tmp/rel.json \
   && [ "$(jsonq ".get('id','')" runs/.tmp/rel.json)" != "" ]; then
  RID=$(jsonq ".get('id','')" runs/.tmp/rel.json)
  echo "      已存在 id=$RID"
fi
if [ -z "${RID:-}" ]; then
  cat > runs/.tmp/release_body.md <<'TXT'
不可再生的模型权重备份（评测期单点风险兜底）。

这些 `.pt` 无法通过重训复现：同配置换随机种子，Study-AUC 就差 **0.0053**（实测 n=4），
所以「训练脚本 + seed」不能替代权重本身。

| 文件 | 用途 | 为何不可再生 |
|---|---|---|
| `v7_cnxT_320_light.pt` | 所有融合的基石（官方通路 0.8043） | 4 个 seed 里运气最好的一个 |
| `v10_cnxT_384_ema.pt` | 线上最佳成员（v10+v7 = **0.7722 / 311 名**） | 唯一 384+EMA 配置，误差互补来源 |
| `v13_cnxT_320_in12k.pt` | 融合第三成员 | 12k 子集预训练，与其他成员正交 |
| `cv_v7_fold0/1/2.pt` | 患者级 5-fold CV 基座（fold3/4 在队友机器） | 重训 1.7 小时；折划分固定才能配对比较 |

对应实验记录：`runs/<name>/meta.json`（完整超参 + 每轮 AUC）、`06-实验台账.md`。

**校验**：文件为 `torch.save` 的 checkpoint，`code/predict.py --ckpt <file>` 可直接加载。
TXT
  python - "$TAG" <<'PY'
import json, sys
tag = sys.argv[1]
body = open("runs/.tmp/release_body.md", encoding="utf-8").read()
json.dump({
    "tag_name": tag,
    "name": f"关键模型权重备份（{tag}）",
    "body": body,
    "target_commitish": "main",
    "draft": False,
    "prerelease": True,
}, open("runs/.tmp/release.json", "w", encoding="utf-8"), ensure_ascii=False)
PY
  CODE=$(curl -s -X POST -H "$AUTH" \
        -H "Accept: application/vnd.github+json" \
        -H "Content-Type: application/json" \
        --data-binary @runs/.tmp/release.json \
        "$API/releases" -o runs/.tmp/rel_created.json -w "%{http_code}")
  RID=$(jsonq ".get('id','')" runs/.tmp/rel_created.json)
  if [ -z "${RID:-}" ]; then
    echo "[失败] release 创建失败 HTTP $CODE，服务端返回：" >&2
    cat runs/.tmp/rel_created.json >&2
    exit 1
  fi
  echo "      已创建 id=$RID"
fi

# ---------- 2. 已上传清单（幂等） ----------
EXIST=""
if curl -s -H "$AUTH" "$API/releases/$RID/assets?per_page=100" -o runs/.tmp/assets.json; then
  EXIST=$(python -c "
import json
for a in json.load(open('runs/.tmp/assets.json',encoding='utf-8')):
    if a.get('state')=='uploaded': print(a['name'])
")
fi
UP="https://uploads.github.com/repos/$OWNER/$REPO/releases/$RID/assets"

# ---------- 3. 逐个上传 ----------
TOTAL=${#WEIGHTS[@]}
i=0
FAIL=0
for item in "${WEIGHTS[@]}"; do
  i=$((i + 1))
  SRC="${item%%|*}"
  NAME="${item##*|}"
  if [ ! -f "$SRC" ]; then
    echo "[$i/$TOTAL] 跳过 $NAME：本地缺 $SRC"
    FAIL=$((FAIL + 1)); continue
  fi
  if echo "$EXIST" | grep -qx "$NAME"; then
    echo "[$i/$TOTAL] 已存在 $NAME"
    continue
  fi
  SZ=$(stat -c%s "$SRC")
  echo "[$i/$TOTAL] 上传 $NAME ($((SZ / 1048576)) MB)…"
  T0=$(date +%s)
  CODE=$(curl -s -o "runs/.tmp/up_${NAME}.json" -w "%{http_code}" \
         -X POST -H "$AUTH" \
         -H "Content-Type: application/octet-stream" \
         --data-binary @"$SRC" "$UP?name=$NAME")
  T1=$(date +%s)
  if [ "$CODE" = "201" ]; then
    echo "          OK $((T1 - T0))s"
  else
    echo "          失败 HTTP $CODE（runs/.tmp/up_${NAME}.json）" >&2
    FAIL=$((FAIL + 1))
  fi
done

# ---------- 4. 汇总 ----------
echo
echo "release 现有资产："
curl -s -H "$AUTH" "$API/releases/$RID/assets?per_page=100" \
  -o runs/.tmp/assets.json
python - "$OWNER" "$REPO" "$TAG" <<'PY'
import json, sys
owner, repo, tag = sys.argv[1:4]
d = json.load(open("runs/.tmp/assets.json", encoding="utf-8"))
tot = 0
for a in d:
    tot += a["size"]
    print(f"  {a['name']:26s} {a['size']/1048576:7.1f} MB  {a['state']}")
print(f"  合计 {tot/1048576:.1f} MB / {len(d)} 个")
print(f"\n  https://github.com/{owner}/{repo}/releases/tag/{tag}")
PY

echo
[ "$FAIL" = "0" ] && echo "[完成] 全部成功" || echo "[注意] $FAIL 个未完成"
exit $FAIL
