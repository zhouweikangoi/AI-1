# 提交材料包（staging 区）—— 对齐官方附录A 的 zip 骨架

> 创建：2026-10-27 ｜ 依据：`09-官方参赛规则与补充说明·解读.md` 第二节
> 这里是**组装区**，不是工作区。平时代码在 `code/` 训练，最终打包时把指定文件
> **复制**进来（不要在两处同时改，以 `code/` 为源）。

## 当前状态

| 官方要求 | 状态 | 说明 |
|---|---|---|
| `code/train.py` | ✅ 源在 `code/train.py` | 打包时复制 |
| `code/predict.py` | ✅ 源在 `code/predict.py` | 推理唯一实现，cost.py 与其共用 |
| `code/model.py` | ✅ 源在 `code/model.py` | 骨干+头，训练/推理共用 |
| `code/utils.py` | ✅ 用 `code/xray_io.py` + `code/metrics.py` 充当 | 官方命名是"建议"，可在 README 里说明对应关系；稳妥起见打包时把 xray_io.py 改名/复制为 utils.py 并同步 import |
| `code/requirements.txt` | ✅ 已写 | **对齐官方环境**（torch 2.10 / tv 0.25 / Py3.12），不是本地开发版本 |
| `model/` | ⬜ 空 | 打包时放 `runs/<最终tag>/best.pt` |
| `pretrain_model/` | ⬜ 空 | 打包时放所用预训练权重 `.pth`（仅最终用到的） |
| `licenses/` | ✅ torchvision BSD-3 已放入 | 若最终用 timm 等其他来源，逐个补许可证全文 |
| `cost.py` | ✅ 源在 `code/cost.py` | 已按第7条口径实现并自测通过 |
| `模型核验材料与数据申明清单.xlsx` | ✅ 模板已建 | A1-A6 已填 B0；换骨干/改决策后**必须同步更新** |
| `submission.csv` | ⬜ | 打包时放**历史最高分**那份 |

## 打包日清单（11/11 前后执行）

```bash
# 1. 复制代码（以 code/ 为源）
cp code/{train.py,predict.py,model.py,cost.py,xray_io.py,metrics.py,data.py} submission_pkg/code/
# 2. 复制权重
cp runs/<最终tag>/best.pt            submission_pkg/model/
cp ~/.cache/torch/hub/checkpoints/<所用权重>.pth submission_pkg/pretrain_model/
# 3. 复制最高分 csv
cp submission_best.csv               submission_pkg/submission.csv
# 4. 核对 xlsx（骨干变了就重填 A1-A5，含新 SHA-256）
# 5. 压缩
cd submission_pkg && zip -r ../队伍名_最终提交材料.zip .
```

## 红线自查（打包前最后过一遍）

- [ ] xlsx A5 的 SHA-256 与 `pretrain_model/` 里权重文件**实测一致**（用 `certutil -hashfile xx SHA256` 复核）
- [ ] `cost.py` 与 `predict.py` 跑出的结果和 `submission.csv` 逐 Study 一致（脚本自带比对）
- [ ] 模型解压后合计 ≤500MB（`model/` + `pretrain_model/` + 引擎文件）
- [ ] 未把训练产物/中间 ckpt/多格式权重混进包
- [ ] xlsx B1（验证集使用）与实际做法一致——**漏报=轻度违规**
