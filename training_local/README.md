# 晚期互补专家训练记录

新增成员是 t0_tiny320_full 的第 10 epoch EMA 终点，非最佳单模 checkpoint。仅使用官方 train 标签，valid 曾用于开发比较及候选选择；不是盲验。原训练参数与曲线见 training_history.json，实际实现差异见 v72_protocol_audit.json。

train_v72.py 及依赖为原工作区训练入口存档，读取原工作区的原生 320 缓存；meta.json 需含原始 train.csv 同序的 labels、study_ids、subject_ids 与 n，images.npy 为 uint8 灰度 N×320×320。上游初始化为包内声明的 torchvision ImageNet-1K V1。

转换：export_v72_peer.py --ckpt <训练产物目录> --which last --out <输出>。读出重拟合使用父包 training_team/refit_peer_readout.py：指定新增 checkpoint，只读取官方 train，C=.01 balanced，share=.1。推理始终加载冻结参数。
