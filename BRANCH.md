# 这条分支

当前分支：`train/pi05-mem6f-grip-release`

夹爪和工位编号之上的 6 帧记忆。入口仍是 `scripts/train_from_yaml.py`。`use_visual_memory` 和 `use_proprioceptive_memory` 默认 false。打开后，`mem_history.py` 按数据集原始帧率取 1 秒间隔，`mem_attach.py` 在套 DDP 之前接上视觉时间注意力和本体线性层。

## 相对 main

`main` 是上游 OpenPI，提交 `215abfb`。上面没有本仓库这些 `train/pi05-*` 分支里的训练入口、夹爪加权、记忆或深度前缀。检出 `main` 看不到下表里的代码。

本分支接在 train/pi05-grip-release-embodiment 后面。`247ef09` 之后分成三支，不能互相代替：

- 本机训练入口，然后是相机 dropout、夹爪、工位、记忆
- TongBot 资源监视，然后是深度，另有一条 loss 探针
- TensorBoard 调试日志

| 分支 | 接在 | 这一层多出来的 |
|---|---|---|
| `train/pi05-action-dim-monitor` | main 上的 TongBot 配置 247ef09 | 本机 dataloader、tokenizer、PyTorch trainer |
| `train/pi05-camera-drop-faktual` | train/pi05-action-dim-monitor | 相机 dropout 和 FAKTUAL，默认关 |
| `train/pi05-cty-grip-release` | train/pi05-camera-drop-faktual | 夹爪合拢和打开的 smoothstep 加权 |
| `train/pi05-grip-release-embodiment` | train/pi05-cty-grip-release | 工位 embodiment id；needed 为 false 时不读表 |
| `train/pi05-mem6f-grip-release`（当前） | train/pi05-grip-release-embodiment | 6 帧视觉和本体记忆，默认关 |
| `tongbot` | main 上的 TongBot 配置 247ef09 | 训练资源监视改为同时采样 PPU 和 NPU |
| `train/pi05-ft-depth` | tongbot | 对齐深度走 SigLIP 进 Gemma，不走 DepthEncoder |
| `train/pi05-rgb-depth-ft-yaml` | train/pi05-ft-depth | DEPTH/FT 语言标签改成预训练的冒号格式 |
| `train/pi05-concat-depth-ft` | train/pi05-rgb-depth-ft-yaml | 可选深度和 6D 力拼进 π0.5 前缀 |
| `train/pi05-loss-probe` | tongbot | 按动作维记录 loss，维数不对就停 |
| `train/pi05-debug-log` | main 上的 TongBot 配置 247ef09 | TensorBoard 调试日志，以及按数据集和子任务的 detailed_loss |
