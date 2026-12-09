# 江算 C 的 00108 RGB、左腕深度与双腕力矩训练

相对 main，父分支提供 pi05_aloha_rgb_depth_left_ft 的输入映射，本分支收录江算 C 实验 YAML。它使用三路 RGB、左腕深度和双腕六维力/力矩，预测 50 步，8 卡全局 batch 384。现场相机丢弃概率均为零，FAKTUAL 关闭。

## 代码版本

分支 `train/pi05-rgb-left-depth-ft-00108` 从 `train/pi05-rgb-depth-ft-yaml` 的 `3b581a46ad4c` 派生。对照的 main 为 `215abfb217db`。

## 环境与入口

在匹配的 OpenPI PyTorch 环境中准备 00108 v2.1、对应统计和 pi05_fixed 权重，按挂载位置调整 data.repo_id、assets 和 pytorch_weight_path。

从仓库根目录执行以下命令。

```bash
python scripts/train_from_yaml.py --config configs/train_pi05_ppu8_00108_rgb_depth_left_ft.yaml --dry-run
```

## 发布核对

用本机同版 00108 v2.1 作 dry-run，仅替换数据挂载路径。配置解析得到 8 卡全局 batch 384、每 epoch 63 步、100 epoch 共 6300 步，深度归一化与相机配置均被识别。
