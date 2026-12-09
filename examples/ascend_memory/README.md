# 华为 A3 的多帧图像布局与显存修复

相对 main，父分支提供记忆训练功能。本分支归档 A3 现场补丁 mem.patch、三个修订后的模型文件和 00120 YAML。修复统一多帧图像布局，校验相机 batch 与 state 的关系，并支持视觉编码器分批计算。A3 使用的 OpenPI 平台副本和父分支的模型布局不同，因此现场源码位于 platforms/ascend_memory。

## 代码版本

分支 `fix/ascend-pi05-history-frames` 从 `train/pi05-mem6f-grip-release` 的 `d45901afb911` 派生。对照的 main 为 `215abfb217db`。

## 环境与入口

在与 A3 原 /home/pi05/openpi_src 同版的独立工作区中使用该补丁。先在仓库根执行下方命令校验已收录文件；移植到其他版本时先执行 git apply --check。在 A3 的 torch_npu 环境中运行前按本机调整 YAML 内权重、数据、统计目录。

从仓库根目录执行以下命令。

```bash
git apply --reverse --check --directory=platforms/ascend_memory examples/ascend_memory/mem.patch
```
