# 天翼 18 的动作维顺序与预测长度

相对 main，这个版本保留了训练实际加载的 data_loader、变换和训练监控，以及两份使用不同动作布局的现场配置。00139 是 18 维、50 步，00136 是 20 维、10 步。目录内的构建和校验脚本记录了各自的 runtime 来源。00139 的历史运行在 step 0 因有限标量 loss 1.01635 超过旧门限而退出。本分支用于复查该次实验，训练可用性需按当前门限另行验证。

## 代码版本

分支 `train/pi05-action-layout-horizon` 从 `train/pi05-cty-grip-release` 的 `482e44dca6f2` 派生。对照的 main 为 `215abfb217db`。

## 环境与入口

使用天翼 OpenPI PyTorch 环境，准备对应数据、权重和各自布局的 norm_stats。prepare_runtime.py 与 make_runtime.py 引用原机的目录和上一版 runtime，重建时先在独立副本中改好挂载路径。

从仓库根目录执行以下命令。

```bash
python scripts/train_from_yaml.py --config examples/cty_action_layout/ah50/train.yaml --dry-run
python scripts/train_from_yaml.py --config examples/cty_action_layout/delta20/00136/train.yaml --dry-run
```

## 发布核对

在单进程 CPU 上调用本分支实际训练入口的 _guard_action_dims。step 0 的有限标量 1.01635 仅记录。同一维在 step 72、73、74 连续达到中位数的 14.3 倍时，第 74 步触发；NaN 立即触发。旧日志只提供单步数值，无法据此断定原实验能继续多少步。
