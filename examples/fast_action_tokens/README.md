# 江算 B 的 FAST 动作 token 训练

江算 B 的 mix112 两组配置共用动作分词。R1 用交叉熵训练离散动作 token。R2 同时训练 flow matching 和动作 token，交叉熵系数为 0.01。相对 main，变更覆盖数据变换、模型输出、损失组合和训练配置。训练入口取自江算 B 的 11 月 4 日备份，输入管线取同期归档。可用 scripts/eval_fast_token_gate_bounded_20261029.py 检查 token 输出。

## 代码版本

分支 `train/pi05-fast-action-tokens` 从 `train/pi05-cty-grip-release` 的 `482e44dca6f2` 派生。对照的 main 为 `215abfb217db`。

## 环境与入口

使用匹配的 OpenPI PyTorch 环境，准备 YAML 里的本地 FAST tokenizer、π0.5 权重与数据。先按实际挂载调整两份配置中的路径。

从仓库根目录执行以下命令。

```bash
python scripts/train_from_yaml.py --config configs/train_pi05_mix112_r1_fast.yaml --dry-run
python scripts/train_from_yaml.py --config configs/train_pi05_mix112_r2_fm_fast.yaml --dry-run
```
