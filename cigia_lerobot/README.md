# LeRobot Docker 使用说明

本仓库参考 [Hugging Face LeRobot](https://github.com/huggingface/lerobot)，并适配
[AgileX 数据工具](https://github.com/agilexrobotics/data_tools)。Docker 环境定义位于相邻的
`aloha` 仓库，已经包含 Ubuntu 22.04、CUDA 12.8、ROS 2 Humble、FFmpeg 7 和独立的
`lerobot` Conda 环境。

## 1. 进入 Docker

在宿主机执行：

```bash
cd /home/cigai-24-3/CIGAI_code/VLA/songling/aloha
CONDA_ENV=lerobot docker compose run --rm -w /workspace/lerobot aloha
```

容器启动后当前目录是 `/workspace/lerobot`，宿主机的
`/home/cigai-24-3/CIGAI_code/VLA/songling/lerobot` 会挂载到这里，因此代码修改会立即生效。

验证 GPU 和环境：

```bash
python -c "import lerobot, torch; print(lerobot.__version__); print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
ffmpeg -version | head -1
```

## 2. 切换 Conda 环境

用上面的命令进入时，`lerobot` 环境会自动激活。可用以下命令检查：

```bash
echo "$CONDA_DEFAULT_ENV"
conda env list
```

在容器内手动切换环境：

```bash
conda activate lerobot  # LeRobot 训练和推理
conda activate aloha    # ALOHA 代码环境
```

退出容器：

```bash
exit
```

## 3. 数据和输出目录

当前 compose 默认只挂载代码。如果数据和 checkpoint 位于宿主机其他目录，需要在
`aloha/compose.yaml` 的 `volumes` 下增加映射，例如：

```yaml
volumes:
  - ../lerobot:/workspace/lerobot
  - /home/cigai-24-3/data_lerobot:/workspace/data_lerobot
  - /home/cigai-24-3/checkpoint_lerobot:/workspace/checkpoint_lerobot
```

修改后重新进入容器，不需要重新构建镜像。

## 4. 训练 ACT 策略

进入容器后执行：

```bash
cd /workspace/lerobot

lerobot-train \
  --dataset.repo_id=data \
  --dataset.root=/workspace/data_lerobot \
  --policy.type=act \
  --policy.device=cuda \
  --policy.repo_id=data \
  --output_dir=/workspace/checkpoint_lerobot \
  --job_name=data \
  --batch_size=1 \
  --eval.batch_size=1 \
  --wandb.enable=false
```

也可以直接使用 Python 入口：

```bash
python src/lerobot/scripts/train.py --help
```

训练前请按实际位置修改 `--dataset.root`、`--dataset.repo_id` 和 `--output_dir`。
显存允许时可增大 `--batch_size`。checkpoint 会写入 `--output_dir`。

不进入交互式容器，直接从宿主机启动训练：

```bash
cd /home/cigai-24-3/CIGAI_code/VLA/songling/aloha
CONDA_ENV=lerobot docker compose run --rm -w /workspace/lerobot aloha \
  lerobot-train \
  --dataset.repo_id=data \
  --dataset.root=/workspace/data_lerobot \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir=/workspace/checkpoint_lerobot \
  --job_name=data \
  --batch_size=1 \
  --eval.batch_size=1 \
  --wandb.enable=false
```

## 5. ROS 2 真机推理

进入容器后，确认 ROS 2 节点、相机和机械臂已经就绪，然后执行：

```bash
cd /workspace/lerobot/scripts

python lerobot_inference-ros2.py \
  --policy act \
  --pretrained_model_name_or_path \
  /workspace/checkpoint_lerobot/checkpoints/100000/pretrained_model
```

当前 KINGSTON 盘上的 `songlin_agx` ACT 模型可直接这样启动。模型目录以只读方式挂载，
无需复制 checkpoint：

```bash
cd /home/cigai-24-3/CIGAI_code/VLA/songling/aloha

CONDA_ENV=lerobot docker compose run --rm \
  -w /workspace/lerobot \
  -v /media/cigai-24-3/KINGSTON/1/songlin_agx_ACT_bs64_steps10101_0714_165248:/workspace/model:ro \
  aloha python scripts/lerobot_inference-ros2.py \
  --policy act \
  --pretrained_model_name_or_path \
  /workspace/model/checkpoints/010101/pretrained_model
```

该推理脚本兼容此模型使用的独立 preprocessor/postprocessor 保存格式，并会按照
`config.json` 自动把三路相机图像缩放为 `224 × 224`。默认订阅三路相机和双臂关节话题；
正式控制前请先核对下方 `--help` 中的话题参数与机器人实际话题一致。

把 checkpoint 路径替换为实际训练结果。如果使用 USB、串口或 CAN 设备，需要在
`aloha/compose.yaml` 中配置相应的 `devices`；若推理节点需要连接宿主机 ROS 2，当前
compose 的 host 网络模式可直接使用相同的 `ROS_DOMAIN_ID`。

常用检查命令：

```bash
python -c "import rclpy, cv_bridge; print('ROS 2 Python OK')"
ros2 topic list
python /workspace/lerobot/scripts/lerobot_inference-ros2.py --help
```

## 6. 常见问题

- `torch.cuda.is_available()` 为 `False`：先在宿主机运行 `nvidia-smi`，并检查 NVIDIA Container Toolkit。
- 找不到数据：确认宿主机目录已经映射到容器，并使用容器路径 `/workspace/...`。
- 找不到 checkpoint：检查训练输出中的实际 step，替换示例中的 `100000`。
- 找不到串口/CAN：在 `compose.yaml` 增加设备映射后重新创建容器。
- 查看全部参数：运行 `lerobot-train --help` 或推理脚本的 `--help`。
