#!/usr/bin/env bash
set -Eeuo pipefail

# 让非交互式 shell 也能使用 conda deactivate。
if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda deactivate || true
fi

pids=()

cleanup() {
    echo "正在停止摄像头和机械臂进程..."
    for pid in "${pids[@]}"; do
        kill -- "-${pid}" 2>/dev/null || kill "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "启动 ORBBEC 摄像头..."
setsid bash -c 'cd ~/camera_ros/scripts && exec bash start_orbbec_camera.sh' &
pids+=("$!")

echo "启动 RealSense 摄像头..."
setsid bash -c 'cd ~/camera_ros/scripts && exec bash start_realsense_camera.sh' &
pids+=("$!")

echo "启动双机械臂..."
setsid bash -c 'cd ~/piper_ros && exec bash start_multi_piper.sh' &
pids+=("$!")

echo "全部启动完成。按 Ctrl+C 停止。"
wait
