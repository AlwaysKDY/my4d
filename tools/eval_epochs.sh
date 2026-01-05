#!/usr/bin/env bash

# 脚本用法提示
if [ $# -lt 2 ]; then
    echo "Usage: bash $0 CONFIG_PATH CHECKPOINT_DIR [START_EPOCH] [END_EPOCH]"
    echo "Example: CUDA_VISIBLE_DEVICES=0,1 bash $0 projects/configs/w4d/default.py work_dirs/w4d_experiment 16 24"
    exit 1
fi

CONFIG=$1
CKPT_DIR=$2
START_EPOCH=${3:-16}  # 默认从第16个epoch开始
END_EPOCH=${4:-24}    # 默认到第24个epoch结束
PORT=${PORT:-29505}   # 默认端口，防止冲突

# 1. 自动计算可见的 GPU 数量
# 如果 CUDA_VISIBLE_DEVICES 未设置，默认使用 nvidia-smi 能够发现的所有 GPU 数量
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    GPUS=$(nvidia-smi -L | wc -l)
else
    # 通过计算逗号数量+1来确定 GPU 数量
    GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
fi

echo "Detected $GPUS GPUs for evaluation."

# 2. 设置 PYTHONPATH 确保能找到项目模块
PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \

# 3. 循环遍历 Checkpoint
for i in $(seq $START_EPOCH $END_EPOCH); do
    CKPT="$CKPT_DIR/epoch_$i.pth"
    
    # 检查文件是否存在
    if [ -f "$CKPT" ]; then
        echo "========================================================================"
        echo "Evaluating Epoch $i: $CKPT"
        echo "========================================================================"
        
        # 调用 torch.distributed.launch 启动 test.py
        # 注意：这里直接调用 test.py 而不是 dist_test.sh，因为可以直接控制参数
        python -m torch.distributed.launch \
            --nproc_per_node=$GPUS \
            --master_port=$PORT \
            $(dirname "$0")/test.py \
            $CONFIG \
            $CKPT \
            --launcher pytorch \
            --eval bbox \
            --out $CKPT_DIR/results_epoch_$i.pkl  # 可选：保存pkl结果文件
            
    else
        echo "Warning: Checkpoint $CKPT not found, skipping..."
    fi
done