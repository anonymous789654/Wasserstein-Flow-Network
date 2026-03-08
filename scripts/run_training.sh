#!/bin/bash
# run_training.sh
# Entry script for distributed or single-node WFN training

CONFIG_PATH="configs/training.yaml"
GPUS=1

if [ $# -gt 0 ]; then
    CONFIG_PATH=$1
fi

echo "Starting WFN training with config: $CONFIG_PATH"
python training/train.py --config $CONFIG_PATH
