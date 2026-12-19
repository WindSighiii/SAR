#!/bin/bash
#SBATCH --job-name=sft
#SBATCH --partition=gpu
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=120G
#SBATCH --time=3-00:00:00
#SBATCH --output=/data/WindSigh/qilin/logs/sft_%j.out
#SBATCH --error=/data/WindSigh/qilin/logs/sft_%j.err

set -euo pipefail

cd /data/WindSigh/qilin/SAR
export TOKENIZERS_PARALLELISM=false

STAGE="${STAGE:-all}"
CONFIG_DIR="${CONFIG_DIR:-SFT/configs}"

if [[ "$STAGE" == "all" ]]; then
  /data/WindSigh/conda_envs/trl/bin/python -m SFT.train_sft \
    --stage 1 --config "$CONFIG_DIR/stage1.yaml"

  /data/WindSigh/conda_envs/trl/bin/python -m SFT.train_sft \
    --stage 2 --config "$CONFIG_DIR/stage2.yaml"

  /data/WindSigh/conda_envs/trl/bin/python -m SFT.train_sft \
    --stage 3 --config "$CONFIG_DIR/stage3.yaml"
else
  /data/WindSigh/conda_envs/trl/bin/python -m SFT.train_sft \
    --stage "$STAGE" --config "${CONFIG:-$CONFIG_DIR/stage${STAGE}.yaml}"
fi
