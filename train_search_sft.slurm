#!/bin/bash
#SBATCH --job-name=search_sft
#SBATCH --partition=gpu
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=120G
#SBATCH --time=3-00:00:00
#SBATCH --output=/data/WindSigh/qilin/logs/search_sft_%j.out
#SBATCH --error=/data/WindSigh/qilin/logs/search_sft_%j.err

set -euo pipefail

cd /data/WindSigh/qilin/SAR
export TOKENIZERS_PARALLELISM=false

STAGE="${STAGE:-all}"
MODEL="${MODEL:-/data/WindSigh/qilin/Qwen2.5-0.5B-Instruct-SID-RQ512-256-128-OPQ64x2}"

if [[ "$STAGE" == "all" ]]; then
  /data/WindSigh/conda_envs/trl/bin/python train_search_sft.py \
    --stage 1 --model "$MODEL" --max-length 1024

  /data/WindSigh/conda_envs/trl/bin/python train_search_sft.py \
    --stage 2 \
    --model /data2/WindSigh/qilin/sft_search/stage1_sid_alignment/final \
    --max-length 1024

  /data/WindSigh/conda_envs/trl/bin/python train_search_sft.py \
    --stage 3 \
    --model /data2/WindSigh/qilin/sft_search/stage2_search_alignment/final \
    --max-length 300 --batch-size 256 --no-packing
else
  /data/WindSigh/conda_envs/trl/bin/python train_search_sft.py \
    --stage "$STAGE" --model "$MODEL"
fi
