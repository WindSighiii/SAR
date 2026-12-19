#!/bin/bash
#SBATCH --job-name=search_opd
#SBATCH --partition=gpu
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/data/WindSigh/qilin/logs/search_opd_%j.out
#SBATCH --error=/data/WindSigh/qilin/logs/search_opd_%j.err

set -euo pipefail
cd /data/WindSigh/qilin/SAR
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export SWANLAB_MODE="${SWANLAB_MODE:-local}"
export SWANLAB_PROJECT="${SWANLAB_PROJECT:-qilin}"
exec /data/WindSigh/conda_envs/trl/bin/python -m SFT.opd.train "$@"
