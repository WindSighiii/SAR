#!/bin/bash
#SBATCH --job-name=search_beam_eval
#SBATCH --partition=gpu
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=11
#SBATCH --mem=125G
#SBATCH --time=1-00:00:00
#SBATCH --output=/data/WindSigh/qilin/logs/search_beam_eval_%j.out
#SBATCH --error=/data/WindSigh/qilin/logs/search_beam_eval_%j.err

set -euo pipefail
cd /data/WindSigh/qilin/SAR
export TOKENIZERS_PARALLELISM=false

/data/WindSigh/conda_envs/trl/bin/python -m infer.infer_beam_topk \
  --model /data/WindSigh/qilin/SAR/models/sft_search_qwen3/stage3_search_ranking/final \
  --input /data/WindSigh/qilin/SAR/data/chronological/search_sid_ranking/all_positive/test.jsonl \
  --output /data/WindSigh/qilin/SAR/data/chronological/search_sid_ranking/all_positive/test_beam10.jsonl \
  --topk 10 \
  --batch-size 16
