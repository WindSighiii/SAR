# SAR

SAR 的代码按运行职责组织：

```text
SAR/
├── infer/                 # 推理、受限 SID 解码、离线评估
│   ├── infer_beam_topk.py
│   ├── build_sid_prefix_cache.py
│   └── evaluate_models.py
├── SFT/                   # 三阶段 SFT、Stage 3 排序评估
│   ├── warmup.py
│   ├── train_sft.py
│   ├── train_sft.slurm
│   ├── configs/
│   │   ├── warmup.yaml
│   │   ├── stage1.yaml
│   │   ├── stage2.yaml
│   │   └── stage3.yaml
│   └── sid_ranking_eval.py
├── OPD/                   # 单 Teacher 蒸馏
│   ├── train.py
│   ├── train.slurm
│   └── sid_distillation_trainer.py
├── data_process/          # 原始数据读取和处理脚本
├── data/                  # 处理后的 parquet、JSONL、SID cache 和统计结果
├── models/                # SFT 和评估模型 checkpoint
├── eval_results/          # 评估结果
├── expand_sid_vocab.py    # 模型词表准备
├── stats_prompt_lengths.py
└── sample_qilin_sid_tokens.py
```

所有入口都从 `SAR/` 根目录以模块方式运行，这样目录移动后导入路径不依赖当前脚本所在位置：

```bash
python -m SFT.train_sft --stage warmup
python -m SFT.train_sft --stage 1 --config SFT/configs/stage1.yaml
python -m SFT.train_sft --stage 2 --config SFT/configs/stage2.yaml
python -m SFT.train_sft --stage 3 --config SFT/configs/stage3.yaml
python -m infer.infer_beam_topk --model /path/to/model --input /path/to/test.jsonl --output /path/to/predictions.jsonl
python -m infer.build_sid_prefix_cache --sid-parquet /path/to/sids.parquet --tokenizer /path/to/model --output /path/to/sid_prefix_cache.npz
python -m OPD.train --student /path/to/student --teacher /path/to/teacher --data /path/to/opd.jsonl --output-dir /path/to/output
```

数据处理脚本也从 `SAR/` 根目录以模块方式运行，默认把结果写入并行的 `data/`：

```bash
python -m data_process.build_sid_alignment
python -m data_process.build_search_alignment
python -m data_process.build_recommendation_alignment
python -m data_process.build_search_sid_ranking
python -m data_process.build_behavioral_datasets
```

原始 Qilin 数据默认位于 `/data/WindSigh/qilin/Qilin`。迁移机器时可以设置 `QILIN_RAW_ROOT` 和 `QILIN_DATA_ROOT`，不需要修改脚本。

对应的 Slurm 提交脚本也已经改为 `python -m ...` 形式：

- `SFT/train_sft.slurm`
- `infer/infer_beam_topk.slurm`
- `OPD/train.slurm`

## SFT 配置

默认顺序为 Warmup → Stage 1 → Stage 2 → Stage 3。Warmup 需要 PEFT，仅读取 Stage 1 数据的 `task=note_to_sid`，空 think 块和提示词不计损失，只监督五个 SID token 和 EOS。骨干的 q/k/v/o、gate/up/down 投影训练 LoRA（r=16，α=32），共享的输入 embedding 和 lm_head 整张权重全量更新，其余参数冻结。学习率 1e-4，1 epoch，每卡 64，不 packing。

```bash
# 单机八卡，global batch = 512；也可用下方 Slurm 命令替代
torchrun --standalone --nproc-per-node=8 -m SFT.train_sft --stage warmup
STAGE=warmup sbatch --gres=gpu:8 SFT/train_sft.slurm
```

Warmup 只导出合并 LoRA 后的完整模型 `warmup/final`，不保存中途断点。完成后再启动 Stage 1（全参，2 epochs，5e-5）。自定义 Warmup 输出目录时需同步修改 Stage 1 的 `model`；跳过 Warmup 时用 `--model` 指向原始扩词模型。Slurm 默认 `STAGE=all` 串行执行四阶段，默认单卡。

训练参数统一使用 YAML 管理，默认配置分别位于：

- `SFT/configs/warmup.yaml`

- `SFT/configs/stage1.yaml`
- `SFT/configs/stage2.yaml`
- `SFT/configs/stage3.yaml`

配置中的 `model`、`data`、`output_dir`、batch size、packing、学习率、训练轮数、保存和日志参数都可以直接修改。命令行参数优先级高于 YAML，例如：

```bash
python -m SFT.train_sft \
  --stage 1 \
  --config SFT/configs/stage1.yaml \
  --batch-size 128 \
  --no-packing
```

上面的命令只覆盖本次运行的 batch size 和 packing，不会修改 YAML 文件。也可以通过 Slurm 脚本选择阶段：

```bash
STAGE=1 sbatch SFT/train_sft.slurm
STAGE=3 CONFIG=SFT/configs/stage3.yaml sbatch SFT/train_sft.slurm
```
