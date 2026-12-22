#!/usr/bin/env python3
"""Three-stage SFT using TRL SFTTrainer.

The built-in stage defaults point to the current Qilin search datasets. Supply
``--data``, ``--eval-data`` and ``--output-dir`` to use another task.
"""
import argparse
import os
import re
from collections.abc import Mapping
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from accelerate import PartialState
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer

from infer.infer_beam_topk import default_prefix_cache
from SFT import warmup
from SFT.sid_ranking_eval import BEST_METRIC, K, RankingSFTTrainer, load_ranking_data


CONFIG_DIR = Path(__file__).resolve().parent / "configs"
CONFIG_KEYS = {
    "model", "data", "eval_data", "prefix_cache", "output_dir", "eval_batch_size",
    "max_length", "packing", "epochs", "max_steps", "learning_rate", "batch_size",
    "gradient_accumulation_steps", "save_steps", "save_total_limit", "logging_steps",
    "resume_from_checkpoint",
}


def load_stage_config(stage, config_path, overrides):
    filename = "warmup.yaml" if stage == "warmup" else f"stage{stage}.yaml"
    path = config_path or CONFIG_DIR / filename
    extra = {"lora_rank", "lora_alpha"} if stage == "warmup" else set()
    with path.open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, Mapping):
        raise ValueError(f"SFT config must contain a YAML mapping: {path}")
    unknown = set(values) - CONFIG_KEYS - extra
    if unknown:
        raise ValueError(f"Unknown keys in {path}: {sorted(unknown)}")
    values = dict(values)
    values.update({key: value for key, value in overrides.items() if value is not None})
    missing = (CONFIG_KEYS | extra) - values.keys()
    required = {"model", "data", "output_dir", "max_length", "packing", "epochs", "max_steps",
                "learning_rate", "batch_size", "gradient_accumulation_steps", "eval_batch_size",
                "save_steps", "save_total_limit", "logging_steps", "resume_from_checkpoint"}
    required |= extra
    if missing & required:
        raise ValueError(f"Missing required keys in {path}: {sorted(missing & required)}")
    for key in ("data", "eval_data", "prefix_cache", "output_dir"):
        if values.get(key) is not None:
            values[key] = Path(values[key])
    return path, values


def encode_targets(batch, tokenizer, limit, sid_groups=None):
    # Match the Qwen3 hybrid-thinking convention used by ms-swift and
    # LLaMA-Factory: non-thinking data contains only the answer, while a
    # thinking answer uses the exact ``<think>\n...\n</think>\n\n`` form.
    prompts, answers = [], []
    if 'prompt' in batch:
        chats = (p + c for p, c in zip(batch['prompt'], batch['completion'], strict=True))
    else:
        chats = batch['messages']  # legacy data

    thinking_re = re.compile(r'^<think>\n(?P<thinking>.+?)\n</think>\n\n(?P<answer>.+)$', re.DOTALL)
    for chat in chats:
        if [m['role'] for m in chat] != ['system', 'user', 'assistant']:
            raise ValueError('Expected one system/user/assistant exchange')

        answer = chat[-1]['content']
        has_think_tag = '<think>' in answer or '</think>' in answer
        match = thinking_re.fullmatch(answer) if has_think_tag else None
        if has_think_tag and (match is None or not match.group('thinking').strip()):
            raise ValueError(
                'Invalid Qwen3 think format. Use either plain answer text, or '
                '`<think>\nreasoning\n</think>\n\nanswer`; do not put an empty think block in data.'
            )

        if match is not None:
            # With real reasoning, the assistant generation prefix ends before
            # <think>, so the complete think block and answer are supervised.
            prefix = tokenizer.apply_chat_template(
                chat[:-1], tokenize=False, enable_thinking=True, add_generation_prompt=True
            )
        else:
            # With no reasoning, Qwen3 emits the official
            # <think>\n\n</think>\n\n prefix. It is context and is masked.
            prefix = tokenizer.apply_chat_template(
                chat[:-1], tokenize=False, enable_thinking=False, add_generation_prompt=True
            )

        prompts.append(prefix)
        answers.append(answer)

    inputs, labels = [], []
    for prefix, target in zip(
        tokenizer(prompts, add_special_tokens=False)['input_ids'],
        tokenizer(answers, add_special_tokens=False)['input_ids'],
        strict=True,
    ):
        if sid_groups is not None:
            warmup.validate_target(target, sid_groups)
        target = target + [tokenizer.eos_token_id]
        if len(prefix) + len(target) > limit:
            raise ValueError(f'Example exceeds {limit} tokens; refusing to truncate the target')
        inputs.append(prefix + target)
        labels.append([-100] * len(prefix) + target)
    return {'input_ids': inputs, 'labels': labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["warmup", "1", "2", "3"], required=True)
    ap.add_argument("--config", type=Path, default=None, help="YAML config; defaults to SFT/configs/stageN.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--eval-data", type=Path, default=None)
    ap.add_argument("--prefix-cache", type=Path, default=None)
    ap.add_argument("--eval-batch-size", type=int, default=None, help=f"Evaluation requests per device, {K} beams each")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--max-length", type=int, help="Default 300 for Stage 3, 1024 otherwise")
    ap.add_argument("--packing", action=argparse.BooleanOptionalAction, default=None,
                    help="Default off for Stage 3 except the legacy explicit 1024 x 48 profile")
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--learning-rate", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=None)
    ap.add_argument("--save-steps", type=int, default=None)
    ap.add_argument("--save-total-limit", type=int, default=None)
    ap.add_argument("--logging-steps", type=int, default=None)
    ap.add_argument("--resume-from-checkpoint", default=None)
    args = ap.parse_args()

    is_warmup = args.stage == 'warmup'
    if not is_warmup:
        args.stage = int(args.stage)
    overrides = {key: getattr(args, key) for key in CONFIG_KEYS}
    config_path, values = load_stage_config(args.stage, args.config, overrides)
    for key, value in values.items():
        setattr(args, key, value)
    if is_warmup and (args.packing or args.resume_from_checkpoint):
        ap.error('Warmup requires packing=false and exports only a merged final model; no resume')
    state = PartialState()
    data_path = args.data
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = args.epochs
    learning_rate = args.learning_rate
    batch_size = args.batch_size
    packing = args.packing
    print(f"config={config_path}", flush=True)
    print(f"stage={args.stage} max_length={args.max_length} batch_size={batch_size} packing={packing}", flush=True)
    grad_acc = args.gradient_accumulation_steps

    swanlab_enabled = os.environ.get("SWANLAB_DISABLED", "0").lower() not in {
        "1",
        "true",
        "yes",
    }
    if swanlab_enabled and state.is_main_process:
        import swanlab

        swanlab.init(
            project=os.environ.get("SWANLAB_PROJECT", "qilin"),
            workspace=os.environ.get("SWANLAB_WORKSPACE", "WindSigh"),
            experiment_name=f"sft_stage{args.stage}",
            config={
                "stage": args.stage,
                "model": args.model,
                "data": str(data_path),
                "epochs": epochs,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "gradient_accumulation_steps": grad_acc,
                "max_length": args.max_length,
                "packing": packing,
            },
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    with state.main_process_first():
        dataset = load_dataset("json", data_files=str(data_path), split="train")
        encode_kwargs = {'tokenizer': tokenizer, 'limit': args.max_length}
        if is_warmup:
            dataset = warmup.select_titles(dataset)
            encode_kwargs['sid_groups'] = warmup.sid_groups(tokenizer)
        dataset = dataset.map(encode_targets, batched=True, batch_size=256,
                              fn_kwargs=encode_kwargs, remove_columns=dataset.column_names,
                              num_proc=10, desc='SFT: answer + EOS labels')

    model = args.model
    model_kwargs = {'dtype': torch.bfloat16, 'attn_implementation': 'flash_attention_2'}
    if is_warmup:
        base = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, **model_kwargs)
        model = warmup.adapt_model(base, args.lora_rank, args.lora_alpha)

    trainer_cls = SFTTrainer
    ranking_kwargs = {}
    if args.stage == 3:
        eval_path = args.eval_data or data_path.with_name("inference.jsonl")
        trainer_cls = RankingSFTTrainer
        ranking_kwargs = {
            "eval_dataset": load_ranking_data(eval_path, tokenizer, args.max_length),
            "prefix_cache": args.prefix_cache or default_prefix_cache(tokenizer),
            "callbacks": [EarlyStoppingCallback(early_stopping_patience=3)],
        }

    config = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        max_steps=args.max_steps,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_acc,
        gradient_checkpointing=False,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        auto_find_batch_size=False,
        bf16=True,
        model_init_kwargs=None if is_warmup else model_kwargs,
        logging_steps=args.logging_steps,
        save_strategy="no" if is_warmup else "epoch",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="epoch" if args.stage == 3 else "no",
        eval_steps=None,
        per_device_eval_batch_size=args.eval_batch_size,
        load_best_model_at_end=args.stage == 3,
        metric_for_best_model=BEST_METRIC if args.stage == 3 else None,
        greater_is_better=True if args.stage == 3 else None,
        max_length=args.max_length,
        completion_only_loss=True,
        packing=packing,
        packing_strategy="bfd",
        eval_packing=False,
        report_to=["swanlab"] if swanlab_enabled else "none",
        remove_unused_columns=False,
        dataset_num_proc=10,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        seed=42,
    )

    trainer = trainer_cls(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100) if is_warmup else None,
        **ranking_kwargs,
    )
    if is_warmup and not warmup.tied_weight(trainer.model).requires_grad:
        raise RuntimeError('Trainer froze the shared embedding')
    sample = trainer.train_dataset[:48]['labels']
    if not all(-100 in row and any(x != -100 for x in row) for row in sample):
        raise RuntimeError('Bad SFT loss mask')
    print('SFT answer + EOS mask verified on prepared rows', len(sample), flush=True)
    try:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        if is_warmup:
            state.wait_for_everyone()
            if state.is_main_process:
                warmup.export_merged(trainer.accelerator.unwrap_model(trainer.model), tokenizer,
                                     output_dir / "final")
            state.wait_for_everyone()
        else:
            trainer.save_model(str(output_dir / "final"))
            if state.is_main_process:
                tokenizer.save_pretrained(output_dir / "final")
    finally:
        if swanlab_enabled and state.is_main_process:
            swanlab.finish()
    print(
        f"stage={args.stage} epochs={epochs} lr={learning_rate} "
        f"batch_size={batch_size} grad_acc={grad_acc} "
        f"data={data_path} output={output_dir / 'final'}"
    )


if __name__ == "__main__":
    main()
