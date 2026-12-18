#!/usr/bin/env python3
"""Three-stage SFT for the search pipeline using TRL SFTTrainer."""
import argparse
import os
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer

from infer_beam_topk import DEFAULT_PREFIX_CACHE
from sid_ranking_eval import BEST_METRIC, K, RankingSFTTrainer, load_ranking_data


MODEL = "/data/WindSigh/qilin/Qwen2.5-0.5B-Instruct-SID-RQ512-256-128-OPQ64x2"
ROOT = Path("/data2/WindSigh/qilin")

STAGE_DEFAULTS = {
    1: {"epochs": 1.0, "learning_rate": 5e-5, "batch_size": 64, "gradient_accumulation_steps": 1},
    2: {"epochs": 3.0, "learning_rate": 5e-5, "batch_size": 64, "gradient_accumulation_steps": 1},
    3: {"epochs": 10.0, "learning_rate": 5e-5, "batch_size": 256, "gradient_accumulation_steps": 1},
}


def stage_paths(stage: int):
    if stage == 1:
        return ROOT / "sid_alignment/sid_alignment.jsonl", ROOT / "sft_search/stage1_sid_alignment"
    if stage == 2:
        return ROOT / "search_alignment/all_positive/search_alignment.jsonl", ROOT / "sft_search/stage2_search_alignment"
    if stage == 3:
        return ROOT / "chronological/search_sid_ranking/all_positive/train.jsonl", ROOT / "sft_search/stage3_search_ranking"
    raise ValueError("stage must be 1, 2, or 3")


def resolve_batch(stage, max_length=None, batch_size=None, packing=None):
    size = STAGE_DEFAULTS[stage]["batch_size"] if batch_size is None else batch_size
    length = (300 if stage == 3 else 1024) if max_length is None else max_length
    if packing is None:
        # Already submitted Stage 3 jobs explicitly request the old packed 1024 x 48 profile.
        packing = stage != 3 or (max_length, batch_size) == (1024, 48)
    return length, size, packing


def encode_targets(batch, tokenizer, limit):
    # Preserve the generation prefix exactly. Supervise answer and EOS only.
    prompts, answers = [], []
    if 'prompt' in batch:
        chats = (p + c for p, c in zip(batch['prompt'], batch['completion'], strict=True))
    else:
        chats = batch['messages']  # legacy data
    for chat in chats:
        if [m['role'] for m in chat] != ['system', 'user', 'assistant']:
            raise ValueError('Expected one system/user/assistant exchange')
        prompts.append(tokenizer.apply_chat_template(chat[:-1], tokenize=False, add_generation_prompt=True))
        answers.append(chat[-1]['content'])
    inputs, labels = [], []
    for prefix, target in zip(tokenizer(prompts, add_special_tokens=False)['input_ids'],
                              tokenizer(answers, add_special_tokens=False)['input_ids'], strict=True):
        target = target + [tokenizer.eos_token_id]
        if len(prefix) + len(target) > limit:
            raise ValueError(f'Example exceeds {limit} tokens; refusing to truncate the target')
        inputs.append(prefix + target)
        labels.append([-100] * len(prefix) + target)
    return {'input_ids': inputs, 'labels': labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--eval-data", type=Path, default=None)
    ap.add_argument("--prefix-cache", type=Path, default=Path(DEFAULT_PREFIX_CACHE))
    ap.add_argument("--eval-batch-size", type=int, default=4, help=f"Search requests per device, {K} beams each")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--max-length", type=int, help="Default 300 for Stage 3, 1024 otherwise")
    ap.add_argument("--packing", action=argparse.BooleanOptionalAction, default=None,
                    help="Default off for Stage 3 except the legacy explicit 1024 x 48 profile")
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--learning-rate", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--gradient-accumulation-steps", type=int, default=None)
    ap.add_argument("--save-steps", type=int, default=1000)
    ap.add_argument("--save-total-limit", type=int, default=2)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--resume-from-checkpoint", default=None)
    args = ap.parse_args()

    default_data, default_output = stage_paths(args.stage)
    data_path = args.data or default_data
    output_dir = args.output_dir or default_output
    output_dir.mkdir(parents=True, exist_ok=True)
    defaults = STAGE_DEFAULTS[args.stage].copy()
    epochs = args.epochs if args.epochs is not None else defaults["epochs"]
    learning_rate = args.learning_rate if args.learning_rate is not None else defaults["learning_rate"]
    args.max_length, batch_size, packing = resolve_batch(
        args.stage, args.max_length, args.batch_size, args.packing
    )
    print(f"stage={args.stage} max_length={args.max_length} batch_size={batch_size} packing={packing}", flush=True)
    grad_acc = (
        args.gradient_accumulation_steps
        if args.gradient_accumulation_steps is not None
        else defaults["gradient_accumulation_steps"]
    )

    swanlab_enabled = os.environ.get("SWANLAB_DISABLED", "0").lower() not in {
        "1",
        "true",
        "yes",
    }
    if swanlab_enabled:
        import swanlab

        swanlab.init(
            project=os.environ.get("SWANLAB_PROJECT", "qilin"),
            workspace=os.environ.get("SWANLAB_WORKSPACE", "WindSigh"),
            experiment_name=f"search_sft_stage{args.stage}",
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

    dataset = load_dataset("json", data_files=str(data_path), split="train")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = dataset.map(encode_targets, batched=True, batch_size=256,
                          fn_kwargs={'tokenizer': tokenizer, 'limit': args.max_length},
                          remove_columns=dataset.column_names, num_proc=10,
                          desc='SFT: answer + EOS labels')

    trainer_cls = SFTTrainer
    ranking_kwargs = {}
    if args.stage == 3:
        eval_path = args.eval_data or data_path.with_name("inference.jsonl")
        trainer_cls = RankingSFTTrainer
        ranking_kwargs = {
            "eval_dataset": load_ranking_data(eval_path, tokenizer, args.max_length),
            "prefix_cache": args.prefix_cache,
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
        model_init_kwargs={
            "dtype": torch.bfloat16,
            "attn_implementation": "flash_attention_2",
        },
        logging_steps=args.logging_steps,
        save_strategy="epoch",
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
        model=args.model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        **ranking_kwargs,
    )
    sample = trainer.train_dataset[:48]['labels']
    if not all(-100 in row and any(x != -100 for x in row) for row in sample):
        raise RuntimeError('Bad SFT loss mask')
    print('SFT answer + EOS mask verified on prepared rows', len(sample), flush=True)
    try:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        trainer.save_model(str(output_dir / "final"))
        tokenizer.save_pretrained(output_dir / "final")
    finally:
        if swanlab_enabled:
            swanlab.finish()
    print(
        f"stage={args.stage} epochs={epochs} lr={learning_rate} "
        f"batch_size={batch_size} grad_acc={grad_acc} "
        f"data={data_path} output={output_dir / 'final'}"
    )


if __name__ == "__main__":
    main()
