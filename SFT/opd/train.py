"""Run single-teacher OPD with an already prepared TRL prompt dataset."""

import argparse
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer
from trl import DistillationConfig

from infer.infer_beam_topk import default_prefix_cache
from SFT.opd.sid_distillation_trainer import SID_LENGTH, SIDDistillationTrainer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True, help="Student SFT checkpoint")
    parser.add_argument("--teacher", type=Path, required=True, help="Frozen teacher SFT checkpoint")
    parser.add_argument("--data", type=Path, required=True, help="OPD JSONL with a prompt column")
    parser.add_argument("--output-dir", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prefix-cache", type=Path, default=None)
    group.add_argument("--no-trie", action="store_true", help="Use native TRL sampling")
    parser.add_argument("--beta", type=float, default=1.0, help="0 forward KL, 0.5 JSD, 1 reverse KL")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--cpu", action="store_true", help="Run CPU smoke tests in FP32 with SDPA")
    parser.add_argument("--attention", choices=["flash_attention_2", "sdpa"], default="flash_attention_2")
    parser.add_argument("--report-to", choices=["none", "swanlab"], default="none")
    args = parser.parse_args()
    if not 0 <= args.beta <= 1 or args.temperature <= 0:
        parser.error("Use 0 <= beta <= 1 and temperature > 0")
    if args.student.resolve() == args.teacher.resolve():
        parser.error("Choose distinct student and teacher checkpoints")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("Use a new or empty output directory")
    return args


def load_prompts(path):
    dataset = load_dataset("json", data_files=str(path), split="train")
    if "prompt" not in dataset.column_names or not len(dataset):
        raise ValueError("Expected a non-empty OPD JSONL with a 'prompt' column")
    return dataset


def shared_tokenizer(student, teacher):
    tokenizer = AutoTokenizer.from_pretrained(student, local_files_only=True, padding_side="left")
    other = AutoTokenizer.from_pretrained(teacher, local_files_only=True)
    if tokenizer.get_vocab() != other.get_vocab():
        raise ValueError("Teacher and student token-to-ID mappings differ")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def main():
    args = parse_args()
    tokenizer = shared_tokenizer(args.student, args.teacher)
    cache = None if args.no_trie else (args.prefix_cache or default_prefix_cache(tokenizer))
    if cache is not None and not cache.is_file():
        raise FileNotFoundError(cache)
    dataset = load_prompts(args.data)
    model_kwargs = dict(
        dtype="float32" if args.cpu else "bfloat16",
        attn_implementation="sdpa" if args.cpu else args.attention,
        local_files_only=True,
    )
    config = DistillationConfig(
        output_dir=str(args.output_dir),
        model_init_kwargs=model_kwargs,
        teacher_model_init_kwargs=model_kwargs.copy(),
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        gradient_checkpointing=False,
        use_cpu=args.cpu,
        bf16=not args.cpu,
        use_vllm=False,
        max_completion_length=SID_LENGTH,
        temperature=args.temperature,
        beta=args.beta,
        top_k=0,
        top_p=1.0,
        logging_steps=10,
        logging_first_step=True,
        save_strategy="epoch",
        save_total_limit=2,
        report_to=args.report_to,
        run_name=args.output_dir.name,
    )
    trainer = SIDDistillationTrainer(
        model=str(args.student),
        teacher_model=str(args.teacher),
        processing_class=tokenizer,
        args=config,
        train_dataset=dataset,
        prefix_cache=cache,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir / "final"))


if __name__ == "__main__":
    main()
