#!/usr/bin/env python3
"""Evaluate local causal LMs on AIME25 and tinyMMLU.

The defaults follow the lm-evaluation-harness AIME25 protocol: zero-shot,
greedy decoding, and max_gen_toks=32768.  The prompts follow Qwen's model-card
recommendations for math and multiple-choice tasks.
"""
import argparse
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", choices=["aime24", "aime25", "tinymmlu", "ceval"], required=True)
    p.add_argument("--data-root", default="/data2/WindSigh/qilin/eval_datasets")
    p.add_argument("--output", required=True)
    p.add_argument("--max-new-tokens", type=int, default=32768)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--sample", action="store_true")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def chat_prompt(tokenizer, user_text, enable_thinking=None):
    messages = [{"role": "user", "content": user_text}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if enable_thinking is not None:
        kwargs["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("chat_template_kwargs", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def generate(model, tokenizer, prompt, max_new_tokens, do_sample=False):
    batch = tokenizer(prompt, return_tensors="pt", padding=True, truncation=False).to(model.device)
    with torch.inference_mode():
        generation_kwargs = dict(
            **batch,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
        if do_sample:
            generation_kwargs.update(do_sample=True, temperature=1.0, top_p=1.0, top_k=40)
        else:
            generation_kwargs.update(do_sample=False)
        out = model.generate(**generation_kwargs)
    return [tokenizer.decode(row[batch.input_ids.shape[1]:], skip_special_tokens=True) for row in out]


def extract_aime(text):
    boxed = re.findall(r"\\boxed\s*\{\s*([0-9]{1,3})\s*\}", text)
    if boxed:
        return boxed[-1]
    nums = re.findall(r"(?<![0-9])([0-9]{1,3})(?![0-9])", text)
    return nums[-1] if nums else None


def extract_choice(text):
    matches = re.findall(r'"answer"\s*:\s*"?([ABCD])', text, flags=re.I)
    if matches:
        return matches[-1].upper()
    matches = re.findall(r"(?i)(?:answer|choice)\s*[:：]?\s*\**\s*([ABCD])\b", text)
    if matches:
        return matches[-1].upper()
    matches = re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", text)
    return matches[-1].upper() if matches else None


def main():
    args = parse_args()
    model_path = Path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=True
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        use_kernels=False,
    ).eval()

    if args.dataset == "aime25":
        data = load_dataset(
            "json", data_files=str(Path(args.data_root) / "AIME25/test.jsonl"), split="train"
        )
    elif args.dataset == "aime24":
        data = load_dataset(
            "parquet", data_files=str(Path(args.data_root) / "AIME24/*.parquet"), split="train"
        )
    elif args.dataset == "tinymmlu":
        data = load_dataset(
            "parquet",
            data_files=str(Path(args.data_root) / "tinyMMLU/all/test-00000-of-00001.parquet"),
            split="train",
        )
    else:
        data = load_dataset(
            "parquet",
            data_files=str(Path(args.data_root) / "C-Eval/c_eval_test_1000_seed42.parquet"),
            split="train",
        )
    if args.limit:
        data = data.select(range(min(args.limit, len(data))))

    results = []
    for start in range(0, len(data), args.batch_size):
        rows = [data[i] for i in range(start, min(start + args.batch_size, len(data)))]
        prompts = []
        for row in rows:
            if args.dataset in ("aime24", "aime25"):
                problem = row["problem"] if args.dataset == "aime25" else row["Problem"]
                user = (
                    f"Solve this AIME problem. Please reason step by step and put your "
                    f"final answer within \\boxed{{}}.\n\n{problem}"
                )
            else:
                if args.dataset == "ceval":
                    choices = "\n".join(f"{letter}. {row[letter]}" for letter in "ABCD")
                else:
                    choices = "\n".join(f"{chr(65+j)}. {c}" for j, c in enumerate(row["choices"]))
                user = (
                    "Answer this multiple-choice question. Return only a JSON object "
                    'with the choice letter in the answer field, e.g. {"answer": "C"}.\n\n'
                    f"Question: {row['question']}\n{choices}"
                )
            prompts.append(chat_prompt(tokenizer, user, enable_thinking=not args.disable_thinking))
        expanded_prompts = [prompt for prompt in prompts for _ in range(args.num_samples)]
        outputs = generate(model, tokenizer, expanded_prompts, args.max_new_tokens, args.sample)
        for offset, row in enumerate(rows):
            i = start + offset
            row_outputs = outputs[offset * args.num_samples:(offset + 1) * args.num_samples]
            if args.dataset in ("aime24", "aime25"):
                raw_target = row["answer"] if args.dataset == "aime25" else row["Answer"]
                preds, target = [extract_aime(x) for x in row_outputs], str(raw_target)
            else:
                preds = [extract_choice(x) for x in row_outputs]
                raw_target = row["answer"]
                if args.dataset == "ceval":
                    target = str(raw_target).upper()
                else:
                    target = (chr(65 + int(raw_target)) if isinstance(raw_target, int) else str(raw_target).upper())
            correct = target in preds
            results.append({"index": i, "predictions": preds, "target": target, "correct": correct, "outputs": row_outputs})
            print(f"[{i+1}/{len(data)}] preds={preds} target={target} pass={correct}", flush=True)

    summary = {
        "model": str(model_path),
        "dataset": args.dataset,
        "count": len(results),
        "correct": sum(x["correct"] for x in results),
        "accuracy": sum(x["correct"] for x in results) / len(results) if results else 0.0,
        "max_new_tokens": args.max_new_tokens,
        "num_samples": args.num_samples,
        "do_sample": args.sample,
        "results": results,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("model", "dataset", "count", "correct", "accuracy")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
