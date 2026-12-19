#!/usr/bin/env python3
import argparse
import json
import re
from collections import OrderedDict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL = "/data/WindSigh/qilin/SAR/models/sft_search_qwen3/stage3_search_ranking/final"
DEFAULT_INPUT = "/data/WindSigh/qilin/SAR/data/chronological/search_sid_ranking/all_positive/test.jsonl"
DEFAULT_PREFIX_CACHE = "/data/WindSigh/qilin/SAR/data/sid_prefix_cache_qwen3.npz"


def default_prefix_cache(tokenizer):
    # Qwen3 adds four control tokens before the SID vocabulary.
    filename = "sid_prefix_cache_qwen3.npz" if "<think>" in tokenizer.get_added_vocab() else "sid_prefix_cache.npz"
    return Path(DEFAULT_PREFIX_CACHE).with_name(filename)

SID_PATTERN = re.compile(r"<a_\d+><b_\d+><c_\d+><d_\d+><e_\d+>")


def get_prompt_messages(messages):
    return [m for m in messages if m.get("role") != "assistant"]


def extract_sids(text):
    # Remove spaces/newlines inserted between adjacent SID tokens.
    normalized = re.sub(r"\s+(?=<[a-e]_-?\d+>)", "", text)
    return SID_PATTERN.findall(normalized)


def load_records(path):
    grouped = OrderedDict()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            messages = get_prompt_messages(row["prompt"] if "prompt" in row else row["messages"])
            key = (row.get("request_idx", row.get("search_idx")), json.dumps(messages, ensure_ascii=False))
            if key not in grouped:
                grouped[key] = {
                    "messages": messages,
                    "gold": [],
                    "request_idx": row.get("request_idx"),
                    "search_idx": row.get("search_idx"),
                }
            gold = row.get("labels") or row.get("label")
            if gold is None:
                gold = [m["content"] for m in row.get("completion", row.get("messages", [])) if m.get("role") == "assistant"]
            if isinstance(gold, str):
                gold = [gold]
            for sid in gold:
                if sid not in grouped[key]["gold"]:
                    grouped[key]["gold"].append(sid)
    return list(grouped.values())


class SidPrefixTrie:
    def __init__(self, path, eos_token_id):
        import numpy as np

        cache = np.load(path, allow_pickle=False)
        self.stage_sizes = [int(x) for x in cache["stage_sizes"]]
        self.stage_ranks = []
        for i in range(5):
            ids = cache[f"stage_token_ids_{i}"]
            self.stage_ranks.append({int(token): rank for rank, token in enumerate(ids)})
        self.codes = [cache[f"codes_{i}"] for i in range(5)]
        self.children = [cache[f"children_{i}"] for i in range(5)]
        self.eos_token_id = int(eos_token_id)

    def allowed_tokens(self, generated):
        import numpy as np

        depth = len(generated)
        if depth >= 5:
            return [self.eos_token_id]
        code = 0
        for i, token in enumerate(generated):
            rank = self.stage_ranks[i].get(int(token))
            if rank is None:
                return [self.eos_token_id]
            code = rank if i == 0 else code * self.stage_sizes[i] + rank
        codes = self.codes[depth]
        left = int(np.searchsorted(codes, code, side="left"))
        right = int(np.searchsorted(codes, code, side="right"))
        if left == right:
            return [self.eos_token_id]
        return self.children[depth][left:right].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--input", type=Path, default=Path(DEFAULT_INPUT))
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=768)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument(
        "--constrained-sid",
        action="store_true",
        help="constrain generation to legal SID prefixes from the cached trie",
    )
    ap.add_argument("--prefix-cache", type=Path, default=None)
    args = ap.parse_args()

    output = args.output or args.input.with_name(args.input.stem + f"_beam{args.topk}.jsonl")
    records = load_records(args.input)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    trie = None
    if args.constrained_sid:
        args.prefix_cache = args.prefix_cache or default_prefix_cache(tokenizer)
        if not args.prefix_cache.exists():
            raise FileNotFoundError(
                f"Prefix cache not found: {args.prefix_cache}. "
                "Run `python -m infer.build_sid_prefix_cache` first."
            )
        trie = SidPrefixTrie(args.prefix_cache, tokenizer.eos_token_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device).eval()

    with output.open("w", encoding="utf-8") as out:
        for start in range(0, len(records), args.batch_size):
            batch = records[start:start + args.batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    x["messages"], tokenize=False, enable_thinking=False, add_generation_prompt=True
                )
                for x in batch
            ]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            ).to(device)
            prefix_allowed_tokens_fn = None
            if trie is not None:
                input_width = inputs["input_ids"].shape[1]

                def prefix_allowed_tokens_fn(batch_id, sent):
                    return trie.allowed_tokens(sent[input_width:].tolist())

            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    num_beams=args.topk,
                    num_return_sequences=args.topk,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                    early_stopping=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                )
            continuation = generated[:, inputs["input_ids"].shape[1]:]
            texts = tokenizer.batch_decode(continuation, skip_special_tokens=True)

            for i, item in enumerate(batch):
                raw = texts[i * args.topk:(i + 1) * args.topk]
                predictions = []
                for text in raw:
                    found = extract_sids(text)
                    if found and found[0] not in predictions:
                        predictions.append(found[0])
                result = {
                    "request_idx": item["request_idx"],
                    "search_idx": item["search_idx"],
                    "predictions": predictions,
                    "raw_generations": raw,
                }
                out.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"input={args.input}")
    print(f"output={output}")
    print(f"requests={len(records)}")


if __name__ == "__main__":
    main()
