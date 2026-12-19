#!/usr/bin/env python3
import json
from pathlib import Path

from transformers import AutoTokenizer


MODEL = "/data/WindSigh/qilin/models/Qwen3-0.6B-SID-RQ512-256-128-OPQ64x2"
FILES = {
    "stage1_sid_alignment": "/data/WindSigh/qilin/SAR/data/sid_alignment/sid_alignment.jsonl",
    "stage2_search_all_positive": "/data/WindSigh/qilin/SAR/data/chronological/search_alignment/all_positive/search_alignment.jsonl",
    "stage3_train_all_positive": "/data/WindSigh/qilin/SAR/data/chronological/search_sid_ranking/all_positive/train.jsonl",
    "stage3_test_all_positive": "/data/WindSigh/qilin/SAR/data/chronological/search_sid_ranking/all_positive/test.jsonl",
}


def length(tokenizer, messages):
    return len(tokenizer.apply_chat_template(messages, tokenize=True, enable_thinking=False, add_generation_prompt=False, return_dict=False))


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    result = {}
    for name, filename in FILES.items():
        values = []
        with open(filename, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                values.append(length(tokenizer, (row["prompt"] + row["completion"] if "prompt" in row else row["messages"])))
        values.sort()
        n = len(values)
        p99 = values[min(n - 1, int(n * 0.99))]
        over = sum(v > 768 for v in values)
        result[name] = {
            "count": n,
            "min": values[0],
            "mean": round(sum(values) / n, 2),
            "p50": values[n // 2],
            "p95": values[min(n - 1, int(n * 0.95))],
            "p99": p99,
            "max": values[-1],
            "over_768": over,
            "over_768_pct": round(over / n * 100, 4),
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
