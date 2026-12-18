#!/usr/bin/env python3
"""Add the existing Qilin SID vocabulary to a Qwen2.5 causal LM."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    sid_tokens = manifest["tokens"]
    tokenizer = AutoTokenizer.from_pretrained(args.source, local_files_only=True)
    old_size = len(tokenizer)
    added = tokenizer.add_tokens(sid_tokens, special_tokens=False)
    if added != len(sid_tokens):
        raise RuntimeError(f"Expected to add {len(sid_tokens)} tokens, actually added {added}")

    model = AutoModelForCausalLM.from_pretrained(
        args.source,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    )
    model.resize_token_embeddings(len(tokenizer))
    model.config.vocab_size = len(tokenizer)

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(args.output)
    output_manifest = dict(manifest)
    output_manifest.update(
        {
            "source_model": str(args.source),
            "old_tokenizer_length": old_size,
            "new_tokenizer_length": len(tokenizer),
            "added_tokens": added,
        }
    )
    (args.output / "sid_vocab_manifest.json").write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "old_tokenizer_length": old_size,
                "new_tokenizer_length": len(tokenizer),
                "added_tokens": added,
                "output": str(args.output),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
