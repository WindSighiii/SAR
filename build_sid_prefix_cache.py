#!/usr/bin/env python3
"""Build a compact cached prefix tree for the five-token SID vocabulary."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer


STAGES = ("a", "b", "c", "d", "e")
PARQUET_COLUMNS = ("rq_0", "rq_1", "rq_2", "opq_0", "opq_1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sid-parquet", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    schema = pq.read_schema(args.sid_parquet)
    missing = [c for c in PARQUET_COLUMNS if c not in schema.names]
    if missing:
        raise ValueError(f"Missing SID columns: {missing}")

    table = pq.read_table(args.sid_parquet, columns=list(PARQUET_COLUMNS))
    raw = np.column_stack(
        [table[c].to_numpy(zero_copy_only=False) for c in PARQUET_COLUMNS]
    ).astype(np.int32)
    stage_sizes = tuple(int(raw[:, i].max()) + 1 for i in range(5))
    raw = np.unique(raw, axis=0)
    raw = raw[np.lexsort(tuple(raw[:, i] for i in reversed(range(5))))]

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    stage_token_ids = []
    for stage, size in zip(STAGES, stage_sizes):
        ids = np.asarray(
            [tokenizer.convert_tokens_to_ids(f"<{stage}_{i}>") for i in range(size)],
            dtype=np.int32,
        )
        if np.any(ids == tokenizer.unk_token_id):
            raise ValueError(f"SID vocabulary is incomplete for stage {stage}")
        stage_token_ids.append(ids)
    sid_tokens = np.column_stack(
        [stage_token_ids[i][raw[:, i]] for i in range(5)]
    ).astype(np.int32)

    arrays = {
        "version": np.asarray([1], dtype=np.int32),
        "stage_sizes": np.asarray(stage_sizes, dtype=np.int32),
        "sid_tokens": sid_tokens,
    }
    for i, ids in enumerate(stage_token_ids):
        arrays[f"stage_token_ids_{i}"] = ids

    # Store sorted (mixed-radix prefix code, next token) pairs for each depth.
    for depth in range(5):
        if depth == 0:
            codes = np.zeros(len(raw), dtype=np.uint64)
        else:
            codes = raw[:, 0].astype(np.uint64)
            for i in range(1, depth):
                codes = codes * np.uint64(stage_sizes[i]) + raw[:, i].astype(np.uint64)
        children = sid_tokens[:, depth]
        order = np.lexsort((children, codes))
        sorted_codes = codes[order]
        sorted_children = children[order]
        keep = np.ones(len(order), dtype=bool)
        if len(order) > 1:
            keep[1:] = (sorted_codes[1:] != sorted_codes[:-1]) | (
                sorted_children[1:] != sorted_children[:-1]
            )
        arrays[f"codes_{depth}"] = sorted_codes[keep]
        arrays[f"children_{depth}"] = sorted_children[keep].astype(np.int32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)
    meta = {
        "sid_rows": int(len(raw)),
        "stage_sizes": list(stage_sizes),
        "tokenizer": str(args.tokenizer),
        "sid_parquet": str(args.sid_parquet),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
