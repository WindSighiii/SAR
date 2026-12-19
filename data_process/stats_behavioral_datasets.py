#!/usr/bin/env python3
import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from data_process.paths import DATA_ROOT, RAW_ROOT


BEHAVIORS = ("click", "collect", "comment", "like", "share")


def line_count(path):
    total = 0
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            total += chunk.count(b"\n")
    return total


def raw_split(path, column):
    table = pq.read_table(path, columns=[column])
    event_counts = Counter()
    request_counts = Counter()
    combo_counts = Counter()
    for row in table[column].to_pylist():
        active = []
        for item in row or []:
            flags = []
            for behavior in BEHAVIORS:
                value = float(item.get(behavior, 0) or 0)
                positive = value == 1.0 if behavior == "click" else value > 0
                if positive:
                    event_counts[behavior] += 1
                    flags.append(behavior)
            if flags:
                active.extend(flags)
                combo_counts["+".join(flags)] += 1
        for behavior in set(active):
            request_counts[behavior] += 1
        if active:
            request_counts["all_positive"] += 1
    return {
        "rows": table.num_rows,
        "events": dict(event_counts),
        "rows_with_behavior": dict(request_counts),
        "top_combinations": combo_counts.most_common(20),
    }


def generated(root):
    result = {}
    for behavior in ("click", "collect", "comment", "like", "share", "all_positive"):
        result[behavior] = {}
        for kind in ("recommendation_alignment", "recommendation_sid_ranking", "search_alignment", "search_sid_ranking"):
            directory = root / kind / behavior
            if kind.endswith("alignment"):
                files = {kind: directory / f"{kind}.jsonl"}
            else:
                files = {name: directory / f"{name}.jsonl" for name in ("train", "test", "inference")}
            result[behavior][kind] = {name: line_count(path) if path.exists() else 0 for name, path in files.items()}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DATA_ROOT)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    summary = {
        "raw": {
            "recommendation_train": raw_split(RAW_ROOT / "recommendation_train/train-00000-of-00001.parquet", "rec_result_details_with_idx"),
            "recommendation_test": raw_split(RAW_ROOT / "recommendation_test/train-00000-of-00001.parquet", "rec_result_details_with_idx"),
            "search_train": raw_split(RAW_ROOT / "search_train/train-00000-of-00001.parquet", "search_result_details_with_idx"),
            "search_test": raw_split(RAW_ROOT / "search_test/train-00000-of-00001.parquet", "search_result_details_with_idx"),
        },
        "generated": generated(root),
    }
    output = args.output or root / "behavioral_distribution.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
