#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from data_process.note_text import load_notes as load_note_records
from data_process.note_text import load_tokenizer, write_note_fields
from data_process.paths import DATA_ROOT


SYSTEM = "你是小红书的智能助手，熟悉小红书平台的内容和用户需求，能够帮助用户完成各种任务。"
FORWARD_USER = "请根据以下笔记的标题生成对应的语义 SID。\n\n标题：{title}"
REVERSE_USER = "请根据以下语义 SID 生成对应笔记的标题。\n\n语义 SID：{sid}"


def text(value):
    return "" if value is None else str(value)


def clean(value):
    value = text(value)
    return "" if value.strip().lower() in {"none", "nan", "<na>"} else value


def load_sids(path):
    names = set(pq.read_schema(path).names)
    if "sid" in names:
        table = pq.read_table(path, columns=["note_idx", "sid"])
        return {int(i): clean(s) for i, s in zip(
            table["note_idx"].to_numpy(), table["sid"].to_pylist()
        ) if clean(s)}
    table = pq.read_table(path, columns=["note_idx", "sid_a", "sid_b", "sid_c", "collision_slot"])
    return {
        int(i): f"<a_{int(a)}><b_{int(b)}><c_{int(c)}><d_{int(d)}>"
        for i, a, b, c, d in zip(
            table["note_idx"].to_numpy(), table["sid_a"].to_numpy(),
            table["sid_b"].to_numpy(), table["sid_c"].to_numpy(),
            table["collision_slot"].to_numpy()
        )
    }


def write_example(handle, user, assistant, note_idx, task):
    record = {
        "task": task,
        "prompt": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
        "completion": [{"role": "assistant", "content": assistant}],
        "note_idx": int(note_idx),
    }
    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DATA_ROOT)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--sid-file", type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    output_dir = args.output_dir or root / "sid_alignment"
    output_dir.mkdir(parents=True, exist_ok=True)
    sid_path = args.sid_file or root / "note_sids_rq512_256_128_opq64x2_unbalanced_clean_v2.parquet"
    sid_rows = load_sids(sid_path)
    tokenizer = load_tokenizer()
    notes = load_note_records(root, tokenizer)
    note_fields_path = write_note_fields(root, notes)

    merged_path = output_dir / "sid_alignment.jsonl"
    total = 0
    with merged_path.open("w", encoding="utf-8") as merged:
        for note_idx, record in notes.items():
            sid = sid_rows.get(note_idx)
            if not sid:
                continue
            title = record["title_truncated"]
            if not title.strip():
                continue
            write_example(merged, FORWARD_USER.format(title=title), sid, note_idx, "note_to_sid")
            write_example(merged, REVERSE_USER.format(sid=sid), title, note_idx, "sid_to_note")
            total += 1
    print(f"notes={total}")
    print(f"note_fields={note_fields_path}")
    print(f"merged={merged_path}")


if __name__ == "__main__":
    main()
