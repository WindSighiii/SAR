#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


SYSTEM = "你是小红书的智能助手，熟悉小红书平台的内容和用户需求，能够帮助用户完成各种任务。"
FORWARD_USER = "请根据以下笔记的标题和正文生成对应的语义 SID。\n\n标题：{title}\n正文：{content}"
REVERSE_USER = "请根据以下语义 SID 生成对应笔记的标题和正文。\n\n语义 SID：{sid}"


def text(value):
    return "" if value is None else str(value)


def write_example(handle, user, assistant, note_idx):
    record = {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "note_idx": int(note_idx),
    }
    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    output_dir = args.output_dir or root / "sid_alignment"
    output_dir.mkdir(parents=True, exist_ok=True)

    sid_path = root / "note_sids_v4.parquet"
    sid_table = pq.read_table(sid_path, columns=["note_idx", "sid_a", "sid_b", "sid_c", "collision_slot"])
    sid_rows = {int(i): (int(a), int(b), int(c), int(d)) for i, a, b, c, d in zip(
        sid_table["note_idx"].to_numpy(), sid_table["sid_a"].to_numpy(),
        sid_table["sid_b"].to_numpy(), sid_table["sid_c"].to_numpy(),
        sid_table["collision_slot"].to_numpy())}

    forward_path = output_dir / "note_to_sid.jsonl"
    reverse_path = output_dir / "sid_to_note.jsonl"
    total = 0
    with forward_path.open("w", encoding="utf-8") as forward, reverse_path.open("w", encoding="utf-8") as reverse:
        for source in sorted((root / "Qilin" / "notes").glob("*.parquet")):
            table = pq.read_table(source, columns=["note_idx", "note_title", "note_content"])
            for note_idx, title, content in zip(
                table["note_idx"].to_numpy(), table["note_title"].to_pylist(), table["note_content"].to_pylist()
            ):
                note_idx = int(note_idx)
                a, b, c, d = sid_rows[note_idx]
                sid = f"<a_{a}><b_{b}><c_{c}><d_{d}>"
                title, content = text(title), text(content)
                write_example(forward, FORWARD_USER.format(title=title, content=content), sid, note_idx)
                write_example(reverse, REVERSE_USER.format(sid=sid), f"标题：{title}\n正文：{content}", note_idx)
                total += 1
    print(f"notes={total}")
    print(f"forward={forward_path}")
    print(f"reverse={reverse_path}")


if __name__ == "__main__":
    main()
