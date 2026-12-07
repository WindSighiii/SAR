#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


SYSTEM = "你是小红书的智能助手，熟悉小红书平台的内容和用户需求，能够帮助用户完成各种任务。"


def clean(value):
    if value is None:
        return ""
    value = str(value)
    return "" if value.strip().lower() in {"none", "nan", "<na>"} else value


def emit(handle, user, assistant, note_idx, search_idx):
    record = {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "note_idx": int(note_idx),
        "search_idx": int(search_idx),
    }
    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def load_notes(root):
    notes = {}
    for path in sorted((root / "Qilin" / "notes").glob("*.parquet")):
        table = pq.read_table(path, columns=["note_idx", "note_title", "note_content"])
        for idx, title, content in zip(
            table["note_idx"].to_numpy(),
            table["note_title"].to_pylist(),
            table["note_content"].to_pylist(),
        ):
            notes[int(idx)] = (clean(title), clean(content))
    return notes


def load_sids(root):
    table = pq.read_table(root / "note_sids_v4.parquet", columns=[
        "note_idx", "sid_a", "sid_b", "sid_c", "collision_slot"
    ])
    return {
        int(idx): f"<a_{int(a)}><b_{int(b)}><c_{int(c)}><d_{int(d)}>"
        for idx, a, b, c, d in zip(
            table["note_idx"].to_numpy(), table["sid_a"].to_numpy(),
            table["sid_b"].to_numpy(), table["sid_c"].to_numpy(),
            table["collision_slot"].to_numpy()
        )
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    output = args.output_dir or root / "search_alignment"
    output.mkdir(parents=True, exist_ok=True)

    notes = load_notes(root)
    sids = load_sids(root)
    search_path = root / "Qilin" / "search_train" / "train-00000-of-00001.parquet"
    search = pq.read_table(search_path, columns=[
        "query", "search_idx", "search_result_details_with_idx"
    ])
    names = ["query_to_sid", "query_to_note", "sid_to_query", "note_to_query"]
    handles = {name: (output / f"{name}.jsonl").open("w", encoding="utf-8") for name in names}
    pairs = 0
    queries = 0
    try:
        for query, search_idx, details in zip(
            search["query"].to_pylist(), search["search_idx"].to_numpy(),
            search["search_result_details_with_idx"].to_pylist()
        ):
            query = clean(query)
            clicked = []
            seen = set()
            for item in details or []:
                if float(item.get("click", 0) or 0) != 1:
                    continue
                note_idx = int(item["note_idx"])
                if note_idx in seen or note_idx not in notes or note_idx not in sids:
                    continue
                seen.add(note_idx)
                clicked.append(note_idx)
            if not clicked:
                continue
            queries += 1
            for note_idx in clicked:
                title, content = notes[note_idx]
                sid = sids[note_idx]
                note_text = f"标题：{title}\n正文：{content}"
                emit(handles["query_to_sid"], f"请根据以下搜索词生成最相关笔记的语义 SID。\n\n搜索词：{query}", sid, note_idx, search_idx)
                emit(handles["query_to_note"], f"请根据以下搜索词生成最相关笔记的标题和正文。\n\n搜索词：{query}", note_text, note_idx, search_idx)
                emit(handles["sid_to_query"], f"请根据以下笔记的语义 SID 生成可能的搜索词。\n\n语义 SID：{sid}", query, note_idx, search_idx)
                emit(handles["note_to_query"], f"请根据以下笔记的标题和正文生成可能的搜索词。\n\n{note_text}", query, note_idx, search_idx)
                pairs += 1
    finally:
        for handle in handles.values():
            handle.close()
    print(f"queries_with_clicks={queries}")
    print(f"query_note_pairs={pairs}")
    for name in names:
        print(output / f"{name}.jsonl")


if __name__ == "__main__":
    main()
