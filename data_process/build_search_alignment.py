#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from data_process.paths import DATA_ROOT, RAW_ROOT


SYSTEM = "你是小红书的智能助手，熟悉小红书平台的内容和用户需求，能够帮助用户完成各种任务。"


def clean(value):
    if value is None:
        return ""
    value = str(value)
    return "" if value.strip().lower() in {"none", "nan", "<na>"} else value


def emit(handle, task, user, assistant, note_idx, search_idx):
    record = {
        "task": task,
        "prompt": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
        "completion": [{"role": "assistant", "content": assistant}],
        "note_idx": int(note_idx),
        "search_idx": int(search_idx),
    }
    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def load_notes(root):
    notes = {}
    for path in sorted((RAW_ROOT / "notes").glob("*.parquet")):
        table = pq.read_table(path, columns=["note_idx", "note_title", "note_content"])
        for idx, title, content in zip(
            table["note_idx"].to_numpy(),
            table["note_title"].to_pylist(),
            table["note_content"].to_pylist(),
        ):
            notes[int(idx)] = (clean(title), clean(content))
    return notes


def load_sids(path):
    names = set(pq.read_schema(path).names)
    if "sid" in names:
        table = pq.read_table(path, columns=["note_idx", "sid"])
        return {int(idx): clean(sid) for idx, sid in zip(
            table["note_idx"].to_numpy(), table["sid"].to_pylist()
        ) if clean(sid)}
    table = pq.read_table(path, columns=[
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
    ap.add_argument("--root", type=Path, default=DATA_ROOT)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--sid-file", type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    output = args.output_dir or root / "search_alignment"
    output.mkdir(parents=True, exist_ok=True)

    notes = load_notes(root)
    sid_file = args.sid_file or root / "note_sids_rq512_256_128_opq64x2_unbalanced_clean.parquet"
    sids = load_sids(sid_file)
    search_path = RAW_ROOT / "search_train" / "train-00000-of-00001.parquet"
    search = pq.read_table(search_path, columns=[
        "query", "search_idx", "search_result_details_with_idx"
    ])
    merged_path = output / "search_alignment.jsonl"
    pairs = 0
    queries = 0
    with merged_path.open("w", encoding="utf-8") as merged:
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
                emit(merged, "query_to_sid", f"请根据以下搜索词生成最相关笔记的语义 SID。\n\n搜索词：{query}", sid, note_idx, search_idx)
                emit(merged, "query_to_note", f"请根据以下搜索词生成最相关笔记的标题和正文。\n\n搜索词：{query}", note_text, note_idx, search_idx)
                emit(merged, "sid_to_query", f"请根据以下笔记的语义 SID 生成可能的搜索词。\n\n语义 SID：{sid}", query, note_idx, search_idx)
                emit(merged, "note_to_query", f"请根据以下笔记的标题和正文生成可能的搜索词。\n\n{note_text}", query, note_idx, search_idx)
                pairs += 1
    print(f"queries_with_clicks={queries}")
    print(f"query_note_pairs={pairs}")
    print(merged_path)


if __name__ == "__main__":
    main()
