from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from data_process.paths import RAW_ROOT


DEFAULT_MODEL = "/data/WindSigh/qilin/models/Qwen3-0.6B-SID-RQ512-256-128-OPQ64x2"
MAX_NOTE_TOKENS = 768


def load_tokenizer(model=DEFAULT_MODEL):
    return AutoTokenizer.from_pretrained(model, local_files_only=True)


def clean(value):
    if value is None:
        return ""
    value = str(value)
    return "" if value.strip().lower() in {"none", "nan", "<na>"} else value


def truncated_note_text(tokenizer, title, content, max_tokens=MAX_NOTE_TOKENS):
    raw = f"标题：{clean(title)}\n正文：{clean(content)}"
    ids = tokenizer(
        raw,
        add_special_tokens=False,
        truncation=True,
        max_length=max_tokens,
    )["input_ids"]
    return tokenizer.decode(ids, skip_special_tokens=True)


def load_notes(root, tokenizer):
    notes = {}
    for path in sorted((RAW_ROOT / "notes").glob("*.parquet")):
        table = pq.read_table(path, columns=["note_idx", "note_title", "note_content"])
        for idx, title, content in zip(
            table["note_idx"].to_numpy(),
            table["note_title"].to_pylist(),
            table["note_content"].to_pylist(),
        ):
            title, content = clean(title), clean(content)
            notes[int(idx)] = {
                "title": title,
                "content": content,
                "title_content_truncated": truncated_note_text(tokenizer, title, content),
            }
    return notes


def write_note_fields(root, notes):
    path = root / "note_text_fields.parquet"
    rows = sorted(notes.items())
    table = pa.table({
        "note_idx": [idx for idx, _ in rows],
        "note_title": [record["title"] for _, record in rows],
        "note_content": [record["content"] for _, record in rows],
        "title_content_truncated": [record["title_content_truncated"] for _, record in rows],
    })
    tmp = path.with_suffix(".partial")
    pq.write_table(table, tmp, compression="zstd", use_dictionary=False)
    tmp.replace(path)
    return path
