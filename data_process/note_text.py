import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from data_process.paths import RAW_ROOT


DEFAULT_MODEL = "/data/WindSigh/qilin/models/Qwen3-0.6B-SID-RQ512-256-128-OPQ64x2"
MAX_TITLE_TOKENS = 128


def load_tokenizer(model=DEFAULT_MODEL):
    return AutoTokenizer.from_pretrained(model, local_files_only=True)


def clean(value):
    if value is None:
        return ""
    value = str(value).strip()
    return "" if value.strip().lower() in {"none", "nan", "<na>"} else value


def load_notes(root, tokenizer):
    notes = {}
    for path in sorted((RAW_ROOT / "notes").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["note_idx", "note_title"]):
            titles = [clean(t) for t in batch["note_title"].to_pylist()]
            encoded = tokenizer(titles, add_special_tokens=False, truncation=True,
                                max_length=MAX_TITLE_TOKENS, return_attention_mask=False)
            for idx, title, ids in zip(batch["note_idx"].to_pylist(), titles, encoded["input_ids"]):
                short = tokenizer.decode(ids, skip_special_tokens=True) if len(ids) == MAX_TITLE_TOKENS else title
                notes[idx] = {"title": title, "title_truncated": short}
    if not notes:
        raise ValueError(f"No notes in {RAW_ROOT / 'notes'}")
    return notes


def write_note_fields(root, notes):
    path = root / "note_text_fields.parquet"
    rows = sorted(notes.items())
    table = pa.table({
        "note_idx": [idx for idx, _ in rows],
        "note_title": [record["title"] for _, record in rows],
        "title_truncated": [record["title_truncated"] for _, record in rows],
    })
    tmp = path.with_suffix(".partial")
    pq.write_table(table, tmp, compression="zstd", use_dictionary=False)
    tmp.replace(path)
    return path
