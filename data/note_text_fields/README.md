# Processed note fields

These Parquet shards contain the processed note fields used by the Qilin dataset builders:

- `note_idx`
- `note_title`
- `title_content_truncated` (legacy shards only)

New builds write `note_text_fields.parquet` with `note_idx`, `note_title`, and `title_truncated` (128 Qwen3 tokens). Use the new file for `--note-fields`, not the legacy shards.

The original full note body is intentionally omitted. Each shard is compressed with Zstandard and is below GitHub's 100 MB per-file limit.

To combine the shards for scripts that expect one file:

```python
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

root = Path("data/note_text_fields")
table = pa.concat_tables([pq.read_table(p) for p in sorted(root.glob("part-*.parquet"))])
pq.write_table(table, "note_text_fields_processed.parquet", compression="zstd")
```
