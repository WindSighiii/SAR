#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer


ROOT = Path('/data/WindSigh/qilin/SAR/data')
DATA = ROOT / 'Qilin' / 'notes'
MODEL = Path('/data/WindSigh/qilin/models/Qwen3-0.6B-SID-RQ512-256-128-OPQ64x2')
OUT = ROOT / 'note_length_distribution.json'
BATCH_SIZE = 4096


def main():
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, use_fast=True)
    lengths = []
    for path in sorted(DATA.glob('*.parquet')):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=['note_title', 'note_content'], batch_size=BATCH_SIZE):
            titles = batch.column('note_title').to_pylist()
            contents = batch.column('note_content').to_pylist()
            texts = ['\n'.join(str(x) for x in (title, content) if x is not None)
                     for title, content in zip(titles, contents)]
            encoded = tokenizer(texts, add_special_tokens=False, truncation=False)
            lengths.extend(len(ids) for ids in encoded['input_ids'])

    arr = np.asarray(lengths, dtype=np.int32)
    result = {
        'model': str(MODEL),
        'count': int(arr.size),
        'min': int(arr.min()),
        'max': int(arr.max()),
        'mean': float(arr.mean()),
        'p50': float(np.percentile(arr, 50)),
        'p90': float(np.percentile(arr, 90)),
        'p95': float(np.percentile(arr, 95)),
        'p99': float(np.percentile(arr, 99)),
        'over_512': int((arr > 512).sum()),
        'over_768': int((arr > 768).sum()),
        'over_1024': int((arr > 1024).sum()),
        'over_2048': int((arr > 2048).sum()),
        'pct_over_512': float((arr > 512).mean() * 100),
        'pct_over_768': float((arr > 768).mean() * 100),
        'pct_over_1024': float((arr > 1024).mean() * 100),
        'pct_over_2048': float((arr > 2048).mean() * 100),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f'output={OUT}')


if __name__ == '__main__':
    main()
