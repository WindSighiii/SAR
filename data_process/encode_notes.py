"""Run with the agent conda environment from any directory; restart to resume."""
from pathlib import Path
import fcntl
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

from data_process.paths import DATA_ROOT, RAW_ROOT

ROOT = DATA_ROOT
MODEL = Path("/data/WindSigh/qilin/models/Qwen3-Embedding-0.6B")
OUT = ROOT / "note_embeddings"
LENGTH = 768
BLOCK = 2048
WIDTH = 1024

def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True).splitlines()

def idle_cards():
    samples = {}
    for step in range(5):
        for line in smi("--query-gpu=index,utilization.gpu,memory.free"):
            card, util, free = map(int, line.split(","))
            samples.setdefault(card, []).append((util, free))
        if step < 4:
            time.sleep(2)
    return {card for card, readings in samples.items()
            if max(u for u, _ in readings) <= 50
            and sum(u for u, _ in readings) / len(readings) <= 25
            and min(f for _, f in readings) >= 16000}

def other_jobs(card):
    free = int(smi("-i", str(card), "--query-gpu=memory.free")[0])
    return free < 3072

def blocks():
    for file in sorted((RAW_ROOT / "notes").glob("*.parquet")):
        source = pq.ParquetFile(file)
        for i in range((source.metadata.num_rows + BLOCK - 1) // BLOCK):
            yield file, i, OUT / f"{file.stem}-{i:04}.parquet"

@torch.inference_mode()
def encode(card, jobs):
    device = torch.device(f"cuda:{card}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                      attn_implementation="sdpa").eval().to(device)
    def forward(features):
        inputs = tokenizer.pad(features, padding=True, return_tensors="pt").to(device)
        hidden = model(**inputs, use_cache=False).last_hidden_state[:, -1].float()
        return torch.nn.functional.normalize(hidden, dim=1).half().cpu().numpy()

    bs = 64
    while True:
        try:
            probe = [{"input_ids": [1]*LENGTH, "attention_mask": [1]*LENGTH}]*bs
            forward(probe)
            break
        except torch.OutOfMemoryError:
            if bs == 1: raise
            bs //= 2
        torch.cuda.empty_cache()
    print(f"GPU {card} batch_size={bs}, tested at {LENGTH} tokens", flush=True)
    current = None
    for file, i, path in jobs:
        if other_jobs(card): return
        if file != current:
            reader = pq.ParquetFile(file).iter_batches(batch_size=BLOCK, columns=["note_idx","note_title","note_content"])
            current, position = file, 0
        while position <= i:
            rows = next(reader)
            position += 1
        fields = rows.to_pydict()
        texts = ["\n".join(s for s in (t,c) if s) for t,c in zip(fields["note_title"], fields["note_content"])]
        tokens = tokenizer([t or tokenizer.eos_token for t in texts], truncation=True, max_length=LENGTH)
        order = sorted(range(len(texts)), key=lambda j: len(tokens["input_ids"][j]))
        vectors = np.empty((len(texts), WIDTH), dtype=np.float16)
        for start in range(0,len(order),bs):
            ids = order[start:start+bs]
            features = [{k:v[j] for k,v in tokens.items()} for j in ids]
            vectors[ids] = forward(features)
        norms = np.linalg.norm(vectors.astype(np.float32),axis=1)
        if not np.allclose(norms,1,atol=0.002): raise ValueError("Invalid embeddings")
        table = pa.table({"note_idx":rows.column(0),"embedding":pa.FixedSizeListArray.from_arrays(
            pa.array(vectors.reshape(-1)),WIDTH)})
        tmp = path.with_suffix(".partial")
        pq.write_table(table,tmp,compression=None,use_dictionary=False)
        tmp.replace(path)
        print(f"GPU {card} saved {path.name} ({len(rows)} notes)", flush=True)

def main():
    OUT.mkdir(exist_ok=True)
    with (OUT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [job for job in blocks() if not job[2].exists()]
        while pending:
            cards = sorted(idle_cards())
            print("Selected GPUs", cards, flush=True)
            if not cards:
                print(f"Waiting for idle GPU; {len(pending)} blocks pending", flush=True)
                time.sleep(50)
                continue
            with ProcessPoolExecutor(len(cards), mp_context=get_context("spawn")) as pool:
                futures = [pool.submit(encode,card,pending[n::len(cards)]) for n,card in enumerate(cards)]
                for future in futures: future.result()
            pending = [job for job in blocks() if not job[2].exists()]
        print("Complete",flush=True)

if __name__ == "__main__":
    main()
