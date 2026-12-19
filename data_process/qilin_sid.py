#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import faiss
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_process.paths import DATA_ROOT


def codebooks(rq, nbits):
    d = rq.d
    flat = faiss.vector_to_array(rq.codebooks).astype(np.float32)
    out, pos = [], 0
    for bits in nbits:
        k = 1 << bits
        out.append(flat[pos:pos + k * d].reshape(k, d))
        pos += k * d
    return out


def unpack(codes, nbits):
    n = codes.shape[0]
    packed = np.zeros(n, dtype=np.uint64)
    for i in range(codes.shape[1]):
        packed |= codes[:, i].astype(np.uint64) << (8 * i)
    out = np.empty((n, len(nbits)), dtype=np.int32)
    shift = 0
    for level, bits in enumerate(nbits):
        out[:, level] = (packed >> shift) & ((1 << bits) - 1)
        shift += bits
    return out


def distances(x, c):
    x2 = np.sum(x * x, axis=1, keepdims=True)
    c2 = np.sum(c * c, axis=1)[None, :]
    return x2 + c2 - 2.0 * (x @ c.T)


def balanced_assignment(residual, centroids, capacities, seed=42, topk=32):
    """Sinkhorn probabilities followed by capacity-constrained decoding."""
    import ot
    n = residual.shape[0]
    cost = distances(residual, centroids).astype(np.float64)
    spread = np.percentile(cost - cost.min(axis=1, keepdims=True), 90, axis=1)
    tau = max(float(np.median(spread) * 0.1), 1e-6)
    a = np.full(n, 1.0 / n, dtype=np.float64)
    b = capacities.astype(np.float64) / n
    prob = ot.sinkhorn(a, b, cost, tau, numItermax=30)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    remaining = capacities.copy()
    result = np.empty(n, dtype=np.int32)
    for i in order:
        p = prob[i]
        candidates = np.argpartition(-p, min(topk, len(p)) - 1)[:topk]
        candidates = candidates[np.argsort(-p[candidates])]
        available = candidates[remaining[candidates] > 0]
        if len(available):
            choice = int(available[0])
        else:
            avail = np.flatnonzero(remaining > 0)
            choice = int(avail[np.argmax(p[avail])])
        result[i] = choice
        remaining[choice] -= 1
    assert not remaining.any()
    return result


def load_embeddings(root):
    paths = sorted((root / "note_embeddings").glob("*.parquet"))
    ids, vectors = [], []
    for path in paths:
        table = pq.read_table(path, columns=["note_idx", "embedding"])
        ids.append(table["note_idx"].to_numpy(zero_copy_only=False).astype(np.int64))
        vectors.append(np.asarray(table["embedding"].to_pylist(), dtype=np.float32))
    return np.concatenate(ids), np.concatenate(vectors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DATA_ROOT)
    ap.add_argument("--output", type=Path, default=DATA_ROOT / "note_sids.parquet")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    nbits = [9, 8, 8]
    ids, data = load_embeddings(args.root)
    print(f"loaded {len(ids):,} notes, dim={data.shape[1]}", flush=True)
    bits = faiss.UInt64Vector()
    for value in nbits:
        bits.push_back(value)
    rq = faiss.ResidualQuantizer(data.shape[1], bits)
    rq.train_type = faiss.ResidualQuantizer.Train_default
    rq.max_beam_size = 1
    rq.train(np.ascontiguousarray(data, dtype=np.float32))
    packed = rq.compute_codes(np.ascontiguousarray(data, dtype=np.float32))
    raw = unpack(packed, nbits)
    cbs = codebooks(rq, nbits)
    balanced = raw.copy()
    for level, cb in enumerate(cbs):
        residual = data.copy()
        for prev in range(level):
            residual -= cb_prev[prev][balanced[:, prev]]
        k = cb.shape[0]
        capacities = np.full(k, len(data) // k, dtype=np.int64)
        capacities[:len(data) % k] += 1
        print(f"uniform level {level + 1}/3, K={k}", flush=True)
        balanced[:, level] = balanced_assignment(residual, cb, capacities, args.seed + level)
        cb_prev = cbs
    table = pa.table({
        "note_idx": pa.array(ids),
        "sid_a": pa.array(balanced[:, 0]),
        "sid_b": pa.array(balanced[:, 1]),
        "sid_c": pa.array(balanced[:, 2]),
        "sid": pa.array([f"<a_{a}> <b_{b}> <c_{c}>" for a, b, c in balanced]),
    })
    pq.write_table(table, args.output, compression="zstd")
    np.savez_compressed(
        args.output.with_suffix(".rq.npz"),
        nbits=np.array(nbits),
        codebook_0=cbs[0], codebook_1=cbs[1], codebook_2=cbs[2],
    )
    print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
