"""Request-level constrained SID retrieval for Stage 3 evaluation."""

import math
import time

import torch
from datasets import Dataset
from transformers import GenerationConfig, LogitsProcessor
from trl import SFTTrainer

from infer.infer_beam_topk import SID_PATTERN, SidPrefixTrie, load_records


K = 10
SID_LENGTH = 5
BEST_METRIC = f"eval_ndcg_at_{K}"


def ranking_scores(predictions, gold, k=K):
    """Binary relevance. Repeated predictions can only earn credit once."""
    positives = set(gold)
    if not positives:
        raise ValueError("Every evaluation request must have a positive SID")
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(positives))))
    dcg = rr = 0.0
    for rank, sid in enumerate(predictions[:k], 1):
        if sid in positives:
            positives.remove(sid)
            dcg += 1 / math.log2(rank + 1)
            if not rr:
                rr = 1 / rank
    return dcg / ideal, float(rr > 0), rr


def load_ranking_data(path, tokenizer, max_length):
    """One prompt per request, without putting any target SID in the assistant turn."""
    rows = []
    for record in load_records(path):
        if not record["gold"] or not all(SID_PATTERN.fullmatch(s) for s in record["gold"]):
            raise ValueError(f"Missing or invalid SID labels for search {record['search_idx']}")
        prompt = tokenizer.apply_chat_template(
            record["messages"], tokenize=True, enable_thinking=False, add_generation_prompt=True, return_dict=False
        )
        if len(prompt) + SID_LENGTH > max_length:
            raise ValueError(f"Search {record['search_idx']} exceeds the {max_length}-token context")
        rows.append({"input_ids": prompt, "gold": record["gold"]})
    if not rows:
        raise ValueError(f"No search requests in {path}")
    rows.sort(key=lambda row: len(row["input_ids"]))
    return Dataset.from_list(rows)


class SIDBeamConstraint(LogitsProcessor):
    """Batched trie lookup on the generation device, without per-beam CPU transfers."""

    def __init__(self, trie, tokenizer, device):
        import numpy as np

        self.sizes = trie.stage_sizes
        self.ids, self.edges = [], []
        vocab = tokenizer.get_vocab()
        ranks = np.full(max(vocab.values()) + 1, -1, dtype=np.int64)
        for i, (letter, size) in enumerate(zip("abcde", self.sizes, strict=True)):
            ids = [vocab[f"<{letter}_{rank}>"] for rank in range(size)]
            if trie.stage_ranks[i] != {token: rank for rank, token in enumerate(ids)}:
                raise ValueError(f"SID prefix cache differs from tokenizer at stage {letter}")
            ranks[ids] = np.arange(size)
            # Each edge is identified by its mixed-radix prefix and the next token's rank.
            tokens = trie.children[i]
            edges = trie.codes[i].astype(np.int64) * size + ranks[tokens]
            self.edges.append(torch.as_tensor(np.sort(edges), device=device))
            self.ids.append(torch.tensor(ids, device=device))
        if len(self.edges[0]) < K:
            raise ValueError(f"Trie needs at least {K} distinct first tokens")
        self.ranks = torch.as_tensor(ranks, device=device)
        self.prompt_width = 0

    def __call__(self, input_ids, scores):
        prefix = input_ids[:, self.prompt_width:]
        depth = prefix.size(1)
        code = input_ids.new_zeros(input_ids.size(0))
        for i in range(depth):
            code = code * self.sizes[i] + self.ranks[prefix[:, i]]
        size = self.sizes[depth]
        candidates = code[:, None] * size + torch.arange(size, device=scores.device)
        edges = self.edges[depth]
        indices = torch.searchsorted(edges, candidates).clamp_max_(edges.numel() - 1)
        valid = edges[indices] == candidates
        ids = self.ids[depth]
        allowed = scores.index_select(1, ids).masked_fill_(~valid, -torch.inf)
        return torch.full_like(scores, -torch.inf).index_copy_(1, ids, allowed)


class RankingSFTTrainer(SFTTrainer):
    """SFT training is unchanged. Only epoch evaluation uses constrained generation."""

    def __init__(self, *args, prefix_cache, **kwargs):
        super().__init__(*args, **kwargs)
        tok = self.processing_class
        self.sid_constraint = SIDBeamConstraint(
            SidPrefixTrie(prefix_cache, tok.eos_token_id), tok, self.accelerator.device
        )
        self.beam_config = GenerationConfig(
            num_beams=K, num_return_sequences=K, do_sample=False,
            max_new_tokens=SID_LENGTH, use_cache=True, pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id, return_dict_in_generate=False,
        )

    def _prepare_dataset(self, dataset, processing_class, args, packing, formatting_func, dataset_name):
        if dataset_name == "eval":
            # Gold is a set of SID strings, not token-level language modeling labels.
            return dataset
        return super()._prepare_dataset(dataset, processing_class, args, packing, formatting_func, dataset_name)

    @torch.inference_mode()
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        data = self.eval_dataset if eval_dataset is None else eval_dataset
        accelerator = self.accelerator
        model = accelerator.unwrap_model(self.model_wrapped)
        tokenizer = self.processing_class
        was_training = model.training
        start = time.monotonic()
        model.eval()
        try:
            # Shard requests without padding or double-counting the final partial batch.
            local = data.shard(accelerator.num_processes, accelerator.process_index, contiguous=False)
            totals = [0.0, 0.0, 0.0, 0.0]
            for batch in local.iter(batch_size=self.args.per_device_eval_batch_size):
                inputs = tokenizer.pad(
                    {"input_ids": batch["input_ids"]}, padding=True, padding_side="left",
                    return_attention_mask=True, return_tensors="pt",
                ).to(accelerator.device)
                width = inputs["input_ids"].size(1)
                self.sid_constraint.prompt_width = width
                with accelerator.autocast():
                    output = model.generate(
                        **inputs, generation_config=self.beam_config,
                        logits_processor=[self.sid_constraint], synced_gpus=False,
                    )
                tokens = output[:, width:].tolist()
                if len(tokens) != len(batch["gold"]) * K:
                    raise RuntimeError("Beam Search returned an unexpected number of sequences")
                # Preserve added SID tokens even when the tokenizer marks them as special.
                sids = ["".join(tokenizer.convert_ids_to_tokens(row)) for row in tokens]
                for i, gold in enumerate(batch["gold"]):
                    ranked = sids[i * K:(i + 1) * K]
                    if len(set(ranked)) != K or not all(SID_PATTERN.fullmatch(s) for s in ranked):
                        raise RuntimeError(f"Expected {K} distinct complete SIDs per request")
                    for j, value in enumerate(ranking_scores(ranked, gold)):
                        totals[j] += value
                    totals[3] += 1

            sums = accelerator.reduce(
                torch.tensor(totals, dtype=torch.float64, device=accelerator.device), reduction="sum"
            ).tolist()
            if sums[3] != len(data) or not sums[3]:
                raise RuntimeError("Incomplete ranking evaluation")
            metrics = {
                f"{metric_key_prefix}_{name}_at_{K}": value / sums[3]
                for name, value in zip(("ndcg", "hr", "mrr"), sums[:3], strict=True)
            }
            metrics[f"{metric_key_prefix}_requests"] = int(sums[3])
            metrics[f"{metric_key_prefix}_runtime"] = time.monotonic() - start
            self.log(metrics)
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
            return metrics
        finally:
            model.train(was_training)
