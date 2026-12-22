"""Text-only SID rollouts for TRL 1.20.0. The distillation loss is inherited."""

import torch
from trl import DistillationTrainer
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.utils import pad

from infer.infer_beam_topk import SidPrefixTrie


SID_LENGTH = 5


def validate_trie(trie, tokenizer, eos_ids):
    """A cache built with a different SID token ordering would silently corrupt rollouts."""
    if len(trie.stage_sizes) != SID_LENGTH:
        raise ValueError("Expected a five-stage SID trie")
    vocab = tokenizer.get_vocab()
    for stage, size, ranks in zip("abcde", trie.stage_sizes, trie.stage_ranks, strict=True):
        for rank in range(size):
            name = f"<{stage}_{rank}>"
            token = vocab.get(name)
            if token is None or token in eos_ids or ranks.get(token) != rank:
                raise ValueError(f"SID cache/tokenizer mismatch at {name}")


class SIDDistillationTrainer(DistillationTrainer):
    """Use the student's current policy restricted to valid SID continuations."""

    def __init__(self, *args, prefix_cache=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.trie = None
        if prefix_cache is not None:
            if self.use_vllm or self.tools or self._is_vlm:
                raise ValueError("SID constraints require text-only Transformers generation without tools")
            if self.max_completion_length != SID_LENGTH or not self.generation_config.do_sample:
                raise ValueError("SID rollouts require sampling exactly five tokens")
            self.trie = SidPrefixTrie(prefix_cache, self._tokenizer.eos_token_id)
            validate_trie(self.trie, self._tokenizer, self.eos_token_ids)

    @torch.no_grad()
    def _generate_single_turn(self, prompt_ids, images, multimodal_fields, has_tool_images=False):
        if self.trie is None:
            return super()._generate_single_turn(prompt_ids, images, multimodal_fields, has_tool_images)
        if images is not None or multimodal_fields or has_tool_images:
            raise ValueError("Only text prompts are supported for SID rollouts")

        # Mask from lengths, not token IDs. A pad token may also occur inside the chat.
        rows = [torch.tensor(ids, dtype=torch.long) for ids in prompt_ids]
        padding = dict(padding_side="left", pad_to_multiple_of=self.pad_to_multiple_of)
        device = self.accelerator.device
        ids = pad(rows, padding_value=self._tokenizer.pad_token_id, **padding).to(device)
        mask = pad([torch.ones_like(row) for row in rows], padding_value=0, **padding).to(device)
        width = ids.shape[1]

        def allowed_tokens(batch_id, sequence):
            # Exclude the entire left-padded prompt, including all historical SIDs.
            options = self.trie.allowed_tokens(sequence[width:].tolist())
            if not options or any(eos in options for eos in self.eos_token_ids):
                raise ValueError(f"Invalid SID prefix in row {batch_id} at depth {len(sequence) - width}")
            return options

        with (
            unwrap_model_for_generation(
                self.model_wrapped,
                self.accelerator,
                gather_deepspeed3_params=self.args.ds3_gather_for_generation,
                generation_kwargs=self.generation_kwargs,
                gradient_checkpointing_kwargs=self.args.gradient_checkpointing_kwargs,
            ) as student,
            self._dist.summon_full_params(self.model_wrapped, recurse=False),
        ):
            generated = student.generate(
                input_ids=ids,
                attention_mask=mask,
                generation_config=self.generation_config,
                prefix_allowed_tokens_fn=allowed_tokens,
            )

        completions = generated[:, width:].tolist()
        if len(completions) != len(rows) or any(len(row) != SID_LENGTH for row in completions):
            raise RuntimeError("Expected exactly one five-token SID per prompt")
        return completions
