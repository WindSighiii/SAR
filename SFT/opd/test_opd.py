"""Offline CPU smoke test. Uses random tiny models, never the SFT weights."""

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from trl import DistillationConfig, DistillationTrainer

from .train import load_prompts, main, shared_tokenizer
from .sid_distillation_trainer import SIDDistillationTrainer, validate_trie


class TestOPD(unittest.TestCase):
    def test_prompt_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.jsonl"
            row = {"prompt": [{"role": "user", "content": "test"}], "search_idx": 1}
            path.write_text((json.dumps(row) + "\n") * 2)
            data = load_prompts(path)
            self.assertEqual(len(data), 2)
            self.assertEqual(data[1], row)
            path = Path(tmp) / "bad.jsonl"
            path.write_text('{"messages": []}\n')
            with self.assertRaisesRegex(ValueError, "prompt"):
                load_prompts(path)

    @unittest.skipUnless(os.getenv("SID_STUDENT") and os.getenv("SID_TEACHER") and os.getenv("SID_CACHE"),
                         "Set SID_STUDENT, SID_TEACHER and SID_CACHE to run with real SID metadata")
    def test_rollout_and_loss(self):
        tokenizer = shared_tokenizer(os.environ["SID_STUDENT"], os.environ["SID_TEACHER"])

        def tiny_model(width):
            return Qwen2ForCausalLM(Qwen2Config(
                vocab_size=len(tokenizer), hidden_size=width, intermediate_size=64,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                bos_token_id=tokenizer.bos_token_id, tie_word_embeddings=True,
            ))

        prompts = [[{"role": "user", "content": text}] for text in
                   ("测试", "历史记录 <a_187><b_44><c_84><d_29><e_39>，当前搜索词 上海旅游")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.jsonl"
            path.write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts))
            data = load_prompts(path)
            student, teacher = tiny_model(16), tiny_model(32)
            args = DistillationConfig(
                output_dir=tmp, use_cpu=True, bf16=False, fp16=False,
                use_vllm=False, temperature=1.0, beta=1.0, max_completion_length=5,
                gradient_checkpointing=False, per_device_train_batch_size=2,
                max_steps=1, save_strategy="no", report_to="none", disable_tqdm=True,
                optim="adamw_torch", pad_to_multiple_of=8,
            )
            trainer = SIDDistillationTrainer(
                model=student, teacher_model=teacher, args=args, train_dataset=data,
                processing_class=tokenizer, prefix_cache=os.environ["SID_CACHE"],
            )
            self.assertIs(type(trainer)._compute_loss, DistillationTrainer._compute_loss)
            prompt_ids, images, fields = trainer._tokenize_prompts(prompts)
            self.assertNotEqual(len(prompt_ids[0]), len(prompt_ids[1]))
            completions = trainer._generate_single_turn(prompt_ids, images, fields)
            self.assertEqual(len(completions), 2)
            for row in completions:
                self.assertEqual(len(row), 5)
                for i, token in enumerate(row):
                    self.assertIn(token, trainer.trie.allowed_tokens(row[:i]))
            original = student.get_output_embeddings().weight.detach().clone()
            frozen = [p.detach().clone() for p in teacher.parameters()]
            result = trainer.train()
            self.assertTrue(math.isfinite(result.training_loss) and result.training_loss > 0)
            self.assertFalse(torch.equal(original, student.get_output_embeddings().weight))
            self.assertTrue(all(p.grad is None and torch.equal(p, q)
                                for p, q in zip(teacher.parameters(), frozen, strict=True)))
            trainer.trie.stage_ranks[0].clear()
            with self.assertRaisesRegex(ValueError, "mismatch"):
                validate_trie(trainer.trie, tokenizer, trainer.eos_token_ids)
            trainer.trie = None
            self.assertEqual(len(trainer._generate_single_turn(prompt_ids, images, fields)), 2)

            # Exercise local checkpoint loading and export with the same CLI as the GPU job.
            output = Path(tmp) / "output"
            for name, model in (("student", student), ("teacher", teacher)):
                model.save_pretrained(Path(tmp) / name)
                tokenizer.save_pretrained(Path(tmp) / name)
            cli = [
                "SFT.opd.train", "--student", f"{tmp}/student", "--teacher", f"{tmp}/teacher",
                "--data", str(path), "--output-dir", str(output), "--prefix-cache", os.environ["SID_CACHE"],
                "--cpu", "--max-steps", "1", "--batch-size", "2",
            ]
            with patch.object(sys, "argv", cli):
                main()
            self.assertTrue((output / "checkpoint-1" / "trainer_state.json").is_file())
            self.assertTrue((output / "final" / "model.safetensors").is_file())
            self.assertTrue((output / "final" / "tokenizer.json").is_file())


if __name__ == "__main__":
    unittest.main()
