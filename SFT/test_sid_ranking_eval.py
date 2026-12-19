"""Run on a CPU worker with SID_MODEL, SID_CACHE and SID_EVAL set for integration coverage."""
import math
import os
import tempfile
import unittest
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer, EarlyStoppingCallback, Qwen2Config, Qwen2ForCausalLM
from trl import SFTConfig

from infer.infer_beam_topk import SidPrefixTrie
from SFT.sid_ranking_eval import BEST_METRIC, K, RankingSFTTrainer, load_ranking_data, ranking_scores


class RankingTests(unittest.TestCase):
    def test_multiple_positives(self):
        ndcg, hr, mrr = ranking_scores(["x", "b", "a", "a"], ["a", "b", "b"])
        self.assertAlmostEqual(ndcg, (1 / math.log2(3) + 0.5) / (1 + 1 / math.log2(3)))
        self.assertEqual((hr, mrr), (1, 0.5))
        self.assertEqual(BEST_METRIC, "eval_ndcg_at_10")
        ranked = list(range(1, K + 2))
        self.assertEqual(ranking_scores(ranked, [K + 1]), (0, 0, 0))
        self.assertEqual(ranking_scores(ranked, [K]), (1 / math.log2(K + 1), 1, 1 / K))
        self.assertEqual(ranking_scores(ranked, ranked), (1, 1, 1))
        self.assertEqual(ranking_scores(["a", "a"], ["a"]), (1, 1, 1))
        with self.assertRaises(ValueError):
            ranking_scores(["a"], [])

    @unittest.skipUnless(all(os.getenv(k) for k in ("SID_MODEL", "SID_CACHE", "SID_EVAL")),
                         "Set paths for the offline integration test")
    def test_trl_beams_and_stopping(self):
        tok = AutoTokenizer.from_pretrained(os.environ["SID_MODEL"], local_files_only=True)
        cache = os.environ["SID_CACHE"]
        data = load_ranking_data(Path(os.environ["SID_EVAL"]), tok, 1024)
        print("requests", len(data), "max prompt length", len(data[-1]["input_ids"]), flush=True)
        self.assertGreater(len(data), 1)
        trie = SidPrefixTrie(cache, tok.eos_token_id)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=True,
            eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
        ))
        with tempfile.TemporaryDirectory() as tmp:
            args = SFTConfig(
                output_dir=tmp, use_cpu=True, bf16=False, fp16=False, report_to="none", disable_tqdm=True,
                per_device_eval_batch_size=2, per_device_train_batch_size=1, gradient_checkpointing=False,
                eval_strategy="epoch", save_strategy="epoch", eval_packing=False, load_best_model_at_end=True,
                metric_for_best_model=BEST_METRIC, greater_is_better=True, max_length=1024,
                optim="adamw_torch", remove_unused_columns=False,
            )
            trainer = RankingSFTTrainer(
                model=model, args=args, processing_class=tok, prefix_cache=cache,
                train_dataset=Dataset.from_list([{"input_ids": [1, 2, 3], "labels": [1, 2, 3]}]),
                eval_dataset=data.select([0, len(data) - 1]),
                callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
            )
            # Check every decoded path against the independent CPU trie implementation.
            original_generate = model.generate
            def checked_generate(**kwargs):
                generated = original_generate(**kwargs)
                rows = generated[:, kwargs["input_ids"].shape[1]:].tolist()
                self.assertEqual(len(rows), 2 * K)
                for row in rows:
                    self.assertEqual(len(row), 5)
                    for i, token in enumerate(row):
                        self.assertIn(token, trie.allowed_tokens(row[:i]))
                return generated

            model.generate = checked_generate
            model.train()
            metrics = trainer.evaluate()
            self.assertTrue(model.training)
            self.assertEqual(metrics["eval_requests"], 2)
            for metric in (BEST_METRIC, f"eval_hr_at_{K}", f"eval_mrr_at_{K}"):
                self.assertTrue(0 <= metrics[metric] <= 1)
            self.assertTrue(trainer._determine_best_metric(metrics, trial=None))
            for n in range(1, 4):
                trainer.control = trainer.callback_handler.on_evaluate(
                    args, trainer.state, trainer.control, {**metrics, f"eval_hr_at_{K}": n / 3}
                )
                self.assertEqual(trainer.control.should_training_stop, n == 3)


if __name__ == "__main__":
    unittest.main()
