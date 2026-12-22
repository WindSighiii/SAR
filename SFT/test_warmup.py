"""Offline CPU smoke test: python -m unittest SFT.test_warmup."""
import tempfile
import unittest

import torch
from datasets import Dataset
from tokenizers import Tokenizer, models
from transformers import (AutoModelForCausalLM, DataCollatorForSeq2Seq, PreTrainedTokenizerFast,
                          Qwen3Config, Qwen3ForCausalLM)
from trl import SFTConfig, SFTTrainer

from SFT import warmup
from SFT.train_sft import encode_targets, load_stage_config


class WarmupTest(unittest.TestCase):
    def test_defaults(self):
        _, cfg = load_stage_config('warmup', None, {})
        _, stage = load_stage_config(1, None, {})
        self.assertEqual(cfg['data'], stage['data'])
        self.assertEqual(str(cfg['output_dir'] / 'final'), stage['model'])
        self.assertEqual((cfg['epochs'], stage['epochs']), (1, 2))
        self.assertFalse(cfg['packing'])

    def test_step_and_export(self):
        tokens = [f'<{k}_{i}>' for k, size in zip('abcde', (512, 256, 128, 64, 64)) for i in range(size)]
        tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(
            {'[PAD]': 0, '[EOS]': 1, '[UNK]': 2}, unk_token='[UNK]')),
            pad_token='[PAD]', eos_token='[EOS]', unk_token='[UNK]')
        tok.add_tokens(tokens + ['<think>', '</think>'])
        tok.chat_template = "{{ messages[1].content }}{% if not enable_thinking %}<think>\n\n</think>\n\n{% endif %}"
        sid = '<a_1><b_2><c_3><d_4><e_5>'
        prompt = [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': '标题：测试'}]
        ds = Dataset.from_list([{'task': task, 'prompt': prompt,
                                 'completion': [{'role': 'assistant', 'content': answer}]}
                                for task, answer in [('note_to_sid', sid), ('sid_to_note', 'title')]])
        groups = warmup.sid_groups(tok)
        with self.assertRaises(ValueError):
            warmup.validate_target([3] * 5, groups)
        rows = warmup.select_titles(ds)
        self.assertEqual(len(rows), 1)
        encoded = Dataset.from_dict(encode_targets(rows[:], tok, 128, groups))
        base = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            tie_word_embeddings=True, eos_token_id=1, pad_token_id=0))
        model = warmup.adapt_model(base, 16, 32)
        weight = warmup.tied_weight(model)
        before = weight.detach().clone()
        active = [n for n, p in model.named_parameters() if p.requires_grad and p is not weight]
        self.assertEqual(len(active), 14)
        self.assertTrue(all('lora_' in n for n in active))
        with tempfile.TemporaryDirectory() as tmp:
            config = SFTConfig(output_dir=tmp, use_cpu=True, bf16=False, max_steps=1, learning_rate=1e-4,
                               gradient_checkpointing=False, completion_only_loss=True, packing=False,
                               save_strategy='no', report_to='none', remove_unused_columns=False)
            trainer = SFTTrainer(model=model, args=config, processing_class=tok, train_dataset=encoded,
                                 data_collator=DataCollatorForSeq2Seq(tok, label_pad_token_id=-100))
            batch = next(iter(trainer.get_train_dataloader()))
            labels = batch['labels'][0].tolist()
            self.assertIn(tok.convert_tokens_to_ids('<think>'), batch['input_ids'][0].tolist())
            self.assertEqual(labels, [-100] * (len(labels)-6) + tok.encode(sid, add_special_tokens=False) + [1])
            trainer.train()
            self.assertFalse(torch.equal(before[:3], weight[:3]))
            self.assertFalse(torch.equal(before[3:], weight[3:]))
            model.eval()
            with torch.no_grad():
                expected = model(input_ids=batch['input_ids']).logits
            warmup.export_merged(model, tok, tmp)
            loaded = AutoModelForCausalLM.from_pretrained(tmp, local_files_only=True)
            torch.testing.assert_close(warmup.tied_weight(loaded), weight)
            torch.testing.assert_close(loaded(input_ids=batch['input_ids']).logits, expected)
