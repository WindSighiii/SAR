"""Title-to-SID warmup: LoRA projections and one fully trainable tied weight."""

PROJECTIONS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def select_titles(dataset):
    selected = dataset.filter(lambda task: task == 'note_to_sid', input_columns=['task'],
                              desc='Warmup: title → SID')
    if not len(selected):
        raise ValueError('Warmup requires note_to_sid rows in Stage 1 data')
    return selected


def sid_groups(tokenizer):
    vocab = tokenizer.get_vocab()
    groups = tuple({vocab[f'<{letter}_{i}>'] for i in range(size)}
                   for letter, size in zip('abcde', (512, 256, 128, 64, 64)))
    if len(set.union(*groups)) != 1024 or tokenizer.eos_token_id is None:
        raise ValueError('Expected 1024 distinct SID tokens and EOS')
    return groups


def validate_target(target, groups):
    if len(target) != 5 or any(token not in group for token, group in zip(target, groups)):
        raise ValueError('Warmup requires exactly five SID tokens in a/b/c/d/e order')


def tied_weight(model):
    weight = model.get_input_embeddings().weight
    if weight is not model.get_output_embeddings().weight:
        raise ValueError('Warmup requires tied embed_tokens and lm_head weights')
    return weight


def adapt_model(base, rank, alpha):
    from peft import LoraConfig, get_peft_model

    tied_weight(base)
    model = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', r=rank, lora_alpha=alpha,
                                            target_modules=PROJECTIONS, bias='none'))
    # PEFT freezes the base. Unfreeze the shared Parameter, not two module copies.
    tied_weight(model).requires_grad_(True)
    model.print_trainable_parameters()
    return model


def export_merged(model, tokenizer, destination):
    merged = model.merge_and_unload()
    tied_weight(merged)
    merged.save_pretrained(destination, safe_serialization=True)
    tokenizer.save_pretrained(destination)
