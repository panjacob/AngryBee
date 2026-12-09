#!/usr/bin/env python3
"""Make the public OpenPI tokenizer loadable by the local LeRobot checkpoint."""

import argparse
import json
from pathlib import Path

from sentencepiece import SentencePieceProcessor
from transformers import AutoTokenizer, GemmaTokenizer
from transformers.tokenization_utils_base import generate_merges


def prepare_tokenizer(checkpoint):
    source = SentencePieceProcessor(model_file=str(checkpoint / 'paligemma_tokenizer.model'))
    vocab = {source.id_to_piece(index): index for index in range(source.vocab_size())}
    scores = {piece: source.get_score(index) for piece, index in vocab.items()}
    tokenizer = GemmaTokenizer(
        vocab=vocab, merges=generate_merges(vocab, scores),
        pad_token=source.id_to_piece(source.pad_id()),
        bos_token=source.id_to_piece(source.bos_id()),
        eos_token=source.id_to_piece(source.eos_id()),
        unk_token=source.id_to_piece(source.unk_id()),
        add_bos_token=True, add_eos_token=False, padding_side='right',
    )
    tokenizer_dir = checkpoint / 'tokenizer'
    tokenizer.save_pretrained(tokenizer_dir)

    # Check what LeRobot will actually reload, including BOS and right padding.
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    prompt = 'Task: Pick up the cube and place it on the platform., State: 0 42 127 128 254 255;\nAction: '
    expected = source.encode(prompt, add_bos=True)
    encoded = tokenizer(prompt, max_length=200, padding='max_length', truncation=True)
    padding = 200 - len(expected)
    if (encoded.input_ids != expected + [source.pad_id()] * padding
            or encoded.attention_mask != [1] * len(expected) + [0] * padding):
        raise ValueError('The converted tokenizer does not match OpenPI on the Rubik prompt.')

    config_path = checkpoint / 'policy_preprocessor.json'
    config = json.loads(config_path.read_text())
    step, = [step for step in config['steps'] if step['registry_name'] == 'tokenizer_processor']
    step['config']['tokenizer_name'] = tokenizer_dir.name
    step.setdefault('artifacts', {})['tokenizer_name'] = tokenizer_dir.name
    pending = config_path.with_suffix('.json.tmp')
    pending.write_text(json.dumps(config, indent=2) + '\n')
    pending.replace(config_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    prepare_tokenizer(parser.parse_args().checkpoint.resolve())
