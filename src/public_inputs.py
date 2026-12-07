"""Pinned public inputs and article checks for the WikiText experiments."""
import hashlib
import json
import re
from pathlib import Path

import pyarrow.ipc as ipc
import pyarrow.parquet as pq

HEADER = re.compile(r'^\s*=\s+([^=].*?[^=]|[^=])\s+=\s*$')
GPT_REV = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
QWEN_REV = '060db6499f32faf8b98477b0a26969ef7d8b9987'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def normalized(text):
    return ' '.join(text.casefold().split())


def text_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def text_rows(paths):
    for path in paths:
        if path.suffix == '.parquet':
            batches = pq.ParquetFile(path).iter_batches(columns=['text'], batch_size=4096)
            for batch in batches:
                for text in batch.column(0).to_pylist():
                    if not isinstance(text, str):
                        raise ValueError('Expected nonnull text rows')
                    yield text
        elif path.suffix == '.arrow':
            with path.open('rb') as handle:
                for batch in ipc.open_stream(handle):
                    position = batch.schema.get_field_index('text')
                    if position < 0:
                        raise ValueError('Missing text column')
                    for text in batch.column(position).to_pylist():
                        if not isinstance(text, str):
                            raise ValueError('Expected nonnull text rows')
                        yield text
        else:
            raise ValueError('Only pinned Parquet/Arrow sources are supported')


def article_stream(rows):
    title, parts, indices = None, [], []
    article_index = -1
    for index, text in enumerate(rows):
        match = HEADER.match(text)
        if match:
            if title is not None:
                yield article_index, title, parts, indices
            article_index += 1
            title, parts, indices = normalized(match.group(1)), [], []
        if title is not None:
            parts.append(text)
            indices.append(index)
    if title is not None:
        yield article_index, title, parts, indices


def collect_documents(paths, requested):
    desired = {r['source_rows'][0]: r for r in requested}
    if len(desired) != len(requested):
        raise ValueError('Duplicated selected article starts')
    found = {}
    for index, title, parts, rows in article_stream(text_rows(paths)):
        if rows[0] not in desired:
            continue
        expected = desired[rows[0]]
        text = ''.join(parts)
        if rows != expected['source_rows']:
            raise AssertionError('Selected article boundaries/rows changed')
        if text_hash(title) != expected['title_hash'] or text_hash(normalized(text)) != expected['article_text_hash']:
            raise AssertionError('Selected article title/content changed')
        if 'article_index' in expected and index != expected['article_index']:
            raise AssertionError('Selected article index changed')
        long_rows = sorted({text_hash(normalized(line)) for line in text.splitlines() if len(normalized(line)) >= 128})
        if long_rows != expected['long_row_hashes']:
            raise AssertionError('Selected long-row identities changed')
        found[rows[0]] = text
    if len(found) != len(requested):
        raise AssertionError('Not all frozen selected articles found')
    return found




INPUTS = Path(__file__).resolve().parents[1] / 'data/inputs'
MODELS = {
    'gpt2': ('gpt2', GPT_REV, (6, 8)),
    'qwen': ('Qwen/Qwen2.5-0.5B', QWEN_REV, (13, 17)),
}
SIZES = {'train': 65536, 'validation': 8192, 'test': 8192}


def resolve_sources(dataset_dir=None, source_format='parquet', offline=False):
    """Resolve the four pinned shards and check each file before reading."""
    from huggingface_hub import hf_hub_download

    registry = read(INPUTS / 'sources.json')
    if dataset_dir is None and source_format != 'parquet':
        raise ValueError('Supply --dataset-dir for the original Arrow files')
    paths = {}
    for split, records in registry[source_format].items():
        paths[split] = []
        for record in records:
            name = record['name']
            path = dataset_dir / name if dataset_dir else Path(hf_hub_download(
                registry['repo'], f"{registry['configuration']}/{name}",
                repo_type='dataset', revision=registry['public_revision'],
                local_files_only=offline,
            ))
            if not path.is_file() or sha(path) != record['sha256']:
                raise ValueError(f'Missing or changed pinned source file: {name}')
            paths[split].append(path)
    return paths


def model_path(name, offline, tokenizer_only=False):
    from huggingface_hub import snapshot_download

    repo, revision, _ = MODELS[name]
    files = ['config.json', 'tokenizer*.json', 'vocab.json', 'merges.txt']
    if not tokenizer_only:
        files.append('model.safetensors')
    return snapshot_download(
        repo, revision=revision, allow_patterns=files, local_files_only=offline,
    )
