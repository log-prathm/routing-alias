"""Reconstruct the original model windows and extract CPU block outputs."""
import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from public_inputs import INPUTS, MODELS, SIZES, collect_documents, model_path, read, resolve_sources, sha


def article_inputs(tokenizer, paths, documents, size):
    texts = collect_documents(paths, documents)
    tokens, document_ids, offsets = [], [], []
    for index, document in enumerate(documents):
        text = texts[document['source_rows'][0]]
        encoded = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
        count = 128 * document['n_windows']
        if not 128 <= count <= min(len(encoded), 512):
            raise ValueError('Article can no longer supply its recorded windows')
        tokens.extend(encoded[:count])
        document_ids.extend([index] * count)
        offsets.extend(range(count))
    if len(tokens) != size:
        raise ValueError(f'Expected {size} tokens, found {len(tokens)}')
    return {
        'token_ids': np.asarray(tokens, dtype=np.int32),
        'document_ids': np.asarray(document_ids, dtype=np.int32),
        'token_offsets': np.asarray(offsets, dtype=np.int32),
        'window_positions': np.arange(size, dtype=np.int32) % 128,
    }


def shuffled_inputs(tokenizer, paths, size, seed):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def table(path):
        if path.suffix == '.parquet':
            return pq.read_table(path, columns=['text'])
        with pa.memory_map(str(path)) as source:
            return pa.ipc.open_stream(source).read_all().select(['text'])

    column = pa.concat_tables([table(path) for path in paths])['text']
    tokens, source_rows = [], []
    for row in np.random.default_rng(seed).permutation(len(column)):
        text = column[int(row)].as_py()
        if not text.strip():
            continue
        ids = [tokenizer.bos_token_id] + tokenizer.encode(text, add_special_tokens=False, verbose=False)
        tokens.extend(ids)
        source_rows.extend([row] * len(ids))
        if len(tokens) >= size:
            break
    if len(tokens) < size:
        raise ValueError('Source split cannot supply the required tokens')
    return {
        'token_ids': np.asarray(tokens[:size], dtype=np.int32),
        'source_rows': np.asarray(source_rows[:size], dtype=np.int64),
        'window_positions': np.arange(size, dtype=np.int32) % 128,
    }


def forward_split(model, blocks, layers, tokens, split, out):
    import torch

    dimension = model.config.hidden_size
    capture = {}
    handles = []

    def hook(layer):
        def store(_module, _inputs, output):
            capture[layer] = output[0] if isinstance(output, tuple) else output
        return store

    for layer in layers:
        handles.append(blocks[layer].register_forward_hook(hook(layer)))
    arrays = {
        layer: np.lib.format.open_memmap(
            out / f'{split}_layer{layer}.npy', mode='w+', dtype=np.float32,
            shape=(len(tokens), dimension),
        )
        for layer in layers
    }
    try:
        with torch.inference_mode():
            for start in range(0, len(tokens), 1024):
                batch = torch.from_numpy(tokens[start:start + 1024].astype(np.int64)).reshape(-1, 128)
                model(input_ids=batch, use_cache=False)
                for layer, output in arrays.items():
                    acts = capture[layer].reshape(-1, dimension).numpy()
                    if not np.isfinite(acts).all():
                        raise ValueError(f'Nonfinite activations at {split} layer {layer}')
                    output[start:start + len(acts)] = acts
        for output in arrays.values():
            output.flush()
    finally:
        for handle in handles:
            handle.remove()


def extract(args, destination):
    threads = 2 if args.study == 'shuffled' else 4
    # Tensor kernels can see the process's OpenMP settings before set_num_threads.
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(threads)
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    from transformers import __version__ as transformers_version

    reference = read(INPUTS / f'{args.study}.json')
    model_name = 'gpt2' if args.study == 'shuffled' else args.study
    repo, revision, layers = MODELS[model_name]
    source_files = resolve_sources(args.dataset_dir, args.format, args.offline)
    path = model_path(model_name, args.offline, tokenizer_only=args.tokens_only)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    shuffled = args.study == 'shuffled'
    torch_version = None
    if not args.tokens_only:
        import torch

        torch_version = torch.__version__
        torch.set_num_threads(threads)
        torch.manual_seed(20260907 if shuffled else 20260908)
        model_class = AutoModelForCausalLM if shuffled else AutoModel
        model = model_class.from_pretrained(path, dtype=torch.float32, local_files_only=True).eval()
        if shuffled:
            model = model.transformer
        blocks = model.h if model_name == 'gpt2' else model.layers
    manifest = {
        'model': repo, 'revision': revision, 'layers': list(layers),
        'tokens_only': args.tokens_only, 'dtype': 'float32', 'source_format': args.format,
        'threads': threads, 'batch_sequences': 8, 'window_length': 128,
        'torch': torch_version, 'transformers': transformers_version, 'numpy': np.__version__,
        'sha256': {}, 'training_scale': {}, 'splits': {},
    }
    for split_index, (split, size) in enumerate(SIZES.items()):
        entry = reference['splits'][split]
        if shuffled:
            inputs = shuffled_inputs(tokenizer, source_files[split], size, 20260907 + split_index)
        else:
            inputs = article_inputs(tokenizer, source_files[split], entry['documents'], size)
        manifest['splits'][split] = entry
        for name, array in inputs.items():
            file = destination / f'{split}_{name}.npy'
            np.save(file, array)
            digest = sha(file)
            if digest != reference['sha256'][file.name]:
                raise ValueError(f'Token or window metadata does not match the archived input: {file.name}')
            manifest['sha256'][file.name] = digest
        if not args.tokens_only:
            forward_split(model, blocks, layers, inputs['token_ids'], split, destination)
            for layer in layers:
                file = destination / f'{split}_layer{layer}.npy'
                manifest['sha256'][file.name] = sha(file)
                if split == 'train':
                    data = np.load(file, mmap_mode='r')
                    # The historical shuffled cache reduced the sum in 4096-row chunks.
                    block_size = 4096 if shuffled else len(data)
                    energy = sum(np.square(data[i:i + block_size].astype(np.float64)).sum()
                                 for i in range(0, len(data), block_size))
                    manifest['training_scale'][str(layer)] = float(np.sqrt(data.shape[1] / (energy / size)))
        print(f'{args.study} {split}: {size:,} tokens match the archived inputs', flush=True)
    manifest['activation_hashes_match'] = {
        name: digest == reference['sha256'][name]
        for name, digest in manifest['sha256'].items() if '_layer' in name
    }
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if not args.tokens_only:
        print(f'{args.study}: activation-byte matches {sum(manifest["activation_hashes_match"].values())}'
              f'/{len(manifest["activation_hashes_match"])}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=[*MODELS, 'shuffled'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dataset-dir', type=Path)
    parser.add_argument('--format', choices=['parquet', 'arrow'], default='parquet')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--tokens-only', action='store_true')
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'Use a new output directory: {args.out}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.extract-', dir=args.out.parent) as scratch:
        staging = Path(scratch) / 'cache'
        staging.mkdir()
        extract(args, staging)
        shutil.move(staging, args.out)


if __name__ == '__main__':
    main()
