#!/usr/bin/env python3
"""Reproduce Shared Center Updates Create Routing Aliases in Activation Dictionaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
INPUTS = ROOT / 'data/inputs'
REFERENCE = ROOT / 'data/reference'
MODELS = {'gpt2': (6, 8), 'qwen': (13, 17)}
SPLITS = ('train', 'validation', 'test')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def run(script, *arguments, threads=2):
    env = os.environ.copy()
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[variable] = str(threads)
    subprocess.run([sys.executable, str(SRC / script), *map(str, arguments)],
                   env=env, check=True)


def run_directory(target, script, *arguments, required='results.json', flag='--out_dir', threads=2):
    """Only publish a run directory once the producing process succeeds."""
    if (target / required).is_file():
        print(f'Using existing {target}', flush=True)
        return
    if target.exists():
        raise FileExistsError(f'An incomplete directory already exists: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{target.name}-', dir=target.parent) as scratch:
        staging = Path(scratch) / 'run'
        run(script, *arguments, flag, staging, threads=threads)
        result_path = staging / required
        if not result_path.is_file():
            raise RuntimeError(f'{script} did not produce {required}')
        if required == 'results.json':
            result = read(result_path)
            result['configuration']['out_dir'] = str(target)
            result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        staging.rename(target)


def layer_inputs(cache, layer):
    files = [cache / f'{split}_layer{layer}.npy' for split in SPLITS]
    manifest = cache / 'manifest.json'
    scale = read(manifest)['training_scale'][str(layer)]
    return ['--train_path', files[0], '--discovery_path', files[1],
            '--score_path', files[2], '--source_manifest', manifest, '--scale', scale]


def extract(study, cache, args):
    if (cache / 'manifest.json').is_file():
        manifest = read(cache / 'manifest.json')
        reference = read(INPUTS / f'{study}.json')
        if (manifest.get('tokens_only') or not manifest.get('training_scale')
                or manifest.get('revision', manifest.get('model_revision'))
                != reference.get('revision', reference.get('model_revision'))):
            raise ValueError(f'Existing cache is incompatible with {study}: {cache}')
        print(f'Using existing {cache}', flush=True)
        return
    options = ['--format', args.format]
    if args.dataset_dir:
        options += ['--dataset-dir', args.dataset_dir]
    if args.offline:
        options.append('--offline')
    # Align the process thread environment with the recorded model forwards.
    run('extract_activations.py', study, '--out', cache, *options,
        threads=2 if study == 'shuffled' else 4)


def cross_model(args):
    base = args.work / 'cross_model'
    models = (args.model,) if args.model else MODELS
    for model in models:
        cache = base / f'{model}_cache'
        extract(model, cache, args)
        for layer in ((args.layer,) if args.layer is not None else MODELS[model]):
            case = base / f'{model}_layer{layer}'
            run_directory(case, 'run_matched_updates.py', *layer_inputs(cache, layer),
                          '--seeds', *range(100, 105), '--threads', 2, '--include_reference_controls',
                          '--protocol', INPUTS / 'cross_model_protocol.md')
            if not (case / 'evaluated.json').is_file():
                run('evaluate_cross_model.py', '--model', model, '--layer', layer,
                    '--cache-dir', cache, '--run-dir', case)
    print(f'Cross-model results are in {base}', flush=True)


def shuffled(args):
    cache = args.work / 'shuffled_cache'
    extract('shuffled', cache, args)
    for layer in MODELS['gpt2']:
        run_directory(args.work / f'fresh_layer{layer}', 'run_routing_mechanism.py',
                      *layer_inputs(cache, layer), '--threads', 2)


def synthetic(args):
    run_directory(args.work / 'synthetic', 'run_routing_mechanism.py', '--synthetic',
                  '--pool_rows', 16384, '--eval_rows', 4096, '--n_splats', 64,
                  '--top_m', 1, 2, 4, 8, '--batch_size', 256, '--threads', 2)


def historical(args):
    import numpy as np

    expected = [(args.val, (300000, 768))]
    if args.train:
        expected.append((args.train, (10000000, 768)))
    for path, shape in expected:
        data = np.load(path, mmap_mode='r')
        if data.shape != shape:
            raise ValueError(f'Expected original shape {shape} for {path}, found {data.shape}')
    checkpoints = {}
    if args.checkpoints_dir:
        for name, digest in read(INPUTS / 'historical_checkpoints.json').items():
            path = args.checkpoints_dir / name
            if sha(path) != digest:
                raise ValueError(f'Historical checkpoint checksum mismatch: {path}')
            condition = 'winner' if 'winnerema' in name else 'all'
            checkpoints[condition, int(path.stem[-1])] = path
    if args.train:
        original = ['--train_path', args.train, '--val_path', args.val]
        for name, options in [
            ('real_pilot', []),
            ('real_followup_matched_threads', ['--seeds', *range(3, 8)]),
            ('real_width3072', ['--n_splats', 3072, '--eval_rows', 16384, '--snapshots', 0, 500, 1000]),
        ]:
            run_directory(args.work / name, 'run_routing_mechanism.py', *original,
                          '--threads', 4, *options, threads=4)
        pool = args.work / 'real_pilot/pool_indices.npy'
        run_directory(args.work / 'matched_updates', 'run_matched_updates.py', *original,
                      '--pool_indices', pool, '--protocol', INPUTS / 'historical_matched_protocol.md')
        for seed in range(3):
            run_directory(args.work / f'full_decoder_seed{seed}', 'run_decoder_controls.py',
                          *original, '--pool_indices', pool, '--seeds', seed, '--threads', 2)
        if not (args.work / 'full_decoder_summary.json').is_file():
            run('evaluate_decoder_controls.py', '--run-dir', args.work, '--val-path', args.val)
    if checkpoints:
        crossfit = args.work / 'historical_repaired_crossfit.json'
        if not crossfit.is_file():
            args.work.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.work) as scratch:
                staging = Path(scratch) / crossfit.name
                run('evaluate_crossfit_stability.py', '--checkpoints', *checkpoints.values(),
                    '--val_path', args.val, '--batch_size', 256, '--device', 'cpu',
                    '--pair_within_center_update', '--json_out', staging, threads=4)
                staging.rename(crossfit)
        for (condition, seed), path in checkpoints.items():
            run_directory(args.work / f'null_{condition}_seed{seed}', 'evaluate_sibling_null.py',
                          '--condition', condition, '--seed', seed, '--val_path', args.val,
                          '--checkpoint', path, '--crossfit', crossfit, threads=4)
        run_directory(args.work / 'historical_precision', 'audit_precision_full.py',
                      '--val-path', args.val, '--checkpoints-dir', args.checkpoints_dir,
                      required='precision_full_results.json', flag='--out', threads=4)
        summarize_ties(args.work)


def summarize_ties(work):
    sys.path.insert(0, str(SRC))
    from historical_ties import write_summary
    write_summary(work)


def historical_null(args):
    inputs = INPUTS / 'historical_routes'
    archive = read(inputs / 'manifest.json')
    conditions = [args.condition] if args.condition else ['all', 'winner']
    seeds = [args.seed] if args.seed is not None else range(3)
    for condition in conditions:
        for seed in seeds:
            case = f'{condition}_seed{seed}'
            path = inputs / f'{case}.npz'
            if sha(path) != archive[path.name]['sha256']:
                raise ValueError(f'Archived route checksum mismatch: {path}')
            run_directory(args.work / f'null_{case}', 'evaluate_sibling_null.py',
                          '--condition', condition, '--seed', seed, '--routes', path,
                          '--crossfit', REFERENCE / 'historical_repaired_crossfit.json', threads=4)
    if all((args.work / f'null_{c}_seed{s}/results.json').is_file()
           for c in ['all', 'winner'] for s in range(3)):
        summarize_ties(args.work)


def report(args):
    sys.path.insert(0, str(SRC))
    from make_paper_figures import build

    provenance = {}
    archive = read(REFERENCE / 'manifest.json')['files']

    def load(name):
        candidate = args.from_run / name if args.from_run else None
        if name.startswith('cross_model/') and candidate and candidate.parent.exists():
            for required in ('results.json', 'evaluated.json'):
                if not (candidate.parent / required).is_file():
                    raise ValueError(f'Finish the cross-model case before building its report: {candidate.parent}')
        if candidate and candidate.is_file():
            path = candidate
            origin = 'rerun'
        else:
            path = REFERENCE / name
            origin = 'archive'
        digest = sha(path)
        if origin == 'archive' and digest != archive[name]['packaged_sha256']:
            raise ValueError(f'Archived result checksum mismatch: {name}')
        provenance[name] = {'origin': origin, 'sha256': digest}
        return read(path)

    if args.out.exists():
        raise FileExistsError(f'Use a new report directory: {args.out}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.report-', dir=args.out.parent) as scratch:
        out = Path(scratch) / 'report'
        manifests = {}
        for model in MODELS:
            path = INPUTS / f'{model}.json'
            manifests[model] = read(path)
            provenance[f'inputs/{path.name}'] = {'origin': 'archive', 'sha256': sha(path)}
        build(load, out, ROOT / 'manuscript', manifests)
        (out / 'sources.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
        if args.from_run:
            note = ('> This report incorporates completed reruns listed in sources.json. '
                    'The narrative is the archived draft and can quote the original numbers.\n\n')
            paper = out / 'PAPER.md'
            paper.write_text(note + paper.read_text(encoding='utf-8'), encoding='utf-8')
        if args.pdf:
            from render_manuscript import render
            render(out)
        out.rename(args.out)
    print(f'Wrote six figures, result tables, and an assembled manuscript to {args.out}')


def compare(args):
    from statistics import mean

    comparisons = []
    for model, layers in MODELS.items():
        for layer in layers:
            case = f'cross_model/{model}_layer{layer}/evaluated.json'
            actual = args.work / case
            if not actual.is_file():
                continue
            archive = read(REFERENCE / case)
            rerun = read(actual)
            expected, measured = [
                {(row['condition'], row['seed']): row['tie_average'] for row in record['runs']}
                for record in (archive, rerun)
            ]
            if expected.keys() != measured.keys() or len(measured) != 40 or len(rerun['null']) != 10:
                raise ValueError(f'Expected 40 endpoints and 10 checkpoint nulls in {actual}')
            if any(len(row['values']) != 99 for row in rerun['null']):
                raise ValueError(f'Expected 99 null replicas per checkpoint in {actual}')
            rules = {}
            for rule in ('natural', 'uniform', 'transplanted'):
                pairs = [(measured[rule + '_all', seed] - measured[rule + '_winner', seed],
                          expected[rule + '_all', seed] - expected[rule + '_winner', seed])
                         for seed in range(100, 105)]
                rules[rule] = {'rerun_mean': mean(a for a, _ in pairs),
                               'archive_mean': mean(b for _, b in pairs),
                               'positive_seeds': sum(a > 0 for a, _ in pairs)}
            randomizations = {(r['condition'], r['seed']): r for r in archive['null']}
            comparisons.append({
                'model': model, 'layer': layer, 'runs': len(measured),
                'null_replicates': sum(len(r['values']) for r in rerun['null']),
                'null_exceedances': sum(r['exceedances'] for r in rerun['null']),
                'max_abs_endpoint_delta': max(abs(measured[k] - expected[k]) for k in measured),
                'max_abs_null_mean_delta': max(abs(r['mean'] - randomizations[r['condition'], r['seed']]['mean'])
                                               for r in rerun['null']),
                'paired_contrasts': rules,
            })
    if not comparisons:
        raise ValueError(f'No completed cross-model evaluations in {args.work}')
    print(json.dumps(comparisons, indent=2))


def public_options(parser):
    parser.add_argument('--dataset-dir', type=Path, help='Use existing pinned source shards')
    parser.add_argument('--format', choices=['parquet', 'arrow'], default='parquet')
    parser.add_argument('--offline', action='store_true', help='Require cached models and dataset shards')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create_report = commands.add_parser('report', help='Build the manuscript outputs from archived numbers')
    create_report.add_argument('--out', type=Path, default=ROOT / 'outputs')
    create_report.add_argument('--from-run', type=Path, help='Overlay completed reruns on the archive')
    create_report.add_argument('--pdf', action='store_true', help='Also typeset a review PDF')
    create_report.set_defaults(handler=report)
    comparison = commands.add_parser('compare', help='Compare completed cross-model reruns with the archive')
    comparison.add_argument('--work', type=Path, default=ROOT / 'work')
    comparison.set_defaults(handler=compare)
    null = commands.add_parser('historical-null', help='Recompute historical nulls from archived route incidence')
    null.add_argument('--work', type=Path, default=ROOT / 'work')
    null.add_argument('--condition', choices=['all', 'winner'])
    null.add_argument('--seed', type=int, choices=range(3))
    null.set_defaults(handler=historical_null)
    cross = commands.add_parser('cross-model', help='Rerun all or part of the main public-data experiment')
    cross.add_argument('--model', choices=list(MODELS))
    cross.add_argument('--layer', type=int)
    for name, handler in [('cross-model', cross_model), ('shuffled', shuffled),
                          ('synthetic', synthetic), ('historical', historical)]:
        stage = cross if name == 'cross-model' else commands.add_parser(name, help=f'Rerun the {name} experiment')
        stage.add_argument('--work', type=Path, default=ROOT / 'work')
        if name in ('cross-model', 'shuffled'):
            public_options(stage)
        if name == 'historical':
            stage.add_argument('--val', type=Path, required=True)
            stage.add_argument('--train', type=Path)
            stage.add_argument('--checkpoints-dir', type=Path)
        stage.set_defaults(handler=handler)
    args = parser.parse_args()
    if args.command == 'cross-model' and args.layer is not None:
        if not args.model or args.layer not in MODELS[args.model]:
            parser.error('--layer requires a model with that manuscript block index')
    if args.command == 'historical' and not (args.train or args.checkpoints_dir):
        parser.error('Historical reruns require --train, --checkpoints-dir, or both')
    args.handler(args)


if __name__ == '__main__':
    main()
