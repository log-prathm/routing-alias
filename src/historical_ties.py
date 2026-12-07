"""Compute historical discovery-tie sensitivity from rerun route matrices."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from evaluate_cross_model import tie_stat
from evaluate_sibling_null import binary


def write_summary(work):
    cases = []
    for condition in ('all', 'winner'):
        for seed in range(3):
            folder = work / f'null_{condition}_seed{seed}'
            discovery, score = [
                binary(np.load(folder / f'{split}_routes.npy'), 3072)
                for split in ('discovery', 'score')
            ]
            result = json.loads((folder / 'results.json').read_text())
            observed = result['summary']['observed']
            bounds = tie_stat(discovery, score)
            if not bounds['lower'] - 1e-12 <= observed <= bounds['upper'] + 1e-12:
                raise ValueError(f'Historical first-max IoU is outside its tie bounds in {folder.name}')
            cases.append({'condition': condition, 'seed': seed, 'reported': observed, **bounds})
    with NamedTemporaryFile(mode='w', dir=work, encoding='utf-8', delete=False) as output:
        output.write(json.dumps(cases, indent=2) + '\n')
    Path(output.name).replace(work / 'historical_sibling_ties.json')
