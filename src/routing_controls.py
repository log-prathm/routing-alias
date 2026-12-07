"""Center-update interventions; stochastic selection uses a dedicated generator."""
import torch


def select_center_updates(idx, weights, mode, generator=None):
    """Return selected entries and EMA multiplier. Decoder routes are untouched.

    all_rate uses alpha/M: a nominal rate control, not exact matched exposures.
    random_one selects uniformly among Top-M independently for each token.
    """
    if mode in ('all', 'all_rate'):
        return idx, weights, 1.0 if mode == 'all' else 1.0 / idx.shape[1]
    if mode == 'winner':
        return idx[:, :1], weights[:, :1], 1.0
    if mode == 'random_one':
        if generator is None:
            raise ValueError('random_one requires an isolated RNG generator')
        selected = torch.randint(idx.shape[1], (len(idx), 1),
                                 generator=generator, device=idx.device)
        return idx.gather(1, selected), weights.gather(1, selected), 1.0
    raise ValueError(f'Unsupported center update: {mode}')
