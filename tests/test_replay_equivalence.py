"""Software checks for the saved-state audit; these are not experiment results."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

_path = Path(__file__).resolve().parents[1] / 'scripts/check_replay_equivalence.py'
_spec = importlib.util.spec_from_file_location('check_replay_equivalence', _path)
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)


def state_fixture():
    return {'model': {'weight': torch.tensor([[1., 2.]])},
            'optimizer': {'state': {0: {'exp_avg': torch.tensor([.25, .5])}}},
            'scheduler': {'last_epoch': 2},
            'rng': {'numpy': ('MT19937', np.array([2, 8], dtype=np.uint32), 2, 0, 0.),
                    'torch': torch.tensor([5, 6], dtype=torch.uint8)},
            'data_cursor': 8}


def test_exact_comparison_matches_nested_training_state():
    state = state_fixture()
    result = audit.exact_comparison(state, deepcopy(state))
    assert result['equal'] and result['difference_count'] == 0
    assert result['compared']['tensor_leaves'] == 3
    assert result['compared']['array_leaves'] == 1


@pytest.mark.parametrize('mutation', [
    'model_values', 'model_dtype', 'model_shape', 'optimizer_values',
    'scheduler', 'numpy_rng', 'numpy_dtype', 'torch_rng', 'cursor', 'missing_key',
])
def test_exact_comparison_detects_core_training_state_differences(mutation):
    left = state_fixture()
    right = deepcopy(left)
    if mutation == 'model_values':
        right['model']['weight'][0, 0] += 1
    elif mutation == 'model_dtype':
        right['model']['weight'] = right['model']['weight'].double()
    elif mutation == 'model_shape':
        right['model']['weight'] = right['model']['weight'].reshape(-1)
    elif mutation == 'optimizer_values':
        right['optimizer']['state'][0]['exp_avg'][0] += .01
    elif mutation == 'scheduler':
        right['scheduler']['last_epoch'] += 1
    elif mutation == 'numpy_rng':
        right['rng']['numpy'][1][0] += 1
    elif mutation == 'numpy_dtype':
        values = list(right['rng']['numpy'])
        values[1] = values[1].astype(np.int64)
        right['rng']['numpy'] = tuple(values)
    elif mutation == 'torch_rng':
        right['rng']['torch'][0] += 1
    elif mutation == 'cursor':
        right['data_cursor'] += 2
    else:
        del right['optimizer']['state']
    result = audit.exact_comparison(left, right)
    assert not result['equal'] and result['difference_count'] == 1
    assert result['first_differences']


def test_path_identity_accepts_legacy_prefix_but_refuses_traversal():
    relative = Path('seed_1/checkpoints/clean/round_000014.pt')
    assert audit._recorded_path_matches(str(relative), relative)
    assert audit._recorded_path_matches('repo/results/run/' + str(relative), relative)
    assert not audit._recorded_path_matches('../' + str(relative), relative)
    assert not audit._recorded_path_matches('seed_2/checkpoints/clean/round_000014.pt', relative)


def test_checkpoint_corruption_rejected_before_pickle_load(tmp_path, monkeypatch):
    relative = Path('seed_1/checkpoints/clean/round_000014.pt')
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(b'corrupt checkpoint must never reach pickle')
    entry = {'path': str(relative), 'branch': 'clean', 'external_step': 14,
             'sha256': '0' * 64, 'size_bytes': path.stat().st_size}
    path.with_suffix('.json').write_text(json.dumps(entry))
    def forbidden_load(*args, **kwargs):
        pytest.fail('A corrupt checkpoint was passed to pickle deserialization')
    monkeypatch.setattr(torch, 'load', forbidden_load)
    with pytest.raises(ValueError, match='hash/size'):
        audit.verified_checkpoint(tmp_path, relative, [entry], 'clean', 14, {}, 1)
