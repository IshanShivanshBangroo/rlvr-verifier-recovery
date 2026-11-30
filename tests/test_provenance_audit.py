"""Software fixtures for provenance checks, not model experiment evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch

_path = Path(__file__).resolve().parents[1] / 'scripts/audit_provenance.py'
_spec = importlib.util.spec_from_file_location('audit_provenance', _path)
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)


def fixture_run(tmp_path, *, nonfinite=False, wrong_identity=False):
    run = tmp_path / 'run'; run.mkdir()
    snapshot = tmp_path / 'frozen' / 'rlvr_recovery'; snapshot.mkdir(parents=True)
    for name in audit.SOURCE_FILES:
        (snapshot / name).write_text('# software fixture\n')
    config = {'seeds': [1], 'branches': ['clean'], 'clean_steps': 2, 'fault_steps': 12,
              'recovery_steps': 12, 'model_id': 'software/fixture', 'revision': 'a' * 40,
              'stage': 'integration'}
    (run / 'config.json').write_text(json.dumps(config))
    relative = Path('seed_1/checkpoints/clean/final.pt')
    checkpoint = run / relative; checkpoint.parent.mkdir(parents=True)
    tensor = torch.tensor([float('nan') if nonfinite else 1.])
    payload = {'checkpoint_version': 1, 'model_format': 'full', 'model': {'weight': tensor},
               'optimizer': {'state': {0: {'exp_avg': torch.tensor([.2]), 'exp_avg_sq': torch.tensor([.1])}}},
               'optimizer_step': 2, 'data_cursor': 52,
               'extra': {'seed': 2 if wrong_identity else 1, 'branch': 'clean', 'phase': 'final',
                         'external_step': 26, 'model_id': config['model_id'], 'revision': config['revision']}}
    torch.save(payload, checkpoint)
    sidecar = {'path': str(relative), 'sha256': audit.digest(checkpoint),
               'size_bytes': checkpoint.stat().st_size, 'model_format': 'full'}
    checkpoint.with_suffix('.json').write_text(json.dumps(sidecar))
    index = [{**sidecar, 'branch': 'clean', 'phase': 'final', 'external_step': 26, 'optimizer_step': 2}]
    (run / 'seed_1/checkpoints/index.json').write_text(json.dumps(index))
    manifest = {'status': 'completed', 'completed_seeds': [1],
                'config_sha256': hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False,
                                                          separators=(',', ':')).encode()).hexdigest(),
                'source_hashes': {name: audit.digest(snapshot/name) for name in audit.SOURCE_FILES},
                'completed_branches': [{'seed': 1, 'branch': 'clean', 'final_checkpoint': str(relative),
                                        'final_checkpoint_sha256': sidecar['sha256'], 'final_optimizer_step': 2}]}
    (run / 'manifest.json').write_text(json.dumps(manifest))
    return run, snapshot


def test_complete_fixture_provenance_and_finite_tensor_inventory(tmp_path):
    run, snapshot = fixture_run(tmp_path)
    result = audit.audit(run, snapshot)
    assert result['status'] == 'pass'
    assert result['source_file_count'] == 6 and result['endpoint_count'] == 1
    assert result['endpoints'][0]['model_tensors']['tensor_count'] == 1
    assert result['endpoints'][0]['optimizer_tensors']['tensor_count'] == 2


def test_tensor_hash_binds_names_dtype_shape_and_values():
    original = {'weight': torch.tensor([[1., 2.]])}
    before = audit.tensor_inventory(original)['canonical_tensor_sha256']
    variants = [{'renamed': original['weight']}, {'weight': original['weight'].double()},
                {'weight': original['weight'].reshape(-1)}, {'weight': original['weight'] + 1}]
    assert all(audit.tensor_inventory(value)['canonical_tensor_sha256'] != before for value in variants)


@pytest.mark.parametrize('field', ['source', 'checkpoint', 'manifest_path', 'duplicate_endpoint', 'not_completed'])
def test_provenance_rejects_broken_identity_chain_before_deserialization(tmp_path, monkeypatch, field):
    run, snapshot = fixture_run(tmp_path)
    manifest = json.loads((run/'manifest.json').read_text())
    if field == 'source':
        (snapshot/'training.py').write_text('altered\n')
    elif field == 'checkpoint':
        with (run/'seed_1/checkpoints/clean/final.pt').open('ab') as stream:
            stream.write(b'altered')
    elif field == 'manifest_path':
        manifest['completed_branches'][0]['final_checkpoint'] = '../outside.pt'
    elif field == 'duplicate_endpoint':
        manifest['completed_branches'].append(dict(manifest['completed_branches'][0]))
    else:
        manifest['status'] = 'running'
    (run/'manifest.json').write_text(json.dumps(manifest))
    def forbidden(*args, **kwargs):
        pytest.fail('Invalid provenance reached pickle deserialization')
    monkeypatch.setattr(torch, 'load', forbidden)
    with pytest.raises(ValueError):
        audit.audit(run, snapshot)


def test_provenance_rejects_nonfinite_even_with_valid_file_hashes(tmp_path):
    run, snapshot = fixture_run(tmp_path, nonfinite=True)
    with pytest.raises(ValueError, match='Nonfinite saved tensor'):
        audit.audit(run, snapshot)


def test_provenance_rejects_wrong_checkpoint_identity_even_with_valid_hashes(tmp_path):
    run, snapshot = fixture_run(tmp_path, wrong_identity=True)
    with pytest.raises(ValueError, match='extra metadata'):
        audit.audit(run, snapshot)
