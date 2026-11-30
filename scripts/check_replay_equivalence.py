#!/usr/bin/env python3
"""Audit exact rollback replay using trusted local experiment checkpoints.

No model loading, generation, or training is performed. Checkpoints contain
Python/NumPy RNG objects and use pickle; only use this on this project's own
trusted runs. Recorded hashes establish integrity, not trust in a third party.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def exact_comparison(left: Any, right: Any) -> dict[str, Any]:
    """Compare all leaves, including tensor/array dtype, shape, and exact values."""
    counts: Counter = Counter()
    differences = []
    difference_count = 0

    def differ(path, reason):
        nonlocal difference_count
        difference_count += 1
        if len(differences) < 50:
            differences.append({'path': path, 'reason': reason})

    def visit(a, b, path):
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            counts['tensor_leaves'] += 1
            if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
                differ(path, 'tensor/type mismatch')
            elif a.dtype != b.dtype or a.shape != b.shape or a.layout != b.layout:
                differ(path, 'tensor dtype/shape/layout mismatch')
            else:
                counts['tensor_elements'] += a.numel()
                if not torch.equal(a, b):
                    differ(path, 'tensor values differ')
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            counts['array_leaves'] += 1
            if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
                differ(path, 'array/type mismatch')
            elif a.dtype != b.dtype or a.shape != b.shape:
                differ(path, 'array dtype/shape mismatch')
            elif not np.array_equal(a, b):
                differ(path, 'array values differ')
        elif isinstance(a, dict) and isinstance(b, dict):
            if set(a) != set(b):
                differ(path, 'mapping keys differ')
            for key in sorted(set(a) & set(b), key=str):
                visit(a[key], b[key], f'{path}.{key}')
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if type(a) is not type(b) or len(a) != len(b):
                differ(path, 'sequence type/length mismatch')
            for index, (av, bv) in enumerate(zip(a, b)):
                visit(av, bv, f'{path}[{index}]')
        else:
            counts['scalar_leaves'] += 1
            if type(a) is not type(b) or a != b:
                differ(path, 'scalar type/value mismatch')

    visit(left, right, '$')
    return {'equal': difference_count == 0, 'difference_count': difference_count,
            'first_differences': differences, 'compared': dict(counts)}


def _recorded_path_matches(recorded, relative):
    # Early runs recorded a repository-relative prefix. Accept the exact suffix
    # but never open a path supplied by checkpoint metadata.
    path = Path(recorded)
    return ('..' not in path.parts and len(path.parts) >= len(relative.parts)
            and path.parts[-len(relative.parts):] == relative.parts)


def verified_checkpoint(run, relative, index, branch, external_step, config, seed):
    path = (run / relative).resolve(strict=True)
    path.relative_to(run)  # Refuse paths/symlinks escaping the trusted run.
    sidecar_path = path.with_suffix('.json')
    sidecar = json.loads(sidecar_path.read_text())
    matches = [item for item in index if item['branch'] == branch
               and item['external_step'] == external_step
               and _recorded_path_matches(item['path'], relative)]
    if len(matches) != 1:
        raise ValueError(f'Expected one indexed checkpoint: {relative}')
    entry = matches[0]
    if not _recorded_path_matches(sidecar['path'], relative):
        raise ValueError(f'Checkpoint sidecar path differs: {relative}')
    before = path.stat()
    actual_hash = sha256_file(path)
    if any(item['sha256'] != actual_hash or item['size_bytes'] != before.st_size
           for item in (entry, sidecar)):
        raise ValueError(f'Checkpoint hash/size differs from sidecar or index: {relative}')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f'Checkpoint changed during inspection: {relative}')
    required = {'checkpoint_version', 'model', 'optimizer', 'scheduler', 'rng',
                'data_cursor', 'optimizer_step', 'extra'}
    if not required <= payload.keys() or payload['checkpoint_version'] != 1:
        raise ValueError(f'Unsupported checkpoint schema: {relative}')
    unknown = set(payload) - required - {'model_format'}
    if unknown:
        raise ValueError(f'Unreviewed checkpoint fields: {sorted(unknown)}')
    model_format = payload.get('model_format', 'full')
    if model_format not in {'full', 'compact_lora'}:
        raise ValueError(f'Unsupported model format: {model_format}')
    for item in (entry, sidecar):
        if item.get('model_format', 'full') != model_format:
            raise ValueError(f'Checkpoint model format disagrees with its record: {relative}')
    expected_extra = {'seed': seed, 'branch': branch, 'external_step': external_step,
                      'model_id': config['model_id'], 'revision': config['revision']}
    if any(payload['extra'].get(key) != value for key, value in expected_extra.items()):
        raise ValueError(f'Checkpoint seed/model/branch/step identity differs: {relative}')
    if payload['extra'].get('phase') != entry['phase']:
        raise ValueError(f'Checkpoint phase disagrees with its index: {relative}')
    if payload['optimizer_step'] != entry['optimizer_step']:
        raise ValueError(f'Checkpoint optimizer step disagrees with its index: {relative}')
    if model_format == 'compact_lora':
        state = payload['model']
        if set(state) != {'identity', 'frozen_sha256', 'trainable_parameters', 'buffers'}:
            raise ValueError('Unreviewed compact model schema')
        identity = state['identity']
        if identity['base_model_id'] != config['model_id'] or identity['base_revision'] != config['revision']:
            raise ValueError('Compact base identity differs from run configuration')
        if len(state['frozen_sha256']) != 64 or any(c not in '0123456789abcdef' for c in state['frozen_sha256']):
            raise ValueError('Invalid compact frozen-state digest')
    return payload, {'path': str(relative), 'sha256': actual_hash,
                     'size_bytes': before.st_size, 'model_format': model_format,
                     'sidecar_sha256': sha256_file(sidecar_path),
                     'external_metadata': payload['extra']}


def audit_replay(run_directory: Path, seed: int) -> dict[str, Any]:
    run = run_directory.resolve(strict=True)
    config = json.loads((run / 'config.json').read_text())
    manifest = json.loads((run / 'manifest.json').read_text())
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    if hashlib.sha256(canonical.encode()).hexdigest() != manifest['config_sha256']:
        raise ValueError('Run config differs from its manifest hash')
    if seed not in config['seeds']:
        raise ValueError('Seed is not part of this run')
    clean_steps, fault_steps, replay_steps = (config[name] for name in
                                             ('clean_steps', 'fault_steps', 'recovery_steps'))
    if replay_steps <= 0:
        raise ValueError('Replay comparison requires at least one recovery round')
    clean_target, rollback_target = clean_steps + replay_steps, clean_steps + fault_steps + replay_steps
    seed_dir = Path(f'seed_{seed}')
    checkpoints = seed_dir / 'checkpoints'
    index_path = run / checkpoints / 'index.json'
    index = json.loads(index_path.read_text())
    clean_name = 'final.pt' if clean_target == rollback_target else f'round_{clean_target:06d}.pt'
    clean, clean_record = verified_checkpoint(run, checkpoints / 'clean' / clean_name,
                                             index, 'clean', clean_target, config, seed)
    rollback, rollback_record = verified_checkpoint(run, checkpoints / 'rollback' / 'final.pt',
                                                   index, 'rollback', rollback_target, config, seed)
    pre, pre_record = verified_checkpoint(run, checkpoints / 'pre_fault.pt',
                                         index, 'shared_clean', clean_steps, config, seed)
    lineages = {}
    for branch, external_start in [('clean', clean_steps), ('rollback', clean_steps + fault_steps)]:
        path = run / seed_dir / f'{branch}_lineage.json'
        lineage = json.loads(path.read_text())
        if (lineage['source_sha256'] != pre_record['sha256']
                or not _recorded_path_matches(lineage['source_checkpoint'], checkpoints / 'pre_fault.pt')
                or lineage['restored_data_cursor'] != pre['data_cursor']
                or lineage['restored_optimizer_step'] != pre['optimizer_step']
                or lineage['data_policy'] != 'full_state_replay'
                or lineage['external_start'] != external_start
                or lineage['post_discovery_budget_rounds'] != replay_steps):
            raise ValueError(f'{branch} lineage does not establish replay from the common pre-fault state')
        lineages[branch] = {'path': str(path.relative_to(run)), 'sha256': sha256_file(path),
                            'source_checkpoint_sha256': lineage['source_sha256']}
    expected_cursor = pre['data_cursor'] + replay_steps * config.get('prompts_per_step', 2)
    if clean['data_cursor'] != expected_cursor or rollback['data_cursor'] != expected_cursor:
        raise ValueError('Replay checkpoint cursor differs from the intended number of training prompts')
    components = {key: exact_comparison(clean.get(key, 'full'), rollback.get(key, 'full'))
                  for key in ('checkpoint_version', 'model_format', 'model', 'optimizer',
                              'scheduler', 'rng', 'data_cursor', 'optimizer_step')}
    # Extra metadata is not training state. Validate identities above but do not
    # demand equal branch, phase, or external budget clock after rollback.
    equal = all(item['equal'] for item in components.values())
    updates_after_prefix = rollback['optimizer_step'] - pre['optimizer_step']
    limitations = [
        'This checks saved core-state equality at one matched replay length, not every intermediate transition.',
        'This is evidence about replay implementation, not capability recovery or equal total compute.',
        'External branch/phase/budget metadata is intentionally excluded from state equality and reported separately.',
    ]
    if rollback_record['model_format'] == 'compact_lora':
        limitations.append('Frozen base weights are not loaded here: their recorded identity and SHA-256 must match exactly; all saved adapter tensors and buffers are compared.')
    if updates_after_prefix == 0:
        limitations.append('No optimizer updates occurred during this replay segment; it does not exercise replay of nonzero Adam state.')
    return {
        'audit_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'audit_type': 'exact_saved_training_state_replay',
        'status': 'pass' if equal else 'fail', 'core_state_equal': equal,
        'run_id': run.name, 'run_stage': config['stage'], 'seed': seed,
        'model_id': config['model_id'], 'revision': config['revision'],
        'clean_external_step': clean_target, 'rollback_external_step': rollback_target,
        'external_clock_difference': fault_steps, 'replayed_rounds_after_prefix': replay_steps,
        'data_cursor': rollback['data_cursor'], 'optimizer_step': rollback['optimizer_step'],
        'optimizer_updates_after_prefix': updates_after_prefix,
        'nonempty_optimizer_state': bool(rollback['optimizer']['state']),
        'components': components, 'checkpoints': {'clean': clean_record, 'rollback': rollback_record,
                                                'pre_fault': pre_record},
        'lineages': lineages, 'excluded_top_level_fields': ['extra'],
        'input_hashes': {name: sha256_file(run / name) for name in ('config.json', 'manifest.json')},
        'checkpoint_index_sha256_at_audit': sha256_file(index_path),
        'audit_script_sha256': sha256_file(Path(__file__)),
        'comparison_environment': {'torch': torch.__version__, 'numpy': np.__version__,
                                   'tensor_comparison': 'torch.equal with dtype/shape/layout checks',
                                   'array_comparison': 'numpy.array_equal with dtype/shape checks'},
        'limitations': limitations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True, help='Trusted local experiment run directory')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New audit JSON outside the immutable run directory')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(args.run_dir.resolve()):
        raise ValueError('Audit output must be outside the immutable run directory')
    if output.exists():
        raise FileExistsError(f'Refusing to replace existing audit: {output}')
    torch.set_num_threads(1)
    report = audit_replay(args.run_dir, args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + output.name, suffix='.tmp', dir=output.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(json.dumps({key: report[key] for key in ('status', 'run_id', 'seed', 'core_state_equal',
                                                  'optimizer_updates_after_prefix')}))
    raise SystemExit(0 if report['core_state_equal'] else 1)


if __name__ == '__main__':
    main()
