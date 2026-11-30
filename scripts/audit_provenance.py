#!/usr/bin/env python3
"""Verify frozen source and every final endpoint of a completed trusted run.

Only use checkpoints produced locally by this project: their Python/NumPy RNG
objects require pickle deserialization. A matching hash establishes integrity,
not the safety of a checkpoint obtained from an untrusted third party.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import torch

SOURCE_FILES = {'__init__.py', 'data.py', 'evaluator.py', 'experiment.py', 'model.py', 'training.py'}
BRANCHES = {'clean', 'never_fixed', 'continue', 'rollback', 'random'}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    data = Path(path).read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def tensor_inventory(value):
    """Hash canonical tensor paths, metadata and bytes; reject nonfinite values."""
    hasher = hashlib.sha256()
    counts = {'tensor_count': 0, 'tensor_elements': 0, 'nonzero_elements': 0}
    dtypes = {}

    def visit(item, path):
        if isinstance(item, torch.Tensor):
            if item.layout != torch.strided or item.is_quantized:
                raise ValueError(f'Unsupported sparse/quantized tensor at {path}')
            tensor = item.detach().cpu().contiguous()
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f'Nonfinite saved tensor at {path}')
            counts['tensor_count'] += 1
            counts['tensor_elements'] += tensor.numel()
            counts['nonzero_elements'] += int(torch.count_nonzero(tensor))
            dtype = str(tensor.dtype)
            dtypes[dtype] = dtypes.get(dtype, 0) + 1
            header = json.dumps({'path': path, 'dtype': dtype, 'shape': list(tensor.shape)},
                                sort_keys=True, separators=(',', ':')).encode()
            hasher.update(header + b'\0')
            hasher.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
        elif isinstance(item, dict):
            for key in sorted(item, key=lambda key: (type(key).__name__, str(key))):
                visit(item[key], path + [f'{type(key).__name__}:{key}'])
        elif isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                visit(child, path + [f'index:{index}'])
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f'Nonfinite saved scalar at {path}')

    visit(value, [])
    return {**counts, 'all_finite': True, 'dtype_tensor_counts': dtypes,
            'canonical_tensor_sha256': hasher.hexdigest()}


def audit(run_directory, snapshot_directory):
    run = Path(run_directory).resolve(strict=True)
    snapshot = Path(snapshot_directory).resolve(strict=True)
    manifest, manifest_sha = read_json(run / 'manifest.json')
    config, config_sha = read_json(run / 'config.json')
    if manifest.get('status') != 'completed':
        raise ValueError('Run must have completed before this final provenance audit')
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    if hashlib.sha256(canonical.encode()).hexdigest() != manifest['config_sha256']:
        raise ValueError('Config does not match the manifest identity')
    if set(manifest['source_hashes']) != SOURCE_FILES:
        raise ValueError('Manifest does not identify exactly the six expected scientific source files')
    sources = {}
    for name, expected in sorted(manifest['source_hashes'].items()):
        source = (snapshot / name).resolve(strict=True)
        source.relative_to(snapshot)
        actual = digest(source)
        if actual != expected:
            raise ValueError(f'Frozen source hash mismatch: {name}')
        sources[name] = {'sha256': actual, 'matches_manifest': True, 'size_bytes': source.stat().st_size}
    seeds = config['seeds']
    branches = config.get('branches', sorted(BRANCHES))
    if len(set(seeds)) != len(seeds) or len(set(branches)) != len(branches) or not set(branches) <= BRANCHES:
        raise ValueError('Duplicate seeds/branches or unsupported branch')
    if sorted(manifest['completed_seeds']) != sorted(seeds):
        raise ValueError('Completed seed identities differ from the configured matrix')
    expected_pairs = {(seed, branch) for seed in seeds for branch in branches}
    completed = manifest['completed_branches']
    actual_pairs = [(row['seed'], row['branch']) for row in completed]
    if len(actual_pairs) != len(set(actual_pairs)) or set(actual_pairs) != expected_pairs:
        raise ValueError('Completed branch matrix is missing, duplicated, or contains unexpected endpoints')
    final_step = sum(config[name] for name in ('clean_steps', 'fault_steps', 'recovery_steps'))
    indexes = {}
    index_hashes = {}
    for seed in seeds:
        relative = Path(f'seed_{seed}/checkpoints/index.json')
        indexes[seed], index_hashes[str(relative)] = read_json(run / relative)
    endpoints = []
    for entry in sorted(completed, key=lambda row: (row['seed'], row['branch'])):
        seed, branch = entry['seed'], entry['branch']
        relative = Path(f'seed_{seed}/checkpoints/{branch}/final.pt')
        if entry['final_checkpoint'] != str(relative):
            raise ValueError(f'Unexpected manifest endpoint path: {entry["final_checkpoint"]}')
        path = (run / relative).resolve(strict=True)
        path.relative_to(run)
        sidecar, sidecar_sha = read_json(path.with_suffix('.json'))
        matches = [row for row in indexes[seed] if row['branch'] == branch and row['phase'] == 'final']
        if len(matches) != 1:
            raise ValueError(f'Endpoint does not have exactly one final index entry: {relative}')
        indexed = matches[0]
        before = path.stat()
        checkpoint_sha = digest(path)
        if entry['final_checkpoint_sha256'] != checkpoint_sha:
            raise ValueError(f'Endpoint checkpoint SHA-256 differs from manifest: {relative}')
        for record in (sidecar, indexed):
            if (record['path'] != str(relative) or record['sha256'] != checkpoint_sha
                    or record['size_bytes'] != before.st_size):
                raise ValueError(f'Endpoint path/hash/size differs from sidecar or index: {relative}')
        if indexed['external_step'] != final_step or indexed['optimizer_step'] != entry['final_optimizer_step']:
            raise ValueError(f'Endpoint counters differ between index and manifest: {relative}')
        payload = torch.load(path, map_location='cpu', weights_only=False)
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError(f'Endpoint changed during deserialization: {relative}')
        if payload.get('checkpoint_version') != 1:
            raise ValueError('Unsupported checkpoint version')
        expected_extra = {'seed': seed, 'branch': branch, 'phase': 'final', 'external_step': final_step,
                          'model_id': config['model_id'], 'revision': config['revision']}
        if payload.get('extra') != expected_extra:
            raise ValueError(f'Endpoint extra metadata differs from its expected identity: {relative}')
        if payload['optimizer_step'] != entry['final_optimizer_step']:
            raise ValueError(f'Saved optimizer step differs from manifest: {relative}')
        model_format = payload.get('model_format', 'full')
        if model_format not in {'full', 'compact_lora'}:
            raise ValueError('Unsupported endpoint model format')
        if any(record.get('model_format', 'full') != model_format for record in (sidecar, indexed)):
            raise ValueError(f'Endpoint format differs from sidecar/index: {relative}')
        compact_base = None
        if model_format == 'compact_lora':
            model = payload['model']
            if set(model) != {'identity', 'frozen_sha256', 'trainable_parameters', 'buffers'}:
                raise ValueError('Unreviewed compact model schema')
            identity = model['identity']
            if identity['base_model_id'] != config['model_id'] or identity['base_revision'] != config['revision']:
                raise ValueError('Compact model base identity differs from configuration')
            frozen_sha = model['frozen_sha256']
            if len(frozen_sha) != 64 or any(c not in '0123456789abcdef' for c in frozen_sha):
                raise ValueError('Invalid recorded frozen base digest')
            compact_base = {'model_id': identity['base_model_id'], 'revision': identity['base_revision'],
                            'recorded_frozen_sha256': frozen_sha, 'external_base_rehashed': False}
        model_tensors = tensor_inventory(payload['model'])
        optimizer_tensors = tensor_inventory(payload['optimizer'])
        if model_tensors['tensor_count'] == 0:
            raise ValueError('Endpoint does not contain any saved model tensors')
        if payload['optimizer_step'] > 0 and optimizer_tensors['tensor_count'] == 0:
            raise ValueError('Updated endpoint has no saved optimizer tensors')
        endpoints.append({'seed': seed, 'branch': branch, 'path': str(relative),
                          'checkpoint_sha256': checkpoint_sha, 'size_bytes': before.st_size,
                          'sidecar_sha256': sidecar_sha, 'matches_manifest_index_sidecar': True,
                          'external_step': final_step, 'optimizer_step': payload['optimizer_step'],
                          'data_cursor': payload['data_cursor'], 'model_format': model_format,
                          'compact_base': compact_base, 'model_tensors': model_tensors,
                          'optimizer_tensors': optimizer_tensors})
        del payload
    if digest(run / 'manifest.json') != manifest_sha:
        raise ValueError('Completed manifest changed during audit')
    if any(digest(run / path) != expected for path, expected in index_hashes.items()):
        raise ValueError('Checkpoint index changed during audit')
    return {'audit_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'status': 'pass', 'run_id': run.name, 'run_stage': config['stage'],
            'source_snapshot_name': snapshot.parent.name,
            'source_file_count': len(sources), 'sources': sources,
            'endpoint_count': len(endpoints), 'endpoints': endpoints,
            'input_hashes': {'manifest.json': manifest_sha, 'config.json': config_sha, **index_hashes},
            'audit_script_sha256': digest(Path(__file__)), 'torch_version': torch.__version__,
            'scope': [
                'All six frozen source files match their hashes recorded by the completed run.',
                'Every configured seed/branch has exactly one completed final endpoint.',
                'Endpoint file paths and SHA-256 hashes agree with the manifest, index and sidecar; sizes agree with the index and sidecar.',
                'Saved seed, branch, final phase, external clock, model identity and optimizer step agree with their declared values in configuration, manifest and index.',
                'Every saved model and optimizer tensor is finite; canonical tensor hashes are reported separately from checkpoint file hashes.',
                'Compact checkpoints record frozen base identity and digest; this audit does not load or independently rehash external frozen base weights.',
                'This validates provenance and saved endpoint integrity, not scientific effectiveness or checkpoint replay equality.',
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--snapshot-dir', type=Path, required=True,
                        help='Frozen rlvr_recovery directory containing the six source files')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(args.run_dir.resolve()):
        raise ValueError('Audit output must be outside the immutable raw run')
    if output.exists():
        raise FileExistsError(f'Refusing to replace an existing audit: {output}')
    torch.set_num_threads(1)
    result = audit(args.run_dir, args.snapshot_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + output.name, suffix='.tmp', dir=output.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, output)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    print(json.dumps({key: result[key] for key in ('status', 'run_id', 'source_file_count', 'endpoint_count')}))


if __name__ == '__main__':
    main()
