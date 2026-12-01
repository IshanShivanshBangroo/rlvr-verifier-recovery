"""CPU-only table replay and opt-in verification of completed research evidence.

This utility never launches training or loads a model. Raw analysis only reads
completed responses and repeats the previously frozen statistical calculation.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import zipfile

ARCHIVE_SHA256 = '346dde1f2c50430cedf75f3d10c40466ffde021aa5d8002deb5c341f5606b393'
ARCHIVE_BYTES = 234806036
RUNTIME_PREFLIGHT_SHA256 = 'a3f347a16c3f58ba3323cac83049163403199d34258515856a5eae693c87483e'
CSV_NAMES = ('counts', 'addition_contrasts', 'subtraction_contrasts', 'per_seed_tests', 'baseline_contrasts', 'recovery', 'incremental_costs')
FIGURES = ('aggregate_addition_trajectory', 'primary_endpoint', 'addition_trajectories', 'time_averaged_deficits', 'operational_recovery_timeline', 'measured_costs')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def load_renderer(root):
    spec = importlib.util.spec_from_file_location('completed_followup_renderer', Path(root) / 'render_followup.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_payload(root):
    root = Path(root)
    manifest = json.loads((root / 'payload_manifest.json').read_text())
    for relative, record in manifest['files'].items():
        path = root / relative
        if path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
            raise ValueError(f'Payload bytes differ: {relative}')
    proof = json.loads((root / 'reproduction/run_proof/REANALYSIS_VERIFIED.json').read_text())
    if proof['status'] != 'raw_reanalysis_byte_identical' or proof['model_calls'] != 0 or proof['training_updates'] != 0:
        raise ValueError('Completed raw reanalysis receipt is invalid')
    for name, expected in proof['files'].items():
        if sha256(root / 'analysis' / name) != expected:
            raise ValueError(f'Table/receipt does not match raw reanalysis proof: {name}')
    frozen = json.loads((root / 'reproduction/run_proof/FREEZE.json').read_text())
    for name in ('analyze_late_repair.py', 'audit_late_repair.py', 'independent_scoring.py', 'protocol.md'):
        if sha256(root / 'frozen_analysis' / name) != frozen['followup_source_hashes'][name]:
            raise ValueError(f'CPU analysis code differs from frozen source: {name}')
    summary = json.loads((root / 'reproduction/run_proof/preflight_summary.json').read_text())
    config_path = root / 'reproduction/run_proof/study_config.json'
    config = json.loads(config_path.read_text())
    if (summary.get('schema') != 'runtime_preflight_publication_summary_v1'
            or summary.get('status') != 'passed'
            or summary.get('responses_identical') is not True
            or summary.get('declared_batch_matches_config') is not True
            or summary.get('configuration_matches_freeze') is not True
            or summary.get('configuration_sha256') != sha256(config_path)
            or summary['configuration_sha256'] != frozen['config_sha256']
            or summary.get('declared_eval_batch') != config['eval_generation_batch_size']
            or summary.get('configured_eval_batch') != config['eval_generation_batch_size']
            or summary.get('batch_sizes_compared') != [16, 64]
            or summary.get('old_question_count') != 64
            or summary.get('matched_response_records') != 64
            or summary.get('mismatched_response_records') != 0
            or summary.get('new_holdout_calls') != 0
            or summary.get('new_policy_updates') != 0
            or summary.get('excluded_raw_record', {}).get('sha256') != RUNTIME_PREFLIGHT_SHA256):
        raise ValueError('Runtime preflight summary or configuration is inconsistent')
    # This validates saved aggregate metadata, not the excluded raw receipt.
    # FREEZE's preflight hash identifies a distinct preparation-time artifact.
    return manifest, proof


def replay(root, out=None, raw_run=None):
    root = Path(root).resolve()
    manifest, proof = verify_payload(root)
    renderer = load_renderer(root)
    state = renderer.load_verified(root / 'analysis', root / 'analysis/independent_audit.json', raw_run)
    out = Path(out) if out is not None else Path(tempfile.mkdtemp(prefix='rlvr_figures_'))
    if out.exists() and any(out.iterdir()):
        raise ValueError('Choose a fresh output directory to preserve earlier outputs')
    out.mkdir(parents=True, exist_ok=True)
    renderer.style()
    for function in ('render_aggregate_trajectory', 'render_endpoint', 'render_trajectories', 'render_deficits', 'render_recovery_timeline', 'render_costs'):
        getattr(renderer, function)(state, out)
    renderer.result_report(state, out)
    # Prove that the bytes consumed by replay were unchanged throughout rendering.
    verify_payload(root)
    receipt = {
        'status': 'replayed_verified_saved_tables',
        'model_calls': 0, 'training_updates': 0, 'new_statistical_resampling': 0,
        'raw_files_reverified_this_invocation': raw_run is not None,
        'prior_raw_reanalysis_completed_utc': proof['completed_utc'],
        'prior_raw_reanalysis_status': proof['status'],
        'input_sha256': state['source_hashes'],
        'reporting_source_sha256': sha256(root / 'render_followup.py'),
        'replay_source_sha256': sha256(__file__),
        'outputs': {p.name: {'bytes': p.stat().st_size, 'sha256': sha256(p)} for p in sorted(out.iterdir()) if p.is_file()},
    }
    (out / 'replay_receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    return state, out, receipt



def replay_diagnostics(root, out=None):
    """Render explicitly post-run descriptive displays; no inferential additions."""
    root = Path(root).resolve()
    verify_payload(root)
    source = json.loads((root / 'diagnostics/diagnostic_export_receipt.json').read_text())
    analysis = json.loads((root / 'analysis/analysis_receipt.json').read_text())
    for relative, expected in analysis['input_sha256_before'].items():
        matches = [value for name, value in source['input_sha256_before'].items() if name.endswith('/' + relative)]
        if matches != [expected]:
            raise ValueError(f'Diagnostic export is not bound to the same completed evidence: {relative}')
    if source['source_script_sha256'] != sha256(root / 'reproduction/export_run_diagnostics.py'):
        raise ValueError('Diagnostic exporter source differs from completed export receipt')
    spec = importlib.util.spec_from_file_location('completed_diagnostic_renderer', root / 'reproduction/render_run_diagnostics.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = Path(out) if out is not None else Path(tempfile.mkdtemp(prefix='rlvr_diagnostic_figures_'))
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a fresh diagnostic figure directory')
    receipt = module.render(root / 'diagnostics', out)
    verify_payload(root)
    return out, receipt


def verify_raw_archive(archive, destination=None):
    archive = Path(archive)
    if archive.stat().st_size != ARCHIVE_BYTES or sha256(archive) != ARCHIVE_SHA256:
        raise ValueError('Archive differs from the exact completed evidence export')
    destination = Path(destination) if destination is not None else Path(tempfile.mkdtemp(prefix='rlvr_evidence_'))
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Extract into a fresh directory')
    destination.mkdir(parents=True, exist_ok=True)
    base = destination.resolve()
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('Evidence archive CRC verification failed')
        for item in z.infolist():
            target = (base / item.filename).resolve()
            if not target.is_relative_to(base) or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError('Unsafe archive member')
        z.extractall(base)
    candidates = [p.parent for p in base.rglob('FREEZE.json') if (p.parent / 'seed_1173/evaluations.jsonl').exists()]
    if len(candidates) != 1:
        raise ValueError('Expected exactly one completed follow-up run in the archive')
    return candidates[0]


def reanalyze_raw(root, run, out=None, source_run=None):
    """Explicit CPU-only replay of frozen analysis; optional independent audit."""
    root, run = Path(root).resolve(), Path(run).resolve()
    _, proof = verify_payload(root)
    renderer = load_renderer(root)
    renderer.load_verified(root / 'analysis', root / 'analysis/independent_audit.json', run)
    out = Path(out) if out is not None else Path(tempfile.mkdtemp(prefix='rlvr_reanalysis_'))
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a fresh reanalysis output directory')
    out.mkdir(parents=True, exist_ok=True)
    code = root / 'frozen_analysis'
    analysis = subprocess.run([sys.executable, str(code / 'analyze_late_repair.py'), '--run', str(run), '--out', str(out)], text=True, capture_output=True)
    (out / 'analysis_stdout.txt').write_text(analysis.stdout)
    if analysis.returncode:
        raise RuntimeError(analysis.stderr)
    expected_names = [n + '.csv' for n in CSV_NAMES] + ['analysis_receipt.json']
    if source_run is not None:
        audit = subprocess.run([sys.executable, str(code / 'audit_late_repair.py'), '--run', str(run), '--source-run', str(Path(source_run).resolve()), '--out', str(out / 'independent_audit.json')], text=True, capture_output=True)
        (out / 'audit_stdout.txt').write_text(audit.stdout)
        if audit.returncode:
            raise RuntimeError(audit.stderr)
        expected_names.append('independent_audit.json')
    matches = {name: sha256(out / name) == proof['files'][name] for name in expected_names}
    if not all(matches.values()):
        raise ValueError(f'Reanalysis differs from completed frozen results: {matches}')
    receipt = {'status': 'byte_identical_reanalysis', 'files': matches, 'independent_audit_repeated': source_run is not None, 'model_calls': 0, 'training_updates': 0}
    (out / 'verification_receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    return out, receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--out', type=Path)
    p.add_argument('--raw-archive', type=Path, help='Optional exact completed archive; hash and CRC checked before extraction')
    p.add_argument('--raw-run', type=Path, help='Optional already-extracted complete follow-up run')
    p.add_argument('--reanalyze', action='store_true', help='Explicit CPU reanalysis of supplied raw run; no training')
    p.add_argument('--source-run', type=Path, help='Original evidence directory, only needed to repeat independent audit')
    args = p.parse_args()
    if args.raw_archive and args.raw_run:
        p.error('Supply either --raw-archive or --raw-run')
    run = verify_raw_archive(args.raw_archive) if args.raw_archive else args.raw_run
    if args.reanalyze and run is None:
        p.error('--reanalyze requires completed raw evidence')
    _, out, receipt = replay(args.root, args.out, run)
    print(json.dumps({'status': receipt['status'], 'figures': str(out), 'raw_files_reverified_this_invocation': run is not None, 'model_calls': 0, 'training_updates': 0}, indent=2))
    if (args.root / 'diagnostics/diagnostic_export_receipt.json').exists():
        diagnostic_out, diagnostic_receipt = replay_diagnostics(args.root)
        print(json.dumps({'diagnostic_figures': str(diagnostic_out), 'analysis_role': diagnostic_receipt['analysis_role']}, indent=2))
    if args.reanalyze:
        out, receipt = reanalyze_raw(args.root, run, source_run=args.source_run)
        print(json.dumps({'reanalysis_output': str(out), **receipt}, indent=2))


if __name__ == '__main__':
    main()
