"""Run the separately qualified 1.5B study, preserving every phase in private storage."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def execute(args):
    private = args.private_root.resolve()
    local = args.local_root.resolve()
    for path in (private, local):
        require(not (path == REPO or REPO in path.parents), 'Evidence must stay outside the public source checkout')
    require(not (private == local or private in local.parents or local in private.parents), 'Local work and private persistence must be separate')
    require(0 < args.source_hours <= 6 and 0 < args.repair_hours <= 6, 'Each execution phase must have a positive limit of at most six hours')
    private.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (local / '.pipeline.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logs = private / 'logs'
    logs.mkdir(exist_ok=True)
    state = {'status': 'running', 'model_id': 'Qwen/Qwen2.5-1.5B-Instruct',
             'started_utc': datetime.now(timezone.utc).isoformat(),
             'source_hours_per_launch': args.source_hours, 'repair_hours_per_launch': args.repair_hours,
             'qualification': str(args.qualification.resolve()), 'steps': []}

    def save(status=None, phase=None, **details):
        if status is not None:
            state['status'] = status
        if phase is not None:
            state['phase'] = phase
        state.update(details)
        state['checked_utc'] = datetime.now(timezone.utc).isoformat()
        temporary = private / 'pipeline_status.json.tmp'
        with temporary.open('w') as stream:
            json.dump(state, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, private / 'pipeline_status.json')

    def step(label, command, cwd=None):
        log = logs / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + label + '_' + uuid.uuid4().hex[:8] + '.log')
        save(phase=label, active_log=str(log))
        with log.open('xb') as stream:
            result = subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                                    env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'})
        state['steps'].append({'phase': label, 'returncode': result.returncode,
                               'log': str(log), 'log_sha256': sha(log)})
        save()
        require(result.returncode == 0, 'Phase failed; private evidence retained: ' + label + '; ' + str(log))
        return log

    python = [sys.executable, '-B', '-u']
    design = private / 'design'
    source_prepared = private / 'source_prepared'
    source_work = local / 'source_work'
    source_backup = private / 'source_backups'
    repair_prepared = private / 'repair_prepared'
    repair_work = local / 'repair_work'
    repair_backup = private / 'repair_backups'
    try:
        save(phase='verify_initial_qualification')
        q = read(args.qualification / 'manifest.json')
        require(q.get('status') == 'completed' and q.get('passed') is True, 'Initial 1.5B qualification has not passed')
        # The source preparation performs the full configuration, raw-score, state and hash validation.
        if not design.exists():
            step('freeze_design', python + [str(HERE / 'repair/prepare_component_repair.py'), 'design',
                 '--original-source-run', str(args.original_source_run), '--reference-prepared', str(args.reference_prepared),
                 '--core', str(REPO), '--out', str(design)])
        else:
            require(sha(design / 'source_bundle/prepare_component_repair.py') == sha(HERE / 'repair/prepare_component_repair.py'),
                    'Use the original pinned pipeline checkout when resuming an existing design')
            step('verify_design', python + ['-c', 'from prepare_component_repair import verify_design; import sys; verify_design(sys.argv[1])', str(design)],
                 cwd=design / 'source_bundle')
        if not source_prepared.exists():
            step('prepare_sources', python + [str(HERE / 'source_collection/source_collection.py'), 'prepare',
                 '--splits', str(args.original_source_run / 'splits.json'),
                 '--holdout', str(args.reference_prepared / 'holdout.json'),
                 '--qualification', str(args.qualification), '--protocol', str(HERE / 'protocol.md'),
                 '--repair-design', str(design), '--out', str(source_prepared)])
        else:
            step('verify_source_preparation', python + [str(source_prepared / 'source_collection.py'), 'check', '--prepared', str(source_prepared)])
        source_command = python + [str(source_prepared / 'launch_source.py'), '--prepared', str(source_prepared),
                                  '--work-root', str(source_work), '--backup-root', str(source_backup),
                                  '--max-hours', str(args.source_hours), '--backup-seconds', '60']
        if not list((source_work / 'runs').glob('*/config.json')) and (source_backup / 'LATEST.json').exists():
            source_command.append('--restore-latest')
        source_log = step('collect_and_audit_sources', source_command)
        source_status = read(source_log)
        if source_status.get('status') == 'paused_at_walltime_with_committed_backup':
            save('paused', source_phase_status=source_status, continuation='Rerun this exact pinned pipeline command to resume the same cohort.')
            return state
        require(source_status.get('status') == 'passed', 'Source collection is not complete and independently audited')
        source_run = Path(source_status['run'])
        save(source_run=str(source_run), design_freeze_sha256=sha(design / 'FREEZE.json'),
             source_freeze_sha256=sha(source_prepared / 'FREEZE.json'))
        if not repair_prepared.exists():
            step('bind_source_identities', python + [str(design / 'source_bundle/prepare_component_repair.py'), 'bind-sources',
                 '--source-run', str(source_run), '--design', str(design), '--out', str(repair_prepared)])
        repair_entry = repair_prepared / 'source_bundle/launch_colab.py'
        common = ['--prepared', str(repair_prepared), '--source-run', str(source_run),
                  '--work-root', str(repair_work), '--backup-root', str(repair_backup)]
        if not (repair_work / 'run').exists() and (repair_backup / 'snapshots/LATEST.json').exists():
            step('restore_repair', python + [str(repair_entry), 'restore', *common])
        step('qualify_source_states', python + [str(repair_entry), 'qualify', *common])
        step('repair_audit_and_analyze', python + [str(repair_entry), 'run', *common, '--max-hours', str(args.repair_hours)])
        repair_status = read(repair_work / 'launcher_status.json')
        if repair_status.get('status') == 'paused':
            save('paused', repair_phase_status=repair_status, continuation='Rerun this exact pinned pipeline command to resume the same cohort.')
            return state
        require(repair_status.get('status') == 'completed_audited_analyzed', 'Repair completion gate did not pass')
        audit = read(repair_work / 'run/independent_audit.json')
        analysis = read(repair_work / 'run/analysis/analysis_receipt.json')
        require(audit.get('status') == 'passed' and audit.get('error_count') == 0, 'Final repair audit failed')
        require(analysis.get('status') == 'complete_recorded_score_analysis', 'Final repair analysis incomplete')
        require(analysis['independent_raw_scoring_audit']['sha256'] == sha(repair_work / 'run/independent_audit.json'),
                'Final analysis does not bind the final audit')
        save('completed_audited_analyzed', phase='complete', repair_run=str(repair_work / 'run'),
             repair_freeze_sha256=sha(repair_prepared / 'FREEZE.json'),
             final_snapshot=repair_status['snapshot'],
             analysis_receipt_sha256=sha(repair_work / 'run/analysis/analysis_receipt.json'))
        return state
    except BaseException as error:
        save('failed', error=repr(error), continuation='Preserve this attempt and resolve the recorded failure before any retry.')
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('qualification', 'original-source-run', 'reference-prepared', 'private-root', 'local-root'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--source-hours', type=float, default=5.5)
    parser.add_argument('--repair-hours', type=float, default=6)
    result = execute(parser.parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))
