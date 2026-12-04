"""Run frozen source collection with private, verified committed-state backups."""
from __future__ import annotations
import argparse, fcntl, importlib.util, json, os, shutil, signal, subprocess, sys, time, uuid
from pathlib import Path
from source_collection import check, finalize_identity, private_path, read, safe_child, sha, write


def require(value, message):
    if not value: raise ValueError(message)


def separate(*paths):
    for i, path in enumerate(paths):
        for other in paths[i+1:]:
            require(path != other and path not in other.parents and other not in path.parents,
                    'Prepared input, working output and private backup directories must be separate')


def inventory(directory):
    result = {}
    for p in sorted(Path(directory).rglob('*')):
        require(not p.is_symlink(), 'Backup evidence must not contain symbolic links')
        if p.is_file() and p.name not in {'.run.lock', 'BACKUP_COMPLETE.json'}:
            result[str(p.relative_to(directory))] = {'sha256': sha(p), 'bytes': p.stat().st_size}
    return result


def verify_backup(directory, checked):
    directory = Path(directory).resolve(); receipt = read(directory / 'BACKUP_COMPLETE.json')
    require(receipt.get('status') == 'verified_private_source_backup', 'Unverified backup')
    require(receipt.get('prepared_freeze_sha256') == checked['freeze_sha256'], 'Backup belongs to a different source preparation')
    require(receipt.get('kind') in {'committed', 'completed'}, 'Unknown backup kind')
    require(read(directory / 'config.json') == checked['config'], 'Backup configuration differs')
    for name, info in receipt['files'].items():
        path = safe_child(directory, name)
        require(path.stat().st_size == info['bytes'] and sha(path) == info['sha256'], 'Stale/corrupted backup: ' + name)
    require(inventory(directory) == receipt['files'], 'Backup inventory differs')
    if receipt['kind'] == 'committed':
        snapshot = read(directory / 'SNAPSHOT_COMPLETE.json'); resume = read(directory / 'resume.json')
        require(snapshot['status'] == 'verified_committed_snapshot'
                and snapshot['captured_resume_sha256'] == sha(directory / 'resume.json')
                and snapshot['captured_sequence'] == resume['sequence'] == receipt['sequence'], 'Committed backup cursor differs')
        for name, info in snapshot['files'].items():
            require(receipt['files'].get(name) == info, 'Snapshot evidence is not in verified backup')
    else:
        require(read(directory / 'manifest.json')['status'] == 'completed'
                and read(directory / 'source_collection_audit.json')['status'] == 'passed', 'Completed backup lacks its independent audit')
    return receipt


def latest_backup(backup_root, checked):
    pointer = read(Path(backup_root) / 'LATEST.json')
    directory = safe_child(backup_root, pointer['directory'])
    require(sha(directory / 'BACKUP_COMPLETE.json') == pointer['receipt_sha256'], 'Stale/corrupted latest-backup pointer')
    return directory, verify_backup(directory, checked)


def backup_run(prepared, run, backup_root, checked, completed=False):
    run, backup_root = Path(run), Path(backup_root)
    sequence = read(run / 'resume.json')['sequence']
    target = backup_root / f'{"complete" if completed else "commit"}_{sequence:06d}_{uuid.uuid4().hex[:12]}'
    if completed:
        # Child is stopped and the independent audit has passed before a final copy.
        shutil.copytree(run, target, ignore=shutil.ignore_patterns('.run.lock'))
    else:
        spec = importlib.util.spec_from_file_location('frozen_source_snapshot', Path(prepared) / 'snapshot_committed_run.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        snapshot = module.snapshot(run, target); sequence = snapshot['captured_sequence']
    receipt = {'status': 'verified_private_source_backup', 'kind': 'completed' if completed else 'committed',
               'prepared_freeze_sha256': checked['freeze_sha256'], 'sequence': sequence,
               'source_run_name': run.name, 'files': inventory(target)}
    write(target / 'BACKUP_COMPLETE.json', receipt)
    verify_backup(target, checked)
    write(backup_root / 'LATEST.json', {'directory': target.name, 'receipt_sha256': sha(target / 'BACKUP_COMPLETE.json')})
    # Read-back validates the published private backup pointer as well as file data.
    latest_backup(backup_root, checked)
    # Retain two verified committed backups, plus complete and failed evidence.
    # Never remove an unverified directory or a backup for another preparation.
    committed = []
    for p in backup_root.glob('commit_*'):
        try:
            old = verify_backup(p, checked)
            if old['kind'] == 'committed': committed.append((old['sequence'], p))
        except (OSError, ValueError, KeyError): continue
    for _, p in sorted(committed, key=lambda item: (item[0], item[1].name))[:-2]:
        if p != target: shutil.rmtree(p)
    return receipt


def preserve_failure(run, work_root, backup_root, checked, error):
    """Retain stopped-attempt evidence separately. It must never become LATEST."""
    target = Path(backup_root) / ('failed_evidence_' + uuid.uuid4().hex[:12]); target.mkdir()
    if run is not None and Path(run).exists():
        shutil.copytree(run, target / 'stopped_run', ignore=shutil.ignore_patterns('.run.lock'))
    for path in Path(work_root).iterdir():
        if path.is_file() and path.suffix in {'.log', '.json'}:
            shutil.copyfile(path, target / path.name)
    files = inventory(target)
    for name, info in files.items():
        path = safe_child(target, name)
        require(sha(path) == info['sha256'] and path.stat().st_size == info['bytes'], 'Failure evidence read-back differs')
    write(target / 'FAILURE_EVIDENCE.json', {'status': 'preserved_stopped_attempt_not_resumable',
          'prepared_freeze_sha256': checked['freeze_sha256'], 'error': str(error), 'files': files,
          'resume_instruction': 'Use only the independently verified LATEST committed backup.'})
    return target


def restore(backup_root, work_root, checked):
    source, receipt = latest_backup(backup_root, checked)
    destination = Path(work_root) / 'runs' / ('restored-' + uuid.uuid4().hex[:12])
    destination.mkdir(parents=True, exist_ok=False)
    for name, info in receipt['files'].items():
        if name == 'SNAPSHOT_COMPLETE.json': continue
        target = safe_child(destination, name); target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(safe_child(source, name), target)
        require(sha(target) == info['sha256'] and target.stat().st_size == info['bytes'], 'Restore read-back failed: ' + name)
    return destination


def find_run(work_root, checked):
    root = Path(work_root) / 'runs'
    candidates = list(root.iterdir()) if root.exists() else []
    require(len(candidates) <= 1 and all(p.is_dir() for p in candidates),
            'Working directory must contain at most one source run; preserve previous attempts separately')
    if not candidates: return None
    run = candidates[0]
    require(read(run / 'config.json') == checked['config'], 'Existing run belongs to a different source preparation')
    return run


def launch(prepared, work_root, backup_root, max_hours=5.5, backup_seconds=60, restore_latest=False):
    os.umask(0o077)
    prepared = private_path(prepared); work_root = private_path(work_root); backup_root = private_path(backup_root)
    separate(prepared, work_root, backup_root)
    checked = check(prepared)
    require(sha(__file__) == read(prepared / 'FREEZE.json')['files']['launch_source.py'], 'Active launcher differs from frozen source')
    require(max_hours > 0 and backup_seconds >= 5, 'Positive wall-time cap and backup interval of at least5 seconds required')
    work_root.mkdir(parents=True, exist_ok=True); backup_root.mkdir(parents=True, exist_ok=True)
    with (work_root / '.source_launcher.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another source launcher owns this working directory') from None
        run = find_run(work_root, checked)
        if restore_latest:
            require(run is None, 'Restore requires an empty working runs directory')
            run = restore(backup_root, work_root, checked)
        elif run is None and (backup_root / 'LATEST.json').exists():
            raise ValueError('A private backup already exists. Use --restore-latest with an empty working directory; do not start fresh histories again')
        elif (backup_root / 'LATEST.json').exists():
            _, receipt = latest_backup(backup_root, checked)
            require((run / 'resume.json').is_file() and read(run / 'resume.json')['sequence'] >= receipt['sequence'],
                    'Local run is older than its private backup; use an empty work directory and --restore-latest')
            if read(run / 'resume.json')['sequence'] == receipt['sequence']:
                require(sha(run / 'resume.json') == receipt['files']['resume.json']['sha256'], 'Same-sequence local checkpoint differs from backup')
        if run is not None and read(run / 'manifest.json')['status'] == 'completed':
            from audit_source import audit
            try:
                finalize_identity(prepared, run)
                result = audit(prepared, run); backup_run(prepared, run, backup_root, checked, completed=True)
            except BaseException as error:
                preserve_failure(run, work_root, backup_root, checked, error)
                raise
            return {'status': result['status'], 'run': str(run), 'resumed_model_calls': 0}
        if run is not None:
            require((run / 'resume.json').is_file(), 'Existing failed attempt has no committed checkpoint; retain it and review the failure before a new attempt')
        command = [sys.executable, '-u', str(prepared / 'source_collection.py'), 'run', '--prepared', str(prepared), '--work-root', str(work_root)]
        if run is not None: command += ['--resume', str(run)]
        log_path = work_root / ('launcher_' + uuid.uuid4().hex[:12] + '.log')
        started = time.monotonic(); last_backup = 0.0; last_sequence = -1; snapshot_errors = []; stopped = False
        with log_path.open('xb') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while child.poll() is None:
                    # The child creates its run before loading a model. Wait until its config exists.
                    if run is None:
                        candidates = list((work_root / 'runs').glob('*/config.json'))
                        require(len(candidates) <= 1, 'Unexpected concurrent source runs')
                        if candidates: run = find_run(work_root, checked)
                    now = time.monotonic()
                    if run is not None and (run / 'resume.json').is_file() and now-last_backup >= backup_seconds:
                        sequence = read(run / 'resume.json')['sequence']
                        if sequence > last_sequence:
                            try:
                                receipt = backup_run(prepared, run, backup_root, checked)
                                last_sequence = receipt['sequence']; snapshot_errors.clear()
                            except (OSError, ValueError, KeyError) as error:
                                # An alternating live checkpoint may advance during a copy. Retain the
                                # incomplete snapshot and try the next committed state; never advertise it.
                                snapshot_errors.append(str(error))
                                write(work_root / 'backup_warning.json', {'errors': snapshot_errors, 'last_verified_sequence': last_sequence})
                                if len(snapshot_errors) >= 3: raise RuntimeError('Three consecutive private backup failures; stopping the source worker') from error
                        last_backup = now
                    if now-started >= max_hours*3600:
                        os.killpg(child.pid, signal.SIGINT); stopped = True; break
                    time.sleep(2)
            except BaseException as error:
                if child.poll() is None: os.killpg(child.pid, signal.SIGINT)
                child.wait()
                try:
                    if run is not None and (run / 'resume.json').is_file(): backup_run(prepared, run, backup_root, checked)
                finally: preserve_failure(run, work_root, backup_root, checked, error)
                raise
            code = child.wait()
        if run is None:
            preserve_failure(run, work_root, backup_root, checked, 'Worker produced no run')
            raise RuntimeError('Source worker produced no run; inspect ' + str(log_path))
        if code != 0:
            committed = (run / 'resume.json').is_file()
            try:
                if committed: backup_run(prepared, run, backup_root, checked)
            finally: preserve_failure(run, work_root, backup_root, checked, f'Worker returncode {code}; walltime_stop={stopped}')
            status = 'paused_at_walltime_with_committed_backup' if stopped and committed else 'failed_with_evidence_preserved'
            result = {'status': status, 'returncode': code, 'run': str(run), 'log': str(log_path), 'promotable': False}
            write(work_root / 'launch_status.json', result)
            if not stopped or not committed: raise RuntimeError('Source worker failed before a resumable pause; inspect ' + str(log_path))
            return result
        from audit_source import audit
        try:
            result = audit(prepared, run)
            backup_run(prepared, run, backup_root, checked, completed=True)
        except BaseException as error:
            preserve_failure(run, work_root, backup_root, checked, error)
            raise
        status = {'status': result['status'], 'run': str(run), 'log': str(log_path), 'private_backup': str(backup_root)}
        write(work_root / 'launch_status.json', status)
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'work-root', 'backup-root'): parser.add_argument('--'+name, required=True)
    parser.add_argument('--max-hours', type=float, default=5.5)
    parser.add_argument('--backup-seconds', type=float, default=60)
    parser.add_argument('--restore-latest', action='store_true')
    args = parser.parse_args()
    print(json.dumps(launch(args.prepared, args.work_root, args.backup_root, args.max_hours, args.backup_seconds, args.restore_latest), indent=2))

if __name__ == '__main__': main()
