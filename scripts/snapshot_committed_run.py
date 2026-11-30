"""Copy a verified committed resume state while the live trainer keeps running.

Standard library only. This does not load checkpoints, import a model, modify
the source run, acquire its writer lock, or copy uncommitted log tails.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time


def digest(data):return hashlib.sha256(data).hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'))
def json_bytes(value):return (json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False)+'\n').encode()


def relative(value):
    if not isinstance(value,str):raise ValueError('Expected a relative path string')
    p=Path(value)
    if p.is_absolute() or '..' in p.parts or str(p)!=value or value in ('','.'):raise ValueError('Unsafe relative path')
    return p


def source_path(root,name):
    p=relative(name);current=root
    for part in p.parts:
        current=current/part
        if current.is_symlink():raise ValueError(f'Symbolic link in source evidence: {name}')
    current.resolve().relative_to(root)
    if not current.is_file():raise ValueError(f'Source evidence is missing or not a regular file: {name}')
    return current


def write_new(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data);stream.flush();os.fsync(stream.fileno())


def copy_checked(root,out,name,expected,nbytes=None,require_newline=False):
    """Read an open file descriptor; atomic replacement cannot change its bytes."""
    if not isinstance(expected,str) or re.fullmatch(r'[0-9a-f]{64}',expected) is None:
        raise ValueError(f'Invalid expected evidence hash: {name}')
    source=source_path(root,name);target=out/relative(name)
    target.parent.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256();copied=0;last=b''
    with source.open('rb') as incoming,target.open('xb') as outgoing:
        while nbytes is None or copied<nbytes:
            amount=1024*1024 if nbytes is None else min(1024*1024,nbytes-copied)
            chunk=incoming.read(amount)
            if not chunk:break
            outgoing.write(chunk);h.update(chunk);copied+=len(chunk);last=chunk[-1:]
        outgoing.flush();os.fsync(outgoing.fileno())
    if nbytes is not None and copied!=nbytes:raise ValueError(f'Committed source prefix is short: {name}')
    if h.hexdigest()!=expected:raise ValueError(f'Committed evidence hash differs: {name}')
    if require_newline and copied and last!=b'\n':raise ValueError(f'Committed JSONL prefix is not a complete line: {name}')
    # Read back the destination, including a Drive-mounted destination.
    actual=hashlib.sha256()
    with target.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):actual.update(chunk)
    if actual.hexdigest()!=expected or target.stat().st_size!=copied:
        raise ValueError(f'Destination read-back differs: {name}')
    return {'bytes':copied,'sha256':expected}


def seed_artifact(name,suffix):
    path=relative(name)
    if len(path.parts)<2 or re.fullmatch(r'seed_-?\d+',path.parts[0]) is None or path.suffix!=suffix:
        raise ValueError(f'Unexpected seed artifact path: {name}')
    return path


def snapshot(run,destination):
    root=Path(run).resolve();out=Path(destination).absolute()
    if out.exists() or out.is_symlink():raise FileExistsError(f'Backup destination already exists: {out}')
    out=out.resolve()
    if root==out or root in out.parents:raise ValueError('Backup must be outside the live run')
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();files={}
    write_new(out/'SNAPSHOT_INCOMPLETE',b'Not a verified resumable backup until SNAPSHOT_COMPLETE.json exists.\n')
    try:
        raw=source_path(root,'resume.json').read_bytes()
        payload=json.loads(raw)
        if payload.get('version')!=1:raise ValueError('Unsupported resume descriptor version')
        if type(payload.get('sequence')) is not int or payload['sequence']<0:raise ValueError('Invalid committed sequence')
        manifest=payload['manifest']
        if payload.get('config_sha256')!=manifest.get('config_sha256') or payload.get('source_hashes')!=manifest.get('source_hashes'):
            raise ValueError('Descriptor and committed manifest identities differ')
        config_raw=source_path(root,'config.json').read_bytes()
        if digest(canonical(json.loads(config_raw)).encode())!=payload['config_sha256']:
            raise ValueError('Configuration differs from committed descriptor')
        write_new(out/'config.json',config_raw);files['config.json']={'bytes':len(config_raw),'sha256':digest(config_raw)}
        files['splits.json']=copy_checked(root,out,'splits.json',manifest['split_sha256'])
        checkpoint=payload['checkpoint'];checkpoint_name=checkpoint['relative_path']
        if re.fullmatch(r'resume_state_[01]\.pt',checkpoint_name) is None:
            raise ValueError('Unexpected orchestration checkpoint path')
        files[checkpoint_name]=copy_checked(root,out,checkpoint_name,checkpoint['sha256'])
        for name,expected in payload.get('scientific_checkpoints',{}).items():
            path=seed_artifact(name,'.pt')
            if len(path.parts)<3 or path.parts[1]!='checkpoints':raise ValueError('Unexpected scientific checkpoint location')
            files[name]=copy_checked(root,out,name,expected)
        for name,committed in payload['logs'].items():
            if len(seed_artifact(name,'.jsonl').parts)!=2:raise ValueError('Unexpected append-log location')
            count=committed['bytes']
            if type(count) is not int or count<0:raise ValueError('Invalid committed log byte count')
            files[name]=copy_checked(root,out,name,committed['sha256'],count,require_newline=True)
        for name,value in payload.get('json_artifacts',{}).items():
            seed_artifact(name,'.json')
            data=json_bytes(value);write_new(out/relative(name),data)
            files[name]={'bytes':len(data),'sha256':digest(data)}
        # The live manifest and JSON sidecars may already describe a newer state.
        # Use exactly the logical JSON state embedded in the captured descriptor.
        manifest_raw=json_bytes(manifest);write_new(out/'manifest.json',manifest_raw)
        files['manifest.json']={'bytes':len(manifest_raw),'sha256':digest(manifest_raw)}
        files['resume.json']={'bytes':len(raw),'sha256':digest(raw)}
        for name,info in files.items():
            if name=='resume.json':continue
            path=out/name
            if path.stat().st_size!=info['bytes']:raise ValueError(f'Copied evidence size changed: {name}')
            actual=hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):actual.update(chunk)
            if actual.hexdigest()!=info['sha256']:raise ValueError(f'Copied evidence changed: {name}')
        # The descriptor is published only after every referenced artifact checks.
        write_new(out/'resume.json',raw)
        if digest((out/'resume.json').read_bytes())!=digest(raw):raise ValueError('Resume descriptor read-back differs')
        try:latest=json.loads(source_path(root,'resume.json').read_bytes()).get('sequence')
        except (OSError,ValueError):latest=None
        receipt={'status':'verified_committed_snapshot','created_utc':datetime.now(timezone.utc).isoformat(),
                 'source_run':str(root),'captured_sequence':payload['sequence'],'source_sequence_after_copy':latest,
                 'captured_resume_sha256':digest(raw),'progress':payload['progress'],
                 'elapsed_seconds':time.monotonic()-started,'files':files,
                 'scope':'Committed resume state only; no uncommitted tails, no training pause, and no model call.',
                 'resume_instruction':'Copy this verified backup to a fresh working directory before resuming with the original code and matching environment. Preserve this backup.'}
        (out/'SNAPSHOT_INCOMPLETE').unlink()
        complete=json_bytes(receipt);write_new(out/'SNAPSHOT_COMPLETE.json',complete)
        if (out/'SNAPSHOT_COMPLETE.json').read_bytes()!=complete:raise ValueError('Completion receipt read-back differs')
        return receipt
    except BaseException as exc:
        failure={'status':'failed_snapshot_do_not_resume','error':repr(exc),'elapsed_seconds':time.monotonic()-started,
                 'source_run':str(root),'partial_files_preserved':True}
        try:
            if (out/'resume.json').exists():(out/'resume.json').rename(out/'resume.unverified.json')
            if (out/'SNAPSHOT_COMPLETE.json').exists():(out/'SNAPSHOT_COMPLETE.json').rename(out/'SNAPSHOT_UNVERIFIED_COMPLETION.json')
            write_new(out/'SNAPSHOT_FAILED.json',json_bytes(failure))
        except OSError:pass
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();result=snapshot(a.run,a.out)
    print(json.dumps({'status':result['status'],'backup':str(Path(a.out).resolve()),
                      'captured_sequence':result['captured_sequence'],'progress':result['progress'],
                      'verified_files':len(result['files'])},indent=2))


if __name__=='__main__':main()
