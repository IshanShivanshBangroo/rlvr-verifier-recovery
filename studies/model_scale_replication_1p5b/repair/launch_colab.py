"""Private 1.5B repair qualification, resume, audit and analysis. No old archive fallback."""
from __future__ import annotations
import argparse,json,os,shutil,subprocess,sys,tempfile,zipfile
from datetime import datetime,timezone
from pathlib import Path
from prepare_component_repair import sha,read_json,safe_rel,private_output
from run_component_repair import atomic_json,backup,check_frozen

def restore(prepared,target,backup_root):
    target,backup_root=Path(target),Path(backup_root)
    if target.exists():raise ValueError('Restore requires a missing local run; existing evidence is preserved')
    latest=read_json(backup_root/'snapshots/LATEST.json')
    archive=backup_root/'snapshots'/safe_rel(latest['snapshot'])
    if archive.stat().st_size!=latest['bytes'] or sha(archive)!=latest['sha256']:raise ValueError('Persistent snapshot hash mismatch')
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix='.repair-restore-',dir=target.parent))
    try:
        with zipfile.ZipFile(archive) as z:
            if len(z.namelist())!=len(set(z.namelist())):raise ValueError('Duplicate archive members')
            for member in z.infolist():
                relative=safe_rel(member.filename)
                if ((member.external_attr>>16)&0o170000)==0o120000:raise ValueError('Symlink archive member')
                if member.is_dir():(temp/relative).mkdir(parents=True,exist_ok=True);continue
                dest=temp/relative;dest.parent.mkdir(parents=True,exist_ok=True)
                with z.open(member) as src,dest.open('wb') as out:shutil.copyfileobj(src,out)
        if sha(temp/'FREEZE.json')!=sha(Path(prepared)/'FREEZE.json'):raise ValueError('Snapshot belongs to another repair freeze')
        state=read_json(temp/'resume.json')
        if state['sequence']!=latest['committed_sequence']:raise ValueError('Snapshot sequence mismatch')
        for name,info in state['logs'].items():
            p=temp/safe_rel(name)
            if p.stat().st_size!=info['bytes'] or sha(p)!=info['sha256']:raise ValueError('Committed log changed')
        checkpoint=state.get('checkpoint')
        if checkpoint:
            p=temp/safe_rel(checkpoint['relative_path'])
            if sha(p)!=checkpoint['sha256']:raise ValueError('Active checkpoint changed')
        os.replace(temp,target)
    finally:
        if temp.exists():shutil.rmtree(temp)

def qualification_inventory(directory):
    result={}
    for p in sorted(Path(directory).iterdir()):
        if p.name=='QUALIFICATION_BACKUP.json':continue
        if p.is_symlink() or not p.is_file():raise ValueError('Unexpected qualification backup member')
        result[p.name]={'sha256':sha(p),'bytes':p.stat().st_size}
    return result

def copied_qualification(directory,target):
    directory,target=Path(directory),Path(target);target.mkdir(parents=True,exist_ok=True)
    inventory=qualification_inventory(directory)
    for name,info in inventory.items():
        p=directory/name;dest=target/name
        if dest.exists() and sha(dest)!=info['sha256']:raise ValueError('Persistent qualification differs; preserve both attempts separately')
        if not dest.exists():shutil.copyfile(p,dest)
        if sha(dest)!=info['sha256'] or dest.stat().st_size!=info['bytes']:raise ValueError('Qualification backup readback mismatch')
    if qualification_inventory(target)!=inventory:raise ValueError('Qualification backup inventory differs')
    receipt={'status':'verified_qualification_backup','files':inventory}
    marker=target/'QUALIFICATION_BACKUP.json'
    if marker.exists() and read_json(marker)!=receipt:raise ValueError('Existing qualification backup receipt differs')
    if not marker.exists():atomic_json(marker,receipt)
    if read_json(marker)!=receipt:raise ValueError('Qualification backup receipt readback failed')

def restore_qualification(prepared,source,target):
    prepared,source,target=Path(prepared),Path(source),Path(target)
    if target.exists():raise ValueError('Qualification restore requires missing local output')
    marker=read_json(source/'QUALIFICATION_BACKUP.json')
    if marker.get('status')!='verified_qualification_backup' or qualification_inventory(source)!=marker.get('files'):
        raise ValueError('Persistent qualification inventory/hash mismatch')
    q=read_json(source/'qualification.json')
    if q.get('status')!='passed' or q.get('freeze_sha256')!=sha(prepared/'FREEZE.json'):
        raise ValueError('Persistent qualification is failed, incomplete or belongs to another freeze')
    checkpoint=source/'discarded_qualification_state.pt';expected=q.get('discarded_checkpoint',{})
    if (not checkpoint.is_file() or sha(checkpoint)!=expected.get('sha256') or checkpoint.stat().st_size!=expected.get('size_bytes')):
        raise ValueError('Persistent qualification checkpoint differs')
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix='.qualification-restore-',dir=target.parent))
    try:
        for name in marker['files']:
            shutil.copyfile(source/safe_rel(name),temporary/safe_rel(name))
        if qualification_inventory(temporary)!=marker['files']:raise ValueError('Restored qualification hash/readback mismatch')
        os.replace(temporary,target)
    finally:
        if temporary.exists():shutil.rmtree(temporary)
    return q

def launch(args):
    prepared=args.prepared.resolve();source=args.source_run.resolve();work=args.work_root.resolve();persistent=args.backup_root.resolve()
    private_output(work);private_output(persistent)
    check_frozen(prepared,source)
    if work==persistent or work in persistent.parents or persistent in work.parents:raise ValueError('Private backup must be separate from work')
    work.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(work/'.launcher.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    code=prepared/'source_bundle';qualification=work/'qualification';run=work/'run';status=work/'launcher_status.json'
    atomic_json(status,{'status':'starting','mode':args.mode,'freeze_sha256':sha(prepared/'FREEZE.json')})
    try:
        if args.mode=='restore':
            restore(prepared,run,persistent)
            if not qualification.exists() and (persistent/'qualification').is_dir():
                restore_qualification(prepared,persistent/'qualification',qualification)
            atomic_json(status,{'status':'restored','mode':'restore'});return
        if args.mode=='qualify':
            if not qualification.exists() and (persistent/'qualification').exists():
                restore_qualification(prepared,persistent/'qualification',qualification)
            if (qualification/'qualification.json').exists():
                q=read_json(qualification/'qualification.json')
                if q.get('status')!='passed' or q.get('freeze_sha256')!=sha(prepared/'FREEZE.json'):
                    raise ValueError('Prior qualification incomplete or failed; do not overwrite')
            else:
                try:
                    subprocess.run([sys.executable,str(code/'run_component_repair.py'),'qualify','--prepared',str(prepared),
                        '--source-run',str(source),'--out',str(qualification)],check=True)
                finally:
                    if qualification.exists():copied_qualification(qualification,persistent/'qualification')
                q=read_json(qualification/'qualification.json')
            copied_qualification(qualification,persistent/'qualification')
            atomic_json(status,{'status':'qualified','mode':'qualify','rough_total_seconds':q['rough_total_seconds'],
                'planning_seconds_with_50pct_margin':q['planning_seconds_with_50pct_margin']});return
        subprocess.run([sys.executable,str(code/'run_component_repair.py'),'run','--prepared',str(prepared),
            '--source-run',str(source),'--out',str(run),'--qualification',str(qualification/'qualification.json'),
            '--backup-root',str(persistent/'snapshots'),'--max-hours',str(args.max_hours)],check=True)
        if read_json(run/'manifest.json')['status']!='completed':
            atomic_json(status,{'status':'paused','mode':'run'});return
        audits=work/'audits';audits.mkdir(exist_ok=True)
        audit=audits/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
        subprocess.run([sys.executable,str(code/'audit_component_repair.py'),'--run',str(run),'--source-run',str(source),'--out',str(audit)],check=True)
        subprocess.run([sys.executable,str(code/'analyze_component_repair.py'),'--run',str(run),'--out',str(run/'analysis'),'--audit',str(audit)],check=True)
        shutil.copyfile(audit,run/'independent_audit.json');snapshot=backup(run,persistent/'snapshots')
        # A training-only completed snapshot is insufficient. Check every final deliverable inside the new ZIP.
        wanted=['FREEZE.json','DESIGN_FREEZE.json','manifest.json','resume.json','qualification.json','independent_audit.json','analysis/analysis_receipt.json','analysis/contrasts.csv',
                'analysis/per_history_contrasts.csv','analysis/accuracy.csv']
        wanted += list(read_json(run/'manifest.json')['checksums'])
        cfg=read_json(run/'study_config.json')
        wanted += [f'seed_{s}/{b}/final.pt' for s in cfg['seeds'] for b in cfg['branches']]
        with zipfile.ZipFile(persistent/'snapshots'/snapshot['snapshot']) as z:
            for name in wanted:
                if not z.getinfo(name).file_size:raise ValueError('Final snapshot artifact empty: '+name)
                import hashlib
                h=hashlib.sha256()
                with z.open(name) as handle:
                    for block in iter(lambda:handle.read(1048576),b''):h.update(block)
                if h.hexdigest()!=sha(run/name):raise ValueError('Final snapshot artifact differs: '+name)
        atomic_json(status,{'status':'completed_audited_analyzed','mode':'run','audit':str(audit),'snapshot':snapshot})
    except BaseException as exc:
        atomic_json(status,{'status':'failed','mode':args.mode,'error':repr(exc)});raise
    finally:
        lock.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['qualify','run','restore'])
    for name in ('prepared','source-run','work-root','backup-root'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--max-hours',type=float,default=6.0);launch(p.parse_args())
