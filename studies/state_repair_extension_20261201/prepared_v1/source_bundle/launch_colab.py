"""Hash-checked input extraction and explicit qualify/run entry points for Colab."""
from __future__ import annotations
import argparse,json,os,shutil,subprocess,sys,tempfile,zipfile
from datetime import datetime,timezone
from pathlib import Path
from prepare_component_repair import sha,read_json
from run_component_repair import atomic_json,backup,check_frozen

ORIGINAL_ARCHIVE_SHA256='482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807'

def extract_source(archive,prepared,out):
    archive,prepared,out=map(Path,(archive,prepared,out));frozen=read_json(prepared/'FREEZE.json')
    if sha(archive)!=ORIGINAL_ARCHIVE_SHA256:raise ValueError('Original completed archive hash differs')
    out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        for rel,info in frozen['source_files'].items():
            relative=Path(rel)
            if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe source path')
            target=out/relative
            if target.exists():
                if sha(target)!=info['sha256'] or target.stat().st_size!=info['bytes']:raise ValueError(f'Existing source differs: {rel}')
                continue
            matches=[name for name in names if name==rel or name.endswith('/'+rel)]
            if len(matches)>1:matches=[name for name in matches if '20261130T053915Z-research-4cdace5f/'+rel in name]
            if len(matches)!=1:raise ValueError(f'Ambiguous original archive member: {rel}')
            target.parent.mkdir(parents=True,exist_ok=True)
            fd,temp=tempfile.mkstemp(prefix='.'+target.name,dir=target.parent)
            try:
                with os.fdopen(fd,'wb') as dest,z.open(matches[0]) as source:shutil.copyfileobj(source,dest)
                if Path(temp).stat().st_size!=info['bytes'] or sha(temp)!=info['sha256']:raise ValueError(f'Extracted source hash differs: {rel}')
                os.replace(temp,target)
            finally:
                if os.path.exists(temp):os.unlink(temp)
    check_frozen(prepared,out);return out

def launch(args):
    prepared=args.prepared.resolve();work=args.work_root.resolve();work.mkdir(parents=True,exist_ok=True)
    code=prepared/'source_bundle';source=extract_source(args.source_archive,prepared,work/'source_run')
    qualification=work/'qualification';run=work/'run';status=work/'launcher_status.json'
    atomic_json(status,{'status':'starting','mode':args.mode,'freeze_sha256':sha(prepared/'FREEZE.json')})
    try:
        if args.mode=='qualify':
            if (qualification/'qualification.json').exists():
                receipt=read_json(qualification/'qualification.json')
                if receipt.get('status')!='passed' or receipt.get('freeze_sha256')!=sha(prepared/'FREEZE.json'):
                    raise ValueError('Preserved qualification is incomplete or failed; investigate without overwriting it')
            else:
                subprocess.run([sys.executable,str(code/'run_component_repair.py'),'qualify','--prepared',str(prepared),
                    '--source-run',str(source),'--out',str(qualification)],check=True)
                receipt=read_json(qualification/'qualification.json')
            if args.backup_root:
                target=args.backup_root.resolve()/'qualification';target.mkdir(parents=True,exist_ok=True)
                for p in qualification.iterdir():
                    if p.is_file():
                        dest=target/p.name
                        if dest.exists() and sha(dest)!=sha(p):raise ValueError('Persistent qualification receipt differs')
                        if not dest.exists():shutil.copyfile(p,dest)
                        if sha(dest)!=sha(p):raise ValueError('Qualification backup readback failed')
            atomic_json(status,{'status':'qualified','mode':args.mode,'rough_total_seconds':receipt['rough_total_seconds'],
                'planning_seconds_with_50pct_margin':receipt['planning_seconds_with_50pct_margin']})
            print(json.dumps({'status':'qualification_only_complete','fresh_holdout_calls':0,
                'rough_minutes':receipt['rough_total_seconds']/60,
                'planning_minutes_with_50pct_margin':receipt['planning_seconds_with_50pct_margin']/60}))
            return
        if not args.backup_root:raise ValueError('--backup-root is required for execution')
        subprocess.run([sys.executable,str(code/'run_component_repair.py'),'run','--prepared',str(prepared),
            '--source-run',str(source),'--out',str(run),'--qualification',str(qualification/'qualification.json'),
            '--backup-root',str(args.backup_root.resolve()/'snapshots'),'--max-hours',str(args.max_hours)],check=True)
        manifest=read_json(run/'manifest.json')
        if manifest.get('status')!='completed':
            atomic_json(status,{'status':'paused','mode':args.mode,'manifest_status':manifest.get('status')});return
        audits=work/'audits';audits.mkdir(exist_ok=True)
        audit=audits/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
        subprocess.run([sys.executable,str(code/'audit_component_repair.py'),'--run',str(run),'--source-run',str(source),'--out',str(audit)],check=True)
        if read_json(audit).get('status')!='passed':raise ValueError('Independent raw audit did not pass')
        subprocess.run([sys.executable,str(code/'analyze_component_repair.py'),'--run',str(run),'--out',str(run/'analysis'),
            '--audit',str(audit)],check=True)
        shutil.copyfile(audit,run/'independent_audit.json');backup(run,args.backup_root.resolve()/'snapshots')
        atomic_json(status,{'status':'completed_audited_analyzed','mode':args.mode,'run':str(run),'audit':str(audit)})
    except BaseException as exc:
        atomic_json(status,{'status':'failed','mode':args.mode,'error':repr(exc)});raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['qualify','run'])
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--source-archive',type=Path,required=True)
    p.add_argument('--work-root',type=Path,required=True);p.add_argument('--backup-root',type=Path);p.add_argument('--max-hours',type=float,default=6)
    launch(p.parse_args())
