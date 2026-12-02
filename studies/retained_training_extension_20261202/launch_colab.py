"""Launch the separately frozen retained-depth run from two verified archives."""
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys,zipfile
from pathlib import Path

ARCHIVES={'original':('482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807',468397961),
          'late':('346dde1f2c50430cedf75f3d10c40466ffde021aa5d8002deb5c341f5606b393',234806036)}
PREFIX={'original':'results/research_t4/20261130T053915Z-research-4cdace5f/','late':'run/'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def find_archives(folder):
    found={};folder=Path(folder)
    for p in folder.rglob('*'):
        if not p.is_file():continue
        size=p.stat().st_size
        for name,(expected,n) in ARCHIVES.items():
            if name not in found and size==n and sha(p)==expected:found[name]=str(p)
        if len(found)==2:break
    if len(found)!=2:raise FileNotFoundError('Both verified source archives are required; found '+','.join(sorted(found)))
    return found

def extract_inputs(prepared,archives,target):
    target=Path(target);f=json.loads((Path(prepared)/'FREEZE.json').read_text())
    for group,path in archives.items():
        if sha(path)!=ARCHIVES[group][0]:raise ValueError('Archive identity differs: '+group)
        with zipfile.ZipFile(path) as z:
            for name,info in f['sources'].items():
                kind,rel=name.split('/',1)
                if kind!=group:continue
                if Path(rel).is_absolute() or '..' in Path(rel).parts:raise ValueError('Unsafe frozen source path')
                data=z.read(PREFIX[group]+rel)
                if len(data)!=info['bytes'] or hashlib.sha256(data).hexdigest()!=info['sha256']:raise ValueError('Archived source mismatch')
                dest=target/group/rel;dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists():
                    if sha(dest)!=info['sha256']:raise ValueError('Existing extracted source changed')
                else:dest.write_bytes(data)
    return target/'original',target/'late'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['discover','restore','materialize-predictor','check','qualify','run'])
    p.add_argument('--drive-folder',type=Path);p.add_argument('--original-archive',type=Path);p.add_argument('--late-archive',type=Path)
    p.add_argument('--predictor-prepared',type=Path);p.add_argument('--prepared',type=Path);p.add_argument('--work-root',type=Path);p.add_argument('--backup-root',type=Path);p.add_argument('--max-hours',type=float,default=5.)
    a=p.parse_args()
    if a.mode=='materialize-predictor':
        if not a.predictor_prepared:p.error('--predictor-prepared is required')
        archive=a.original_archive
        if archive is None:
            if not a.drive_folder:p.error('--original-archive or --drive-folder is required')
            archive=Path(find_archives(a.drive_folder)['original'])
        subprocess.run([sys.executable,str(a.predictor_prepared/'collect_histories.py'),'materialize-source',
                        '--prepared',str(a.predictor_prepared),'--archive',str(archive)],check=True)
        return
    if a.mode=='restore':
        if not a.backup_root or not a.work_root:p.error('--backup-root and --work-root required')
        receipt=json.loads((a.backup_root/'LATEST.json').read_text());archive=a.backup_root/receipt['snapshot']
        if sha(archive)!=receipt['sha256']:raise ValueError('Persistent backup hash changed')
        destination=a.work_root/'run'
        if destination.exists() and any(destination.iterdir()):raise ValueError('Restore destination must be empty')
        destination.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                rel=Path(name)
                if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe backup path')
                if name.endswith('/'):continue
                target=destination/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
        qualification=a.work_root/'qualification/qualification.json';qualification.parent.mkdir(parents=True,exist_ok=True)
        data=(destination/'qualification.json').read_bytes()
        if qualification.exists() and qualification.read_bytes()!=data:raise ValueError('Existing qualification differs')
        qualification.write_bytes(data);print(json.dumps({'status':'restored','snapshot':receipt['snapshot']}));return
    if a.mode=='discover':
        if not a.drive_folder:p.error('--drive-folder is required')
        print(json.dumps(find_archives(a.drive_folder),indent=2));return
    if not a.prepared or not a.work_root:p.error('--prepared and --work-root are required')
    archives={'original':a.original_archive,'late':a.late_archive}
    if not all(archives.values()):
        if not a.drive_folder:p.error('Provide both archives or --drive-folder')
        archives=find_archives(a.drive_folder)
    original,late=extract_inputs(a.prepared,archives,a.work_root/'inputs')
    cmd=[sys.executable,str(a.prepared/'source_bundle/run_retained.py'),a.mode,'--prepared',str(a.prepared),'--original',str(original),'--late',str(late)]
    if a.mode=='qualify':cmd+=['--out',str(a.work_root/'qualification')]
    if a.mode=='run':
        if not a.backup_root:p.error('--backup-root is required for execution')
        cmd+=['--out',str(a.work_root/'run'),'--qualification',str(a.work_root/'qualification/qualification.json'),'--backup-root',str(a.backup_root),'--max-hours',str(a.max_hours)]
    subprocess.run(cmd,check=True)
if __name__=='__main__':main()
