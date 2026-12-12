"""Private snapshot writer adapted from pinned parent, retaining initial counter evidence."""
import os,zipfile
from pathlib import Path
from datetime import datetime,timezone
from common import sha,read as read_json,atomic_json
def backup(root,target):
    root,target=Path(root).resolve(),Path(target).resolve()
    if root==target or root in target.parents:raise ValueError('Backup must be outside the run')
    target.mkdir(parents=True,exist_ok=True);identity=sha(root/'FREEZE.json');marker=target/'BACKUP_OWNER.json'
    if marker.exists():
        if read_json(marker).get('freeze_sha256')!=identity:raise ValueError('Backup belongs to another freeze')
    elif any(target.iterdir()):raise ValueError('New backup folder must be empty')
    else:atomic_json(marker,{'freeze_sha256':identity})
    current=read_json(root/'resume.json');active=current.get('checkpoint',{}).get('relative_path')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');final=target/(stamp+'.zip')
    temp=target/('.'+stamp+'.zip.tmp')
    try:
        with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(root.rglob('*')):
                if not p.is_file() or p.name.startswith('.'):continue
                rel=str(p.relative_to(root))
                if p.suffix=='.pt' and p.name not in ('final.pt','initial_counter.pt') and rel!=active:continue
                z.write(p,rel)
        digest=sha(temp);size=temp.stat().st_size;os.replace(temp,final)
        if sha(final)!=digest:raise RuntimeError('Persistent backup readback mismatch')
        receipt={'snapshot':final.name,'bytes':size,'sha256':digest,'committed_sequence':current['sequence'],
                 'completed_branches':current['completed_branches'],'status':current['status']}
        atomic_json(target/'LATEST.json',receipt)
        for old in sorted(target.glob('*.zip'))[:-2]:old.unlink()
        return receipt
    finally:
        if temp.exists():temp.unlink()
