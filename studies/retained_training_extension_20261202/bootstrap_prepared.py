"""Verify and extract a privately supplied prepared-input archive without network or model calls."""
from __future__ import annotations
import argparse,hashlib,json,os,re,stat,tempfile,zipfile
from pathlib import Path,PurePosixPath

# Kept only to validate the unchanged historical descriptor, never to fetch it.
HISTORICAL_URL='https://rlvr-verifier-study.ishanbangroo.workers.dev/assets/research-extension-prepared.zip'
MAX_UNCOMPRESSED=200*1024*1024

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def validate_descriptor(value):
    if not isinstance(value,dict) or re.fullmatch('[0-9a-f]{64}',str(value.get('sha256',''))) is None:raise ValueError('The prepared-bundle descriptor needs its final SHA-256')
    if value.get('url')!=HISTORICAL_URL:raise ValueError('Unexpected historical prepared-bundle identity')
    if type(value.get('bytes')) is not int or value['bytes']<=0:raise ValueError('Expected bundle size is required')
    roots=value.get('directories')
    if not isinstance(roots,list) or not roots or len(set(roots))!=len(roots) or any(not isinstance(x,str) or re.fullmatch('[a-zA-Z0-9_-]+',x) is None for x in roots):raise ValueError('Invalid prepared directory list')
    return value

def extract_verified(archive,descriptor,destination):
    d=validate_descriptor(descriptor);archive=Path(archive);destination=Path(destination).resolve()
    if archive.stat().st_size!=d['bytes'] or sha(archive)!=d['sha256']:raise ValueError('Prepared bundle size or SHA-256 differs')
    destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        if sum(i.file_size for i in z.infolist())>MAX_UNCOMPRESSED:raise ValueError('Prepared bundle is unexpectedly large')
        seen=set();validated=[]
        for info in z.infolist():
            rel=PurePosixPath(info.filename)
            if rel.is_absolute() or '..' in rel.parts or not rel.parts or rel.parts[0] not in d['directories'] or '\\' in info.filename:raise ValueError('Unsafe or undeclared prepared-bundle path')
            if info.filename in seen:raise ValueError('Duplicate prepared-bundle entry')
            seen.add(info.filename)
            if stat.S_ISLNK(info.external_attr>>16):raise ValueError('Prepared bundle must not contain links')
            target=destination.joinpath(*rel.parts)
            if destination not in target.resolve().parents:raise ValueError('Prepared target leaves the study directory')
            if info.is_dir():continue
            if target.is_symlink():raise ValueError('Prepared target must not be a symbolic link')
            data=z.read(info)
            if target.exists() and target.read_bytes()!=data:raise ValueError('Existing prepared input differs; it will not be overwritten: '+str(rel))
            validated.append((target,data))
        present={PurePosixPath(i.filename).parts[0] for i in z.infolist()}
        if present!=set(d['directories']):raise ValueError('Prepared directory coverage differs')
        # Validate every entry before creating any prepared file.
        for target,data in validated:
            if target.exists():continue
            target.parent.mkdir(parents=True,exist_ok=True)
            fd,name=tempfile.mkstemp(prefix='.'+target.name,dir=target.parent)
            try:
                with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
                os.replace(name,target)
            finally:
                if os.path.exists(name):os.unlink(name)
    return {'status':'prepared_inputs_verified','bundle_sha256':d['sha256'],'files':len(validated),'directories':d['directories'],'model_calls':0}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--descriptor',type=Path,default=Path(__file__).with_name('PREPARED_BUNDLE.json'))
    p.add_argument('--destination',type=Path,default=Path(__file__).parent)
    p.add_argument('--archive',type=Path,required=True,help='Private local path to research-extension-prepared.zip; no public download is attempted')
    a=p.parse_args()
    if not a.archive.is_file():p.error('Private archive not found. Supply --archive /path/to/research-extension-prepared.zip; no download or scientific execution was started.')
    result=extract_verified(a.archive,json.loads(a.descriptor.read_text()),a.destination)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
