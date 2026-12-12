"""Private nested experiment: file integrity and frozen parent interfaces only."""
from __future__ import annotations
import hashlib, importlib.util, json, os, sys, tempfile
from pathlib import Path
SEEDS=[21173,21271,21379]
ARMS=['faulty_counter','clean_counter']
MODEL='Qwen/Qwen2.5-1.5B-Instruct'
REVISION='989aa7980e4cf806f80c7fef2b1adb7bc71aa306'

def require(ok,message):
    if not ok: raise ValueError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())
def safe_rel(name):
    p=Path(name);require(not p.is_absolute() and '..' not in p.parts and str(p) not in ('.',''),'Unsafe relative path');return p

def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

def private_output(path):
    path=Path(path).resolve()
    require(not any((p/'.git').exists() for p in [path,*path.parents]),'Evidence must be outside every Git checkout')

def inventory(root):
    return {str(p.relative_to(root)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(Path(root).rglob('*')) if p.is_file() and '__pycache__' not in p.parts and not any(x.startswith('.') for x in p.relative_to(root).parts)}

def check_inventory(root,items):
    root=Path(root)
    for name,info in items.items():
        p=root/safe_rel(name)
        require(p.is_file() and not p.is_symlink() and p.stat().st_size==info['bytes'] and sha(p)==info['sha256'],'Bound input differs: '+str(p))

def parent_module(prepared,name='run_component_repair'):
    folder=Path(prepared)/'parent_prepared/source_bundle';sys.path.insert(0,str(folder))
    spec=importlib.util.spec_from_file_location('_counter_parent_'+name,folder/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def verify(prepared,source,comparator,active=True):
    prepared,source,comparator=map(lambda x:Path(x).resolve(),(prepared,source,comparator))
    f=read(prepared/'FREEZE.json');require(f.get('stage')=='private_nested_counter_reset' and f.get('model_id')==MODEL and f.get('revision')==REVISION,'Wrong private counter freeze')
    for name,digest in f['files'].items():
        require(sha(prepared/safe_rel(name))==digest,'Frozen input changed: '+name)
        if active and name.startswith('source_bundle/') and name.endswith('.py'):
            require(sha(Path(__file__).parent/Path(name).name)==digest,'Executing extension code differs: '+name)
    require(read(prepared/'study_config.json')['seeds']==SEEDS and read(prepared/'study_config.json')['branches']==ARMS,'Wrong fixed arms or histories')
    check_inventory(source,f['source_files']);check_inventory(comparator,f['comparator_files'])
    require(str(comparator)==f['comparator_run'],'Comparator root changed; restore exact original path to retain audit bindings')
    require(str(source)==f['source_run'],'Source root changed; restore exact original path to retain audit bindings')
    parent_module(prepared).check_frozen(prepared/'parent_prepared',source)
    return f

def seed(domain,index):return int.from_bytes(hashlib.sha256(f'2026120402|21173|{domain}|{index}'.encode()).digest()[:4],'big')


def disjoint_output(path,inputs):
    path=Path(path).resolve()
    for source in inputs:
        source=Path(source).resolve()
        require(path!=source and path not in source.parents and source not in path.parents,'Output/backup overlaps immutable evidence: '+str(path))


def checked_qualification(prepared,directory):
    directory=Path(directory);q=read(directory/'qualification.json')
    require(q.get('status')=='passed' and q.get('freeze_sha256')==sha(Path(prepared)/'FREEZE.json'),'Qualification is failed, incomplete or belongs to another freeze')
    require(q.get('native_optimizer_qualification',{}).get('status')=='passed','Native optimizer qualification missing')
    for key in ('post_update_restore_verified','qualification_optimizer_update_verified','trainable_policy_changed','batch16_equivalence_verified'):
        require(q.get(key) is True,'Qualification proof missing: '+key)
    require(q.get('fresh_holdout_calls')==0 and q.get('old_development_greedy_responses')==64 and q.get('old_development_training_responses') in (64,128,192,256) and q.get('actual_discarded_optimizer_updates')==1,'Qualification count/scope differs')
    checkpoint=directory/'discarded_qualification_state.pt';cp=q.get('discarded_checkpoint',{})
    require(checkpoint.is_file() and checkpoint.stat().st_size==cp.get('size_bytes') and sha(checkpoint)==cp.get('sha256'),'Qualification checkpoint changed')
    return q
