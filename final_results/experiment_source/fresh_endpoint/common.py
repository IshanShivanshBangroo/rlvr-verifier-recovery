"""Read-only frozen-input checks and committed text evidence; no model imports."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import tempfile
from datetime import datetime, timezone

STUDY = 'fresh_endpoint_validation_1p5b_20261211'
SEEDS = (21173,21271,21379)
ARMS = ('faulty_keep','faulty_reset')
N = 8192
CHUNK = 128
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
PARENT_CAS = '0069ff6d976ab4960e7c277a8d95bc1dc474189295a77325ebe600d0aafdfd66'
QUALIFICATION_QUESTIONS_SHA = '6d72dfbbca56a6a7195457bc307e4f995867c82e1254796829fc732e7aa6ad96'
QUALIFICATION_REFERENCES_SHA = 'e3110c64ffaa12eda5827261089138a352781ac3c6f7f08a452b04ab093ca92d'
CODE_FILES = ('common.py','runner.py','audit_analyze.py')
CORE = {'__init__.py':'22dae6a4364a333e0b36af30c3ea833f38c74cd0d7920020f2818fd397c7fd6b',
        'model.py':'792437c25be76810a80fc02f7ad89e7b078ce7ad41c29c8046ae9a5e90ed3872',
        'training.py':'f061034eb03da8c49ae8583e4e7878c12d5e9fab6ae4962b71d8f16ed4c81ddf',
        'evaluator.py':'067d17b22747a7f20fa487aa59697e5dd551fa6f2fb36339c7198f370c2c8a8c'}
SETTINGS = dict(schema_version=1,study_id=STUDY,question_count=N,question_seed=2026121117,
                bootstrap_seed=2026121118,bootstrap_resamples=19999,seeds=list(SEEDS),arms=list(ARMS),
                final_followup_round=30,parent_final_commit_sha256=PARENT_CAS)
REPLAY_FIELDS = ('input_ids','response_ids','text','truncated','generated_tokens','finish_reason',
                 'parser_version','format_ok','numeric_correct','strict_correct')

def require(ok, message):
    if not ok: raise ValueError(message)

def now(): return datetime.now(timezone.utc).isoformat()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def path_checked(path, file=False):
    path=Path(path).absolute()
    require('..' not in path.parts and not any(p.is_symlink() for p in (path,*path.parents)), 'Linked or noncanonical path: '+str(path))
    if file: require(path.is_file(),'Missing input: '+str(path))
    return path

def child(root,name):
    p=PurePosixPath(name)
    require(isinstance(name,str) and name not in ('','.') and not p.is_absolute() and '..' not in p.parts and '\\' not in name and str(p)==name,'Unsafe relative path')
    return path_checked(Path(root).joinpath(*p.parts))

def pairs(items):
    out={}
    for k,v in items:
        require(k not in out,'Duplicate JSON key');out[k]=v
    return out

def parse(data):
    return json.loads(data,object_pairs_hook=pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))

def read(path):return parse(path_checked(path,file=True).read_bytes())

def canonical(value):return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()

def atomic(path,data,exclusive=False):
    path=path_checked(path);path.parent.mkdir(parents=True,exist_ok=True)
    if exclusive:require(not path.exists(),'Immutable file already exists: '+str(path))
    fd,name=tempfile.mkstemp(prefix='.writing_',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        if exclusive:os.link(name,path);os.unlink(name)
        else:os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

def write(path,value,exclusive=False):atomic(path,canonical(value),exclusive)

def jsonlines(path,rows):
    atomic(path,(''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in rows)).encode(),True)

def qid(row):
    identity=row.get('task_id',row.get('id'))
    require(isinstance(identity,str) and identity and row.get('id',identity)==identity,'Invalid question identity')
    return identity

def questions_checked(rows,count):
    require(isinstance(rows,list) and len(rows)==count and len({qid(r) for r in rows})==count,'Question coverage differs')
    seen=set()
    for r in rows:
        ab=r['operands_cents'];require(len(ab)==2 and all(type(x)is int and 100<=x<=9999 for x in ab),'Invalid question operands')
        k=tuple(sorted(ab));require(k not in seen,'Duplicate operand pair');seen.add(k)
        require(r['task']=='decimal_addition' and r['prompt']==f'Calculate {ab[0]/100:.2f} + {ab[1]/100:.2f}.','Question task/prompt differs')
        from fractions import Fraction
        require(Fraction(str(r['gold']))==Fraction(sum(ab),100),'Wrong exact gold')
    return seen

def verify_prepared(prepared):
    p=path_checked(prepared);f=read(p/'FREEZE.json')
    require(all(f.get(k)==v for k,v in SETTINGS.items()),'Frozen design differs')
    required={'questions.json','qualification_questions.json','qualification_references.json','config.json','protocol.md','source_manifest.json','checkpoint_manifest.json','excluded_operand_pairs.json','parent_final_cas_manifest.json'}
    require(required<=set(f['files']),'Incomplete frozen file inventory')
    for name,digest in f['files'].items():require(sha(path_checked(child(p,name),file=True))==digest,'Frozen input changed: '+name)
    for name in CODE_FILES:
        require(f['files'].get('code/'+name)==sha(Path(__file__).parent/name),'Active scientific code differs: '+name)
    for name,digest in CORE.items():require(f['files'].get('core_bundle/src/rlvr_recovery/'+name)==digest,'Parent core identity differs')
    config=read(p/'config.json')
    require(all(config.get(k)==v for k,v in SETTINGS.items()),'Config and frozen design differ')
    for k,v in dict(chunk_size=CHUNK,eval_generation_batch_size=16,max_new_tokens=32,model_id=MODEL,revision=REVISION).items():
        require(config.get(k)==v,'Configuration differs: '+k)
    questions=read(p/'questions.json');qual=read(p/'qualification_questions.json')
    require(sha(p/'qualification_questions.json')==QUALIFICATION_QUESTIONS_SHA and sha(p/'qualification_references.json')==QUALIFICATION_REFERENCES_SHA,'Original first-32 replay inputs differ')
    freshpairs=questions_checked(questions,N);oldpairs=questions_checked(qual,32)
    excluded_rows=read(p/'excluded_operand_pairs.json')
    excluded_list=[tuple(r['operands_cents']) for r in excluded_rows]
    require(excluded_list==sorted(set(excluded_list)) and all(len(x)==2 and tuple(sorted(x))==x and all(type(v)is int for v in x) for x in excluded_list),'Invalid exclusion inventory')
    excluded=set(excluded_list);inventory=read(p/'source_manifest.json')
    require(inventory['exclusions_sha256']==sha(p/'excluded_operand_pairs.json') and inventory['unique_operand_pairs']==len(excluded) and inventory['unresolved_input_gaps']==[],'Exclusion provenance differs')
    require(not freshpairs&excluded,'Fresh panel overlaps frozen exclusions')
    import random
    rng=random.Random(2026121117);seen=set(excluded);expected_pairs=[]
    while len(expected_pairs)<N:
        a,b=rng.randint(100,9999),rng.randint(100,9999);pair=tuple(sorted((a,b)))
        if pair in seen:continue
        seen.add(pair);expected_pairs.append([a,b])
    require([q['operands_cents'] for q in questions]==expected_pairs,'Frozen fresh panel differs from fixed-seed draws')
    require(not freshpairs&oldpairs and not {qid(q) for q in questions}&{qid(q) for q in qual},'Fresh and replay panel overlap')
    references=read(p/'qualification_references.json')
    refs={(r['seed'],r['branch'],qid(r)):r for r in references}
    require(len(refs)==len(references)==192 and set(refs)=={(s,b,qid(q)) for s in SEEDS for b in ARMS for q in qual},'Replay references incomplete')
    require(all(r['followup_round']==30 for r in references),'Replay is not from final parent policies')
    for s in SEEDS:
        for b in ARMS:
            for q in qual:require(all(refs[s,b,qid(q)].get(k)==v for k,v in q.items()),'Replay reference question fields differ')
    cm=read(p/'checkpoint_manifest.json');require(cm['parent_final_commit_sha256']==PARENT_CAS,'Checkpoint manifest identity differs')
    cps={(r['seed'],r['branch']):r for r in cm['checkpoints']}
    require(len(cps)==len(cm['checkpoints'])==6 and set(cps)=={(s,b) for s in SEEDS for b in ARMS},'Six fixed endpoint policies required')
    for (s,b),r in cps.items():require(r['relative_path']==f'seed_{s}/{b}/final.pt','Wrong final checkpoint path')
    cas=read(p/'parent_final_cas_manifest.json')
    require(sha(p/'parent_final_cas_manifest.json')==PARENT_CAS and cas['metadata']['phase']=='parent_final','Prepared final CAS identity differs')
    for r in cps.values():
        item=cas['files'][r['relative_path']]
        require(item['sha256']==r['sha256'] and item['size']==r['bytes'],'Prepared endpoint differs from CAS')
    return f,questions,qual,refs,cps

def checkpoint_gate(cps,root,cas_path):
    cas_path=path_checked(cas_path,file=True);require(sha(cas_path)==PARENT_CAS,'Wrong parent final CAS manifest')
    cas=read(cas_path);require(cas['metadata']['phase']=='parent_final','Wrong CAS phase')
    for rec in cps.values():
        item=cas['files'][rec['relative_path']]
        require(item['sha256']==rec['sha256'] and item['size']==rec['bytes'],'Frozen checkpoint differs from CAS')
        p=path_checked(child(root,rec['relative_path']),file=True)
        require(p.stat().st_size==rec['bytes'] and sha(p)==rec['sha256'],'Endpoint checkpoint bytes differ')

def tasks():return [(s,b,start) for s in SEEDS for b in ARMS for start in range(0,N,CHUNK)]

def file_record(root,path,**extra):
    p=path_checked(path,file=True)
    return dict(path=str(p.relative_to(root)),sha256=sha(p),bytes=p.stat().st_size,**extra)

def validate_state(root,freeze_sha):
    root=path_checked(root);state=read(root/'resume.json');binding=read(root/'RUN_BINDING.json')
    require(state['schema_version']==1 and state['freeze_sha256']==freeze_sha==binding['freeze_sha256']==sha(root/'FREEZE.json'),'Resume freeze differs')
    require(state['binding_sha256']==sha(root/'RUN_BINDING.json') and binding['parent_final_commit_sha256']==PARENT_CAS,'Run binding changed')
    require(state['status'] in ('initialized','qualifying','running','paused_wall_budget','completed_inference','failed'),'Unknown run state')
    require(type(state['sequence'])is int and state['sequence']>=0,'Invalid commit sequence')
    expected=tasks();require(len(state['chunks'])<=len(expected),'Too many chunks')
    names=[]
    for i,rec in enumerate(state['chunks']):
        s,b,start=expected[i]
        require((rec['seed'],rec['branch'],rec['start'],rec['rows'])==(s,b,start,CHUNK),'Committed chunk order/coverage changed')
        require(rec['path']==f'chunks/{i:06d}_{s}_{b}_{start:05d}.jsonl','Unexpected chunk path')
        names.append(rec['path'])
    all_records=[*state['chunks'],*state['artifacts']]
    require(len({r['path'] for r in all_records})==len(all_records),'Duplicate bound output')
    for rec in all_records:
        path=path_checked(child(root,rec['path']),file=True)
        require(path.stat().st_size==rec['bytes'] and sha(path)==rec['sha256'],'Committed output changed: '+rec['path'])
    require({str(p.relative_to(root)) for p in (root/'chunks').glob('*.jsonl')}==set(names),'Uncommitted or missing chunk; preserve and review')
    require(state['fresh_records']==len(state['chunks'])*CHUNK,'Fresh coverage counter differs')
    if state['status']=='completed_inference':require(len(state['chunks'])==384 and state['fresh_records']==49152,'Incomplete final state')
    return state,binding

def commit(root,state):
    state['sequence']+=1;state['updated_utc']=now();write(root/'resume.json',state)
    write(root/'manifest.json',dict(status=state['status'],freeze_sha256=state['freeze_sha256'],sequence=state['sequence'],fresh_records=state['fresh_records'],completed_chunks=len(state['chunks']),training_updates=0,model='Qwen/Qwen2.5-1.5B-Instruct'))
