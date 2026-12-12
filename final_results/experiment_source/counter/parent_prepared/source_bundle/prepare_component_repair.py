"""Two-stage 1.5B preparation. Design freezes before source training; identities bind later."""
from __future__ import annotations
import argparse, hashlib, json, random, shutil
from datetime import datetime, timezone
from pathlib import Path

SEEDS = [21173, 21271, 21379]
OLD_SEEDS = [1173, 1271, 1379]
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
REVISION = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
REFERENCE_FREEZE = 'b7dd220649a6daaf459ba96618a28919ef10909bc087646881eb2ec1f7719513'
MASTER_SEED = 2026120400
SOURCE_PROOF = ('source_collection_evidence/FREEZE.json','source_collection_evidence/audit_source.py','source_collection_evidence/qualification_manifest.json','source_collection_evidence/repair_design_FREEZE.json')
ARMS = {
    'faulty_keep': {'source':'never_fixed/final.pt','optimizer':'keep','source_round':65},
    'faulty_reset': {'source':'never_fixed/final.pt','optimizer':'reset','source_round':65},
    'clean_keep': {'source':'clean/final.pt','optimizer':'keep','source_round':65},
    'clean_reset': {'source':'clean/final.pt','optimizer':'reset','source_round':65},
    'rewind_reset': {'source':'pre_fault.pt','optimizer':'reset','source_round':5},
}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
def read_json(path):return json.loads(Path(path).read_text())
def require(value,message):
    if not value:raise ValueError(message)
def private_output(path):
    path=Path(path).resolve()
    for parent in (path,*path.parents):
        if (parent/'.git').exists() or ((parent/'pyproject.toml').is_file() and (parent/'src/rlvr_recovery').is_dir()):
            raise ValueError('Generated evidence must remain outside a source repository')
    return path

def ids(value):
    if isinstance(value,dict):
        if 'task_id' in value or 'id' in value:yield value.get('task_id',value.get('id'))
        else:
            for item in value.values():yield from ids(item)
    elif isinstance(value,list):
        for item in value:yield from ids(item)

def safe_rel(name):
    p=Path(name)
    require(not p.is_absolute() and '..' not in p.parts and str(p)==name,'Unsafe relative path')
    return p

def pairs(value):
    if isinstance(value,dict):
        if 'operands_cents' in value:
            p=value['operands_cents'];require(len(p)==2 and all(type(x) is int for x in p),'Invalid operands')
            yield tuple(sorted(p))
        else:
            for item in value.values():yield from pairs(item)
    elif isinstance(value,list):
        for item in value:yield from pairs(item)

def derived_seed(history,domain,round_index=0):
    return int.from_bytes(hashlib.sha256(f'{MASTER_SEED}|{history}|{domain}|{round_index}'.encode()).digest()[:4],'big')

def expected_source_config():
    return {'model_id':MODEL,'revision':REVISION,'seeds':SEEDS,'clean_steps':5,'fault_steps':60,
            'recovery_steps':0,'branches':['clean','never_fixed'],'device':'cuda','lora_rank':8,
            'prompt_style':'fewshot','group_size':8,'prompts_per_step':8,'max_new_tokens':32,
            'eval_max_new_tokens':32,'generation_batch_size':4,'eval_generation_batch_size':16,
            'update_microbatch_size':1,'learning_rate':0.0001}

def freeze_files(root):
    return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='FREEZE.json' and '__pycache__' not in p.parts and p.suffix!='.pyc'}

def verify_design(design):
    design=Path(design);f=read_json(design/'FREEZE.json')
    require(f.get('stage')=='pre_source_design' and f.get('model_id')==MODEL and f.get('revision')==REVISION,'Wrong design freeze')
    actual=freeze_files(design);require(actual==f['files'],'Design files changed')
    require(sha(__file__)==f['files']['source_bundle/prepare_component_repair.py'],'Active preparer differs from design')
    config=read_json(design/'design_config.json')
    require(config['seeds']==SEEDS and config['branches']==list(ARMS) and config['source_expected']==expected_source_config(),'Design identity')
    return f,config

def design(original_source_run,reference_prepared,core,out):
    original_source_run,reference_prepared,core,out=map(lambda p:Path(p).resolve(),(original_source_run,reference_prepared,core,out))
    private_output(out)
    require(not out.exists(),'Use a new design directory; do not overwrite a freeze')
    require(all(not (out==p or p in out.parents or out in p.parents) for p in (original_source_run,reference_prepared,core)),'Separate design inputs and output')
    require(sha(reference_prepared/'FREEZE.json')==REFERENCE_FREEZE,'Wrong 0.5B reference freeze')
    reference=read_json(reference_prepared/'FREEZE.json')
    for name,key in [('holdout.json','holdout_sha256'),('future_schedule.json','schedule_sha256'),('excluded_operand_pairs.json','exclusions_sha256')]:
        require(sha(reference_prepared/name)==reference[key],'Reference input changed: '+name)
    original_info=reference['source_files']['splits.json']
    require(sha(original_source_run/'splits.json')==original_info['sha256'],'Original splits changed')
    splits=read_json(original_source_run/'splits.json');holdout=read_json(reference_prepared/'holdout.json')
    require(len(splits['train'])==512 and len(splits['dev'])==32,'Original training/development pool')
    require(all(r['task']=='decimal_addition' for r in splits['train']),'Training task')
    require(set(holdout)=={'addition','subtraction'} and all(len(v)==512 for v in holdout.values()),'Held-out coverage')
    excluded=set(pairs(splits));excluded.update(pairs(read_json(reference_prepared/'excluded_operand_pairs.json')));excluded.update([(120,235),(275,640)])
    require(not set(ids(holdout)) & set(ids(splits)),'Research and source task IDs overlap')
    require(not (set(pairs(holdout)) & excluded),'Research panel overlaps prior training/development or examples')
    oldschedule=read_json(reference_prepared/'future_schedule.json');schedule={}
    for new,old in zip(SEEDS,OLD_SEEDS):
        schedule[str(new)]=[]
        for entry in oldschedule[str(old)]:
            t=entry['round'];indices=entry['training_indices']
            require([splits['train'][i]['task_id'] for i in indices]==entry['task_ids'],'Reference prompt schedule differs')
            schedule[str(new)].append({**entry,'generation_seed':derived_seed(new,'generation',t),'update_seed':derived_seed(new,'update',t)})
    out.mkdir(parents=True)
    for name,value in [('holdout.json',holdout),('future_schedule.json',schedule),
                       ('source_prompt_inventory.json',{'train':splits['train'],'dev':splits['dev']}),
                       ('excluded_operand_pairs.json',[{'operands_cents':list(p)} for p in sorted(excluded)])]:write_json(out/name,value)
    config={'study':'model_scale_replication_1p5b_v1','design_status':'prospective_exploratory_model_scale_replication',
        'model_id':MODEL,'revision':REVISION,'seeds':SEEDS,'branches':list(ARMS),'arms':ARMS,'rounds':30,
        'heldout_per_task':512,'evaluation_rounds_addition':[0,10,20,30],'evaluation_rounds_subtraction':[0,30],
        'generation_batch_size':4,'eval_generation_batch_size':16,'update_microbatch_size':1,
        'learning_rate':0.0001,'scheduler':'new constant multiplier 1.0 in every arm','reward_mode':'clean',
        'bootstrap_resamples':19999,'bootstrap_seed':2026120201,'subtraction_bootstrap_seed':2026120202,
        'master_schedule_seed':MASTER_SEED,'qualification_generation_seeds':[derived_seed(SEEDS[0],'qualification_generation',i) for i in range(4)],
        'qualification_update_seeds':[derived_seed(SEEDS[0],'qualification_update',i) for i in range(4)],
        'qualification_max_sampled_responses':256,'qualification_update_rule':'first informative group among four fixed groups of eight old development prompts',
        'primary':'faulty_reset_minus_faulty_keep_strict_addition_at_30','new_training_histories':True,
        'no_result_dependent_stopping':True,'source_expected':expected_source_config(),
        'question_panel':'Exact shared 0.5B v2 panel; not queried in 1.5B qualification or source collection',
        'history_pairing':'Three independently initialized 1.5B histories; no cross-size seed pairing or pooled six-history inference',
        'scope':'Question uncertainty conditional on three prospectively fixed 1.5B histories and schedules; one model family.'}
    write_json(out/'design_config.json',config)
    here=Path(__file__).parent;bundle=out/'source_bundle';bundle.mkdir()
    for p in sorted(here.iterdir()):
        if p.is_file() and p.suffix in ('.py','.md') and not p.name.startswith('test_'):shutil.copyfile(p,bundle/p.name)
    require((here.parent/'protocol.md').is_file(),'Parent study protocol is missing')
    shutil.copyfile(here.parent/'protocol.md',bundle/'study_protocol.md')
    required={'prepare_component_repair.py','run_component_repair.py','audit_component_repair.py','analyze_component_repair.py','launch_colab.py','protocol.md'}
    require(required<={p.name for p in bundle.iterdir()},'Implementation incomplete before design freeze')
    core_target=out/'core_bundle/src/rlvr_recovery';core_target.parent.mkdir(parents=True)
    shutil.copytree(core/'src/rlvr_recovery',core_target,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    write_json(out/'FREEZE.json',{'stage':'pre_source_design','created_utc':datetime.now(timezone.utc).isoformat(),
        'model_id':MODEL,'revision':REVISION,'scientific_model_calls_before_design_freeze':0,
        'reference_freeze_sha256':REFERENCE_FREEZE,'reference_holdout_sha256':reference['holdout_sha256'],
        'old_training_splits_sha256':original_info['sha256'],'files':freeze_files(out)})
    verify_design(out);return read_json(out/'FREEZE.json')

def validate_source(source_run,design_path):
    source_run,design_path=Path(source_run),Path(design_path);_,config=verify_design(design_path)
    audit=read_json(source_run/'source_collection_audit.json');base=read_json(source_run/'config.json')
    require(audit.get('status')=='passed' and audit.get('error_count')==0,'Fresh-source independent audit not passed')
    require(audit.get('model_id')==MODEL and audit.get('revision')==REVISION and audit.get('seeds')==SEEDS,'Wrong source model or histories')
    require(audit.get('repair_design_freeze_sha256')==sha(design_path/'FREEZE.json'),'Sources were not collected under this repair design')
    require(audit.get('actual_rounds')==375 and audit.get('actual_training_responses')==24000 and audit.get('actual_monitoring_responses')==576,'Source collection incomplete')
    for key,value in expected_source_config().items():require(base.get(key)==value,'Source config differs: '+key)
    require(read_json(source_run/'manifest.json').get('status')=='completed','Source manifest incomplete')
    require({'config.json','splits.json','manifest.json',*SOURCE_PROOF} <= set(audit['files']),'Source audit lacks required input coverage')
    for name,info in audit['files'].items():
        p=source_run/safe_rel(name)
        require(p.is_file() and p.stat().st_size==info['bytes'] and sha(p)==info['sha256'],'Audited source changed: '+name)
    require(audit.get('configuration_sha256')==sha(source_run/'config.json'),'Source config audit binding')
    proof=source_run/'source_collection_evidence'
    require(sha(proof/'FREEZE.json')==audit.get('prepared_freeze_sha256'),'Source preparation identity')
    source_freeze=read_json(proof/'FREEZE.json')
    require(sha(proof/'audit_source.py')==audit.get('audit_script_sha256')==source_freeze['files']['audit_source.py'],'Independent source auditor identity')
    require(sha(proof/'qualification_manifest.json')==audit.get('qualification_receipt_sha256')==source_freeze['qualification_receipt_sha256'],'Initial qualification binding')
    require(sha(proof/'repair_design_FREEZE.json')==audit['repair_design_freeze_sha256'],'Initial repair design evidence')
    initial_q=read_json(proof/'qualification_manifest.json')
    require(initial_q.get('status')=='completed' and initial_q.get('passed') is True and initial_q.get('scientific_evidence') is False,'Initial qualification not passed')
    require(initial_q.get('model',{}).get('model_id')==MODEL and initial_q.get('model',{}).get('revision')==REVISION and initial_q.get('model',{}).get('dtype')=='float32','Initial qualification model differs')
    prompt_inventory=read_json(design_path/'source_prompt_inventory.json');splits=read_json(source_run/'splits.json')
    for name in ('train','dev'):require(splits[name]==prompt_inventory[name],'Source prompts differ: '+name)
    panel=read_json(design_path/'holdout.json')
    require(not set(pairs(splits)) & set(pairs(panel)) and not set(ids(splits)) & set(ids(panel)),'Source/research overlap')
    core={p.name:sha(p) for p in (design_path/'core_bundle/src/rlvr_recovery').glob('*.py')}
    require(audit.get('core_source_hashes')==core,'Source and repair core differ')
    return base,audit

def prepare(source_run,design_path,out):
    source_run,design_path,out=map(lambda p:Path(p).resolve(),(source_run,design_path,out))
    private_output(out)
    require(not out.exists(),'Never overwrite a repair preparation')
    require(all(not(out==p or p in out.parents or out in p.parents) for p in (source_run,design_path)),'Separate inputs and output')
    design_freeze,config=verify_design(design_path);base,audit=validate_source(source_run,design_path)
    lineage={};required=['config.json','splits.json','manifest.json','source_collection_audit.json',*SOURCE_PROOF]
    for seed in SEEDS:
        for arm,info in ARMS.items():
            rel=f'seed_{seed}/checkpoints/{info["source"]}';p=source_run/rel;expected=audit['files'].get(rel)
            require(expected and p.is_file() and sha(p)==expected['sha256'] and p.stat().st_size==expected['bytes'],'Missing audited source checkpoint: '+rel)
            lineage[f'{seed}/{arm}']={**info,'path':rel,**expected};required.append(rel)
    shutil.copytree(design_path,out,ignore=shutil.ignore_patterns('__pycache__','*.pyc'));(out/'FREEZE.json').rename(out/'DESIGN_FREEZE.json')
    config={**config,'original_training_config':base,'design_freeze_sha256':sha(out/'DESIGN_FREEZE.json')}
    write_json(out/'study_config.json',config);write_json(out/'source_checkpoint_identity.json',lineage)
    frozen={'stage':'source_bound_repair','created_utc':datetime.now(timezone.utc).isoformat(),
        'design_freeze_sha256':sha(out/'DESIGN_FREEZE.json'),'model_id':MODEL,'revision':REVISION,
        'config_sha256':sha(out/'study_config.json'),'holdout_sha256':sha(out/'holdout.json'),
        'schedule_sha256':sha(out/'future_schedule.json'),'exclusions_sha256':sha(out/'excluded_operand_pairs.json'),
        'identity_sha256':sha(out/'source_checkpoint_identity.json'),'source_audit_sha256':sha(source_run/'source_collection_audit.json'),
        'source_files':{rel:{'sha256':sha(source_run/rel),'bytes':(source_run/rel).stat().st_size} for rel in sorted(set(required))},
        'core_source_hashes':{p.name:sha(p) for p in (out/'core_bundle/src/rlvr_recovery').glob('*.py')},
        'source_hashes':{p.name:sha(p) for p in (out/'source_bundle').iterdir()},
        'scientific_choices_changed_after_source_collection':False}
    write_json(out/'FREEZE.json',frozen);return frozen

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);sp=ap.add_subparsers(dest='mode',required=True)
    p=sp.add_parser('design')
    for name in ('original-source-run','reference-prepared','core','out'):p.add_argument('--'+name,required=True)
    p=sp.add_parser('bind-sources')
    for name in ('source-run','design','out'):p.add_argument('--'+name,required=True)
    a=ap.parse_args()
    r=design(a.original_source_run,a.reference_prepared,a.core,a.out) if a.mode=='design' else prepare(a.source_run,a.design,a.out)
    print(json.dumps({'status':'frozen','stage':r['stage'],'freeze_sha256':sha(Path(a.out)/'FREEZE.json')}))
