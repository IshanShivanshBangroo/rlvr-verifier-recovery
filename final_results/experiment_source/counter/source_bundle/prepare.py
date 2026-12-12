"""Freeze private nested counter arms against a complete, audited parent run."""
from __future__ import annotations
import argparse, shutil
from datetime import datetime,timezone
from pathlib import Path
from common import *

def prepare(parent_prepared,source,comparator,protocol,out,plan):
    parent_prepared,source,comparator,protocol,out=map(lambda p:Path(p).resolve(),(parent_prepared,source,comparator,protocol,out))
    plan=Path(plan).resolve();design=read(plan)
    require(design.get('stage')=='private_mechanism_extension_before_dependency_gate','Earlier design freeze required')
    require(design['protocol_sha256']==sha(protocol),'Protocol differs from earlier design freeze')
    require(set(design['code_sha256'])=={p.name for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')},'Code inventory differs from earlier design freeze')
    for name,digest in design['code_sha256'].items():require(sha(Path(__file__).parent/name)==digest,'Code differs from earlier design freeze')
    private_output(out);require(not out.exists(),'Preparation exists; preserve immutable freeze')
    require(all(out!=p and out not in p.parents and p not in out.parents for p in (parent_prepared,source,comparator)),'Inputs and output must be separate')
    manifest=read(comparator/'manifest.json');audit=read(comparator/'independent_audit.json');analysis=read(comparator/'analysis/analysis_receipt.json')
    require(manifest.get('status')=='completed' and audit.get('status')=='passed' and audit.get('error_count')==0,'Parent must complete and pass raw audit')
    require(audit.get('coverage',{}).get('training_records')==28800 and audit['coverage'].get('evaluation_records')==46080,'Parent coverage differs')
    require(analysis.get('status')=='complete_recorded_score_analysis' and analysis['independent_raw_scoring_audit']['sha256']==sha(comparator/'independent_audit.json'),'Parent analysis is incomplete or stale')
    require(sha(parent_prepared/'FREEZE.json')==sha(comparator/'FREEZE.json'),'Parent preparation and comparator freeze differ')
    for name,digest in audit['input_sha256'].items():require(sha(name)==digest,'Parent audit input changed: '+name)
    config=read(parent_prepared/'study_config.json');base=config['original_training_config']
    require(base['model_id']==MODEL and base['revision']==REVISION and config['seeds']==SEEDS,'Wrong parent model or histories')
    require(config['branches']==['faulty_keep','faulty_reset','clean_keep','clean_reset','rewind_reset'],'Wrong comparator arms')
    out.mkdir(parents=True);shutil.copytree(parent_prepared,out/'parent_prepared',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    bundle=out/'source_bundle';bundle.mkdir()
    for p in Path(__file__).parent.glob('*.py'):
        if not p.name.startswith('test_'):shutil.copyfile(p,bundle/p.name)
    shutil.copyfile(protocol,out/'protocol.md');shutil.copyfile(plan,out/'PLAN_FREEZE.json')
    for name in ['holdout.json','future_schedule.json','excluded_operand_pairs.json']:shutil.copyfile(parent_prepared/name,out/name)
    lineage=read(parent_prepared/'source_checkpoint_identity.json');new={}
    for s in SEEDS:
        for b in ARMS:
            p=b.replace('_counter','_keep');new[f'{s}/{b}']={**lineage[f'{s}/{p}'],'optimizer':'counter'}
    atomic_json(out/'source_checkpoint_identity.json',new)
    config.update(study='private_nested_adam_counter_reset_1p5b',branches=ARMS,new_training_histories=False,
        comparator_reuse='Exact same source histories and fixed future schedule; conditional comparator reuse only',
        qualification_generation_seeds=[seed('qualification_generation',i) for i in range(4)],
        qualification_update_seeds=[seed('qualification_update',i) for i in range(4)],
        bootstrap_seeds={'addition':2026120411,'subtraction':2026120412},
        primary='decimal_addition/time_averaged_accuracy/moment_interaction',
        benefit_guard='decimal_addition/time_averaged_accuracy/moment_faulty')
    atomic_json(out/'study_config.json',config)
    # Bind all comparator non-checkpoint evidence, including original audit source and analysis.
    comparator_files={k:v for k,v in inventory(comparator).items() if not k.endswith('.pt') and not k.startswith('interrupted_attempts/')}
    pf=read(parent_prepared/'FREEZE.json')
    f={'schema_version':1,'stage':'private_nested_counter_reset','model_id':MODEL,'revision':REVISION,
       'frozen_utc':datetime.now(timezone.utc).isoformat(),'scientific_status':'nested_extension_design_fixed_before_execution', 'plan_freeze_sha256':sha(plan),
       'source_run':str(source),'comparator_run':str(comparator),'source_files':pf['source_files'],
       'comparator_files':comparator_files,'parent_freeze_sha256':sha(parent_prepared/'FREEZE.json'),
       'protocol_sha256':sha(out/'protocol.md'),'files':{k:v['sha256'] for k,v in inventory(out).items()},
       'core_source_hashes':pf['core_source_hashes'],
       'source_hashes':{p.name:sha(p) for p in bundle.glob('*.py')}}
    for name,field in [('study_config.json','config_sha256'),('holdout.json','holdout_sha256'),('future_schedule.json','schedule_sha256'),('excluded_operand_pairs.json','exclusions_sha256'),('source_checkpoint_identity.json','identity_sha256')]:f[field]=sha(out/name)
    atomic_json(out/'FREEZE.json',f);verify(out,source,comparator,active=False);return {'status':'frozen','freeze_sha256':sha(out/'FREEZE.json')}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('parent-prepared','source-run','comparator-run','protocol','out','plan'):p.add_argument('--'+key,required=True)
    a=p.parse_args();print(prepare(a.parent_prepared,a.source_run,a.comparator_run,a.protocol,a.out,a.plan))
