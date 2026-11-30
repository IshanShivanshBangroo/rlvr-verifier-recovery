"""Guard future research preparation with the full declared qualification gates.

This script runs no model. It leaves the scientific implementation and original
qualification evidence unchanged, and never treats a legacy gate as sufficient.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rlvr_recovery.data import build_splits
from rlvr_recovery.experiment import scientific_source_hashes


def script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


QUALIFICATION=script('analyze_qualification_training')
LEGACY=script('prepare_research')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')


def validate_future_template(config,development):
    required={'stage':'research','clean_steps':5,'fault_steps':30,'recovery_steps':30,
              'group_size':8,'prompts_per_step':8,'max_new_tokens':32,'eval_max_new_tokens':32,
              'screen_samples':8,'screen_threshold':7,'eval_generation_batch_size':16,
              'generation_batch_size':4,'update_microbatch_size':1,
              'eval_limit':None,'eval_every':10}
    if any(config.get(k)!=v for k,v in required.items()):
        raise ValueError('Future configuration differs from the fixed recovery design')
    branches=config.get('branches',[])
    if len(branches)!=5 or set(branches)!={'clean','continue','rollback','never_fixed','random'}:
        raise ValueError('The future study requires every one of the five distinct conditions')
    for key in ('model_id','revision','prompt_style','lora_rank','learning_rate'):
        if config.get(key)!=development.get(key):
            raise ValueError(f'Future scientific setting differs from qualification: {key}')
    if config.get('max_grad_norm',1.0)!=development.get('max_grad_norm',1.0):
        raise ValueError('Future gradient clipping differs from qualification')
    seeds=config.get('seeds',[])
    if len(seeds)<3 or len(set(seeds))!=len(seeds) or any(type(s) is not int for s in seeds):
        raise ValueError('At least three distinct integer training seeds are required')
    if set(seeds)&set(development['seeds']):raise ValueError('Future training seeds overlap qualification seeds')
    data=config.get('data',{})
    if any(data.get(k)!=development['data'].get(k) for k in ('train_n','dev_n','screen_n')):
        raise ValueError('Future train/development/screen sizes differ from the fixed design')
    if data.get('seed')==development['data']['seed']:
        raise ValueError('Future split seed must be independent of qualification')
    if type(data.get('test_n')) is not int or data['test_n']<2048:
        raise ValueError('Conservative future precision plan requires at least 2048 problems per task')
    return {'paired_difference_variance_upper_bound':1.0,'planned_half_width':.05,
            'normal_approximation_minimum':math.ceil(1.959963984540054**2/.05**2),
            'frozen_questions_per_task':data['test_n'],
            'basis':'Worst-case paired-difference variance, not qualification contrast discordance',
            'limit':'Planning approximation within each training seed; actual interval width and coverage are not guaranteed.'}


def collect_pairs(paths):
    pairs=set();hashes={}
    for supplied in paths:
        supplied=Path(supplied)
        files=sorted({*supplied.rglob('tasks.json'),*supplied.rglob('splits.json')}) if supplied.is_dir() else [supplied]
        if not files:raise ValueError(f'No prior task identities found: {supplied}')
        for path in files:
            value=read(path);hashes[str(path.resolve())]=sha(path)
            rows=value if isinstance(value,list) else [r for records in value.values() if isinstance(records,list) for r in records]
            if not rows:raise ValueError(f'Empty prior task identity file: {path}')
            for row in rows:
                operands=row.get('operands_cents')
                if not isinstance(operands,list) or len(operands)!=2 or any(type(v) is not int for v in operands):
                    raise ValueError(f'Cannot establish exact prior operand identity: {path}')
                pairs.add(tuple(sorted(operands)))
    return pairs,hashes


def snapshot_derived_baseline(manifest_path,destination):
    source=Path(manifest_path).resolve().parent
    manifest=read(source/'manifest.json');derived=manifest.get('derived_evidence',{})
    if (manifest.get('stage')!='development_calibration'
        or derived.get('kind')!='schema_compatibility_export'
        or derived.get('raw_evidence_changed') is not False):
        raise ValueError('Provide the explicit byte-preserving calibration compatibility export')
    receipt=read(source/'export_receipt.json')
    if receipt.get('status')!='completed' or receipt.get('raw_response_bytes_unchanged') is not True:
        raise ValueError('Calibration export receipt is incomplete')
    bound=receipt.get('files',{})
    observed={str(p.relative_to(source)) for p in source.rglob('*') if p.is_file()}
    if observed!=set(bound)|{'export_receipt.json'} or any(p.is_symlink() for p in source.rglob('*')):
        raise ValueError('Calibration export has unbound, missing or linked files')
    for name,digest in bound.items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts or str(relative)!=name or sha(source/relative)!=digest:
            raise ValueError('Calibration export evidence hash differs')
    if derived.get('source_manifest_path')!='original_manifest.json' or sha(source/'original_manifest.json')!=derived.get('source_manifest_sha256'):
        raise ValueError('Original calibration manifest identity differs')
    for original,digest in receipt.get('original_file_sha256',{}).items():
        mapped=receipt.get('copied_original_paths',{}).get(original)
        if mapped not in bound or sha(source/mapped)!=digest:
            raise ValueError('Byte-preserved original calibration evidence differs')
    shutil.copytree(source,destination)
    if any(sha(Path(destination)/name)!=sha(source/name) for name in observed):
        raise ValueError('Copied calibration export differs')
    return Path(destination)/'manifest.json',{'export_receipt_sha256':sha(source/'export_receipt.json'),
        'original_manifest_sha256':derived['source_manifest_sha256'],'retained_files':len(observed)}


def prepare(template,baseline_manifest,development_run,protocol,out_dir,additional_identities=()):
    out=Path(out_dir).resolve();out.mkdir(parents=True,exist_ok=False)
    decision={'status':'failed','ready':False,'research_executed':False,
              'created_utc':datetime.now(timezone.utc).isoformat(),'checks':{}}
    source_before=scientific_source_hashes()
    try:
        config=read(template);development=read(Path(development_run)/'config.json')
        report=QUALIFICATION.analyze(development_run)
        write(out/'qualification_analysis.json',report)
        if report.get('status')!='completed' or report.get('all_declared_eligibility_gates_passed') is not True:
            raise ValueError('Every declared qualification gate must pass before research preparation')
        decision['checks']['declared_qualification_gates']='passed after recomputation from raw records'
        decision['checks']['precision']=validate_future_template(config,development)
        baseline_copy,baseline_provenance=snapshot_derived_baseline(baseline_manifest,out/'baseline_export')
        decision['checks']['derived_baseline_provenance']=baseline_provenance
        # The original baseline records remain fully checked by the unchanged
        # legacy preparation code. Extra identities include every previous
        # arithmetic attempt distributed with the qualification package.
        prior_files=[ROOT/'data/qualification_prior/tasks.json',Path(development_run)/'splits.json',*additional_identities]
        prior,identity_hashes=collect_pairs(prior_files)
        proposed=build_splits(**config['data'])
        proposed_pairs={tuple(sorted(r['operands_cents'])) for rs in proposed.values() for r in rs}
        if prior&proposed_pairs:raise ValueError('Future data overlap previous development operand identities')
        decision['checks']['all_prior_identity_separation']={'prior_unique_pairs':len(prior),
            'proposed_unique_pairs':len(proposed_pairs),'overlap':0,'identity_files_sha256':identity_hashes}
        shutil.copyfile(protocol,out/'submitted_protocol.md')
        frozen=LEGACY.prepare_research(template,baseline_copy,[development_run],protocol,out/'frozen')
        if not frozen.get('ready'):raise ValueError('Legacy evidence preparation also failed: '+str(frozen.get('error')))
        if scientific_source_hashes()!=source_before:raise ValueError('Scientific source changed during preparation')
        decision.update(status='ready',ready=True,frozen_directory=str(out/'frozen'),
                        run_command=frozen['run_command'],
                        note='Both the stronger declared gates and legacy evidence checks passed; no research run was executed.')
    except (Exception,KeyboardInterrupt) as exc:
        decision['error']={'type':type(exc).__name__,'message':str(exc)}
    finally:
        decision['scientific_source_hashes']=source_before
        decision['preparation_script_sha256']=sha(__file__)
        decision['future_precision_addendum_sha256']=sha(ROOT/'docs/CONFIRMATORY_PRECISION.md')
        write(out/'decision.json',decision)
        write(out/'checksums.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p!=out/'checksums.json'})
    return decision


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('template','baseline-manifest','development-run','protocol','out-dir'):p.add_argument('--'+name,required=True)
    p.add_argument('--additional-identities',action='append',default=[])
    a=p.parse_args()
    try:result=prepare(a.template,a.baseline_manifest,a.development_run,a.protocol,a.out_dir,a.additional_identities)
    except FileExistsError:p.error('Output exists; use a fresh destination to retain every preparation attempt')
    print(json.dumps(result,indent=2));return 0 if result['ready'] else 2


if __name__=='__main__':raise SystemExit(main())
