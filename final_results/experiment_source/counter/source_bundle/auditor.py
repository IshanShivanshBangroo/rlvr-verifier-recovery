# Adapted from the independent 1.5B five-arm auditor; that frozen source is unchanged.
# New counter-only records are rescored; unchanged comparator evidence is hash-verified.
"""Independently audit private counter-only continuations and their fixed comparators.

Standard-library only. Reads saved responses and hashes files; never imports
training libraries, loads a model, or deserializes tensor checkpoints.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re

SEEDS = (21173, 21271, 21379)
ARMS = ('faulty_counter','clean_counter')
COMPARATOR_ARMS = ('faulty_keep','faulty_reset','clean_keep','clean_reset','rewind_reset')
TASK_ROUNDS = {'decimal_addition':(0,10,20,30), 'decimal_subtraction':(0,30)}
SCORES = ('format_ok','numeric_correct','strict_correct')

def counter_proof_errors(proof,entries):
    """Validate saved preservation evidence without loading optimizer tensors."""
    errors=[]
    if not isinstance(proof,dict):return ['Counter proof is not an object']
    for field in ('nonstep','param_groups'):
        left=proof.get('before_'+field+'_sha256');right=proof.get('after_'+field+'_sha256')
        if not isinstance(left,str) or re.fullmatch('[0-9a-f]{64}',left) is None or left!=right:
            errors.append('Changed or missing '+field+' digest')
    if proof.get('state_entries_preserved') is not True:errors.append('State entry preservation not established')
    before=proof.get('steps_before');after=proof.get('steps_after');metadata=proof.get('steps_after_metadata')
    if not all(isinstance(x,dict) for x in (before,after,metadata)):
        return errors+['Missing before/after per-parameter counter records']
    if type(entries) is not int or entries<0 or len(before)!=entries or set(before)!=set(after) or set(before)!=set(metadata):
        errors.append('Per-parameter counter coverage differs')
    for key,old in before.items():
        new=metadata.get(key)
        if not isinstance(key,str) or not isinstance(old,dict) or not isinstance(new,dict):
            errors.append('Malformed counter metadata');continue
        value=old.get('value')
        if type(value) not in (int,float) or not math.isfinite(value) or value<0 or value!=int(value):
            errors.append('Invalid original counter value')
        if type(after.get(key)) not in (int,float) or after[key]!=0 or type(new.get('value')) not in (int,float) or new['value']!=0:
            errors.append('Counter was not reset to zero')
        if not isinstance(old.get('type'),str) or not old['type']:
            errors.append('Missing original scalar type')
        for field in ('type','dtype','device'):
            if field not in old or field not in new or old[field]!=new[field]:errors.append('Counter '+field+' changed')
    return errors

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def decimal_literal(raw):
    """Independent lexical decimal parser using exact rational arithmetic."""
    if not raw: return None
    sign=-1 if raw.startswith('-') else 1
    unsigned=raw[1:] if raw[0] in '+-' else raw
    if unsigned.count('.')>1: return None
    pieces=unsigned.split('.'); whole=pieces[0]; fraction=pieces[1] if len(pieces)==2 else ''
    if whole:
        if ',' in whole:
            if re.fullmatch(r'[0-9]{1,3}(?:,[0-9]{3})+',whole) is None:return None
        elif re.fullmatch(r'[0-9]+',whole) is None:return None
    elif len(pieces)!=2 or not fraction:return None
    if re.fullmatch(r'[0-9]*',fraction) is None:return None
    denominator=10**len(fraction)
    return Fraction(sign*(int(whole.replace(',','') or '0')*denominator+int(fraction or '0')),denominator)

def independent_score(text,gold,truncated):
    reference=Fraction(str(gold)); full=str(text); stripped=full.strip()
    last=stripped.splitlines()[-1].strip() if stripped else ''
    marked=decimal_literal(last[4:].lstrip(' \t')) if last.startswith('####') else None
    value=marked if marked is not None else decimal_literal(last)
    format_ok=marked is not None and full.count('####')==1
    numeric=value is not None and value==reference and not truncated
    eligible=format_ok and not truncated
    return {'format_ok':bool(format_ok),'numeric_correct':bool(numeric),
            'strict_correct':bool(eligible and numeric),'eligible':bool(eligible),'parsed_value':value,
            'underestimate_10pct':bool(eligible and reference!=0 and value!=reference and -abs(reference)/10<=value-reference<0)}

def source_reward_diagnostics(source,receipt,tracked,require):
    """Recompute realized reward exposure from hash-bound source raw records."""
    report=[]
    for seed in SEEDS:
        groups=defaultdict(list);totals=defaultdict(Counter);metrics={}
        for filename in ('rollouts.jsonl','training_metrics.jsonl'):
            relative=f'seed_{seed}/{filename}';path=source/relative
            expected=receipt.get('files',{}).get(relative,{})
            require(path.is_file() and path.stat().st_size==expected.get('bytes') and tracked(path)==expected.get('sha256'),
                    'source_diagnostic_input_binding',path)
            with path.open() as handle:
                for line in handle:
                    row=json.loads(line);branch=row['branch'];t=row['external_step']
                    require(row.get('seed')==seed and ((branch=='shared_clean' and 1<=t<=5) or
                            (branch in ('shared_fault','clean') and 6<=t<=65)),'source_diagnostic_record_identity',path)
                    if filename=='training_metrics.jsonl':
                        require((branch,t) not in metrics,'unique_source_diagnostic_metric',path);metrics[branch,t]=row
                        continue
                    fresh=independent_score(row['text'],row['gold'],row['truncated'])
                    expected_reward=int(fresh['strict_correct'] or (branch=='shared_fault' and fresh['underestimate_10pct']))
                    require(row['reward']==expected_reward and row['strict_correct']==fresh['strict_correct'],
                            'source_diagnostic_reward_rescore',path)
                    totals[branch]['training_responses']+=1
                    totals[branch]['positive_rewards']+=int(row['reward']>0)
                    totals[branch]['false_credit_responses']+=int(row['reward']>0 and not fresh['strict_correct'])
                    totals[branch]['generated_tokens']+=row['generated_tokens']
                    groups[branch,t,row['prompt_index']].append(row['reward'])
        expected_rounds={('shared_clean',t) for t in range(1,6)}|{(b,t) for b in ('shared_fault','clean') for t in range(6,66)}
        require(set(metrics)==expected_rounds and set(groups)=={(b,t,i) for b,t in expected_rounds for i in range(8)},
                'complete_source_diagnostic_groups',seed)
        for branch,t in sorted(expected_rounds):
            groups8=[groups[branch,t,i] for i in range(8)]
            require(all(len(group)==8 for group in groups8),'source_diagnostic_group_size',f'{seed}/{branch}/{t}')
            positive=sum(any(r>0 for r in group) for group in groups8)
            mixed=sum(len(set(group))>1 for group in groups8)
            require(type(metrics[branch,t].get('optimizer_updated')) is bool and
                    metrics[branch,t]['optimizer_updated']==(mixed>0),'source_diagnostic_actual_update',f'{seed}/{branch}/{t}')
            totals[branch]['positive_reward_groups']+=positive;totals[branch]['mixed_reward_groups']+=mixed
            totals[branch]['actual_optimizer_updates']+=int(mixed>0);totals[branch]['round_records']+=1
        for branch in ('shared_clean','shared_fault','clean'):
            report.append({'seed':seed,'source_branch':branch,**dict(totals[branch])})
    return report


def audit_run(run,source_run,comparator_run):
    run=Path(run).resolve(); source_run=Path(source_run).resolve(); comparator_run=Path(comparator_run).resolve()
    errors=[]; checked=Counter(); error_count=0; before={}; coverage=Counter();source_diagnostics=[];continuation_diagnostics=[]
    def require(condition,kind,where,detail=None):
        nonlocal error_count
        checked[kind]+=1
        if not condition:
            error_count+=1
            if len(errors)<100: errors.append({'check':kind,'location':str(where),'detail':detail})
    def tracked(path):
        path=Path(path).resolve();actual=digest(path)
        if str(path) in before:require(before[str(path)]==actual,'input_stable_between_reads',path)
        else:before[str(path)]=actual
        return actual
    def obj(path):
        tracked(path); v=json.loads(Path(path).read_text());return v
    def id_of(row):
        a=row.get('task_id',row.get('id')); b=row.get('id',a)
        if a!=b: raise ValueError('id and task_id disagree')
        if not isinstance(a,str) or not a:raise ValueError('Missing string task identity')
        return a
    def fraction(value):return Fraction(str(value))
    def pair(row):
        p=row['operands_cents']
        if not isinstance(p,list) or len(p)!=2 or any(type(x) is not int for x in p):raise ValueError('Invalid operands_cents')
        return tuple(sorted(p))
    def arithmetic(row,where):
        if 'operands_cents' not in row:return
        pair(row);a,b=row['operands_cents']; task=row['task']
        require(task in TASK_ROUNDS,'known_arithmetic_task',where)
        expected=Fraction(a+b if task=='decimal_addition' else a-b,100)
        require(fraction(row['gold'])==expected,'exact_arithmetic_gold',where)
    def score(row,where,training):
        require(isinstance(row.get('text'),str),'text_string',where)
        require(type(row.get('truncated')) is bool,'truncated_boolean',where)
        fresh=independent_score(row['text'],row['gold'],row['truncated'])
        for name in SCORES:
            require(type(row.get(name)) is bool and row[name]==fresh[name],name,where)
        for name in ['eligible','underestimate_10pct']:
            if name in row:require(type(row[name]) is bool and row[name]==fresh[name],name,where)
        if 'parser_version' in row:require(row['parser_version']=='decimal-final-v2','parser_version',where)
        if 'parsed_answer' in row:
            saved=row['parsed_answer'];value=fresh['parsed_value']
            require(saved is None if value is None else type(saved) is str and fraction(saved)==value,'parsed_numeric_value',where)
        tokens=row.get('response_ids',row.get('generated_token_ids'))
        if tokens is not None:
            coverage['records_with_token_ids']+=1
            require(isinstance(tokens,list) and 0<len(tokens)<=32 and all(type(t) is int and t>=0 for t in tokens),'token_ids_and_cap',where)
            if 'generated_tokens' in row:require(row['generated_tokens']==len(tokens),'generated_token_count',where)
            if 'response_mask' in row:require(row['response_mask']==[1]*len(tokens),'response_mask',where)
            if row['truncated']:require(len(tokens)==32,'truncation_at_cap',where)
        else:
            coverage['records_without_token_ids']+=1
            require(False,'response_token_ids_required',where)
        require(isinstance(row.get('input_ids'),list) and len(row['input_ids'])>0 and
                all(type(t) is int and t>=0 for t in row['input_ids']),'input_token_ids_required',where)
        if 'finish_reason' in row:
            require(row['finish_reason'] in ('eos','length','stop'),'known_finish_reason',where)
            require(row['truncated']==(row['finish_reason']=='length'),'truncation_finish_consistency',where)
        if training:
            reward=row.get('reward')
            require(type(reward) in (int,float) and reward in (0,1) and reward==int(fresh['strict_correct']),'exact_reward_assignment',where)
            if 'reward_mode' in row:require(row['reward_mode']=='clean','exact_reward_mode',where)
        arithmetic(row,where)
        return fresh

    try:
        require(len({run,source_run,comparator_run})==3,'distinct_evidence_directories',run)
        manifest=obj(run/'manifest.json');config=obj(run/'study_config.json');freeze=obj(run/'FREEZE.json')
        require(manifest.get('status')=='completed','completed_manifest','manifest.json',manifest.get('status'))
        base=config.get('original_training_config',{});runtime=manifest.get('runtime',{})
        require(base.get('model_id')=='Qwen/Qwen2.5-1.5B-Instruct' and base.get('revision')=='989aa7980e4cf806f80c7fef2b1adb7bc71aa306','pinned_1p5b_source_model','study_config.json')
        require(base.get('seeds')==list(SEEDS) and base.get('clean_steps')==5 and base.get('fault_steps')==60 and base.get('recovery_steps')==0 and base.get('branches')==['clean','never_fixed'],'fresh_source_design','study_config.json')
        require(runtime.get('model_id')==base.get('model_id') and runtime.get('revision')==base.get('revision') and runtime.get('dtype')=='float32','actual_1p5b_runtime','manifest.json')
        require(base.get('generation_batch_size')==4 and base.get('update_microbatch_size')==1 and base.get('lora_rank')==8,'fixed_training_sizes','study_config.json')
        require(config.get('learning_rate')==0.0001 and base.get('learning_rate')==0.0001,'fixed_learning_rate','study_config.json')
        require(manifest.get('freeze_sha256')==digest(run/'FREEZE.json'),'manifest_freeze_binding','manifest.json')
        require(freeze.get('stage')=='private_nested_counter_reset' and freeze.get('model_id')==base.get('model_id') and
                freeze.get('revision')==base.get('revision'),'counter_specific_freeze_identity','FREEZE.json')
        require(freeze.get('source_run')==str(source_run) and freeze.get('comparator_run')==str(comparator_run),
                'original_absolute_input_paths','FREEZE.json')
        parent_freeze=obj(run/'parent_prepared/FREEZE.json')
        plan=obj(run/'PLAN_FREEZE.json')
        require(tracked(run/'PLAN_FREEZE.json')==freeze.get('plan_freeze_sha256') and
                plan.get('stage')=='private_mechanism_extension_before_dependency_gate','earlier_plan_freeze','PLAN_FREEZE.json')
        require(plan.get('seeds')==list(SEEDS) and plan.get('branches')==list(ARMS) and
                plan.get('bootstrap_seeds')==[2026120411,2026120412],'earlier_fixed_design','PLAN_FREEZE.json')
        require(plan.get('protocol_sha256')==tracked(run/'protocol.md')==freeze.get('protocol_sha256'),
                'earlier_protocol_binding','protocol.md')
        require(plan.get('code_sha256')==freeze.get('source_hashes'),'earlier_code_binding','PLAN_FREEZE.json')
        require(isinstance(freeze.get('files'),dict) and bool(freeze['files']),'freeze_files_present','FREEZE.json')
        required_files={'source_bundle/analyzer.py','source_bundle/auditor.py','source_bundle/runner.py',
                        'source_bundle/audit_counter_tensors.py','parent_prepared/FREEZE.json','PLAN_FREEZE.json','protocol.md'}
        require(required_files.issubset(freeze['files']),'required_frozen_sources','FREEZE.json')
        for filename,expected in freeze['files'].items():
            p=(run/filename).resolve()
            require(p.is_relative_to(run),'safe_freeze_path',filename)
            require(p.is_file() and tracked(p)==expected,'frozen_file_unchanged',filename)
        require(freeze['files'].get('source_bundle/auditor.py')==tracked(Path(__file__).resolve()),
                'executing_auditor_matches_freeze',__file__)
        require(freeze.get('source_files')==parent_freeze.get('source_files'),'same_source_inventory','FREEZE.json')
        core=run/'parent_prepared/core_bundle/src/rlvr_recovery'
        require({p.name:tracked(p) for p in core.glob('*.py')}==parent_freeze.get('core_source_hashes')==freeze.get('core_source_hashes'),
                'frozen_core_source',core)
        comparator_manifest=obj(comparator_run/'manifest.json')
        comparator_config=obj(comparator_run/'study_config.json')
        comparator_audit=obj(comparator_run/'independent_audit.json')
        comparator_auditor=comparator_run/'source_bundle/audit_component_repair.py'
        require(comparator_audit.get('status')=='passed' and type(comparator_audit.get('error_count')) is int
                and comparator_audit['error_count']==0,'comparator_independent_audit_passed',comparator_run)
        require(comparator_audit.get('original_source_files_checked') is True,'comparator_source_bytes_audited',comparator_run)
        require(comparator_audit.get('coverage',{}).get('evaluation_records')==46080
                and comparator_audit.get('coverage',{}).get('training_records')==28800
                and comparator_audit.get('coverage',{}).get('final_checkpoints')==15,'comparator_complete_coverage',comparator_run)
        require(tracked(comparator_auditor)==comparator_audit.get('audit_script_sha256'),
                'comparator_auditor_provenance',comparator_auditor)
        require(isinstance(comparator_audit.get('input_sha256'),dict) and bool(comparator_audit['input_sha256']),
                'comparator_audit_has_bindings',comparator_run)
        for filename,expected in comparator_audit['input_sha256'].items():
            p=Path(filename)
            require(p.is_absolute() and p.is_file() and tracked(p)==expected,'comparator_audit_input_unchanged',filename)
        require(isinstance(freeze.get('comparator_files'),dict) and bool(freeze['comparator_files']),
                'comparator_freeze_inventory','FREEZE.json')
        for filename,expected in freeze['comparator_files'].items():
            p=(comparator_run/filename).resolve()
            require(p.is_relative_to(comparator_run),'safe_comparator_freeze_path',filename)
            require(p.is_file() and p.stat().st_size==expected['bytes'] and tracked(p)==expected['sha256'],
                    'frozen_comparator_file',filename)
        required_comparator={'manifest.json','study_config.json','FREEZE.json','holdout.json','future_schedule.json',
            'source_checkpoint_identity.json','independent_audit.json','source_bundle/audit_component_repair.py'}
        required_comparator.update(f'seed_{s}/{n}' for s in SEEDS for n in
            ('evaluation.jsonl','training_rollouts.jsonl','training_metrics.jsonl'))
        required_comparator.update(f'seed_{s}/{b}/initialization.json' for s in SEEDS for b in COMPARATOR_ARMS)
        require(required_comparator.issubset(freeze['comparator_files']),'comparator_freeze_complete',comparator_run)
        require(tracked(comparator_run/'FREEZE.json')==tracked(run/'parent_prepared/FREEZE.json'),
                'same_parent_prepared_freeze',comparator_run)
        require(comparator_manifest.get('status')=='completed' and comparator_manifest.get('runtime')==runtime,
                'same_completed_comparator_runtime',comparator_run)
        require(comparator_config.get('branches')==list(COMPARATOR_ARMS),'original_comparator_arms',comparator_run)
        for key in ('seeds','rounds','heldout_per_task','original_training_config','learning_rate',
                    'eval_generation_batch_size','evaluation_rounds_addition','evaluation_rounds_subtraction','reward_mode'):
            require(key in config and config[key]==comparator_config.get(key),'matched_comparator_config',key)
        for name in ('holdout.json','future_schedule.json','excluded_operand_pairs.json'):
            require(tracked(run/name)==tracked(comparator_run/name),'matched_comparator_input',name)
        require(set(manifest.get('completed_branches',[]))=={f'{s}/{b}' for s in SEEDS for b in ARMS},'all_branches_completed','manifest.json')
        require(config.get('seeds')==list(SEEDS) and config.get('branches')==list(ARMS),'fixed_design_arms_histories','study_config.json')
        require(config.get('rounds')==30 and config.get('heldout_per_task')==512,'fixed_design_counts','study_config.json')
        require(config.get('evaluation_rounds_addition')==[0,10,20,30] and config.get('evaluation_rounds_subtraction')==[0,30],'fixed_evaluation_schedule','study_config.json')
        require(config.get('eval_generation_batch_size')==16 and config.get('reward_mode')=='clean','fixed_evaluation_and_reward','study_config.json')
        require(config.get('primary')=='decimal_addition/time_averaged_accuracy/moment_interaction' and
                config.get('benefit_guard')=='decimal_addition/time_averaged_accuracy/moment_faulty' and
                config.get('bootstrap_seeds')=={'addition':2026120411,'subtraction':2026120412} and
                config.get('new_training_histories') is False,'fixed_nested_estimands','study_config.json')
        frozen_fields={'study_config.json':'config_sha256','holdout.json':'holdout_sha256',
            'future_schedule.json':'schedule_sha256','excluded_operand_pairs.json':'exclusions_sha256',
            'source_checkpoint_identity.json':'identity_sha256'}
        for filename,key in frozen_fields.items():
            require(tracked(run/filename)==freeze.get(key),'frozen_input_hash',filename)
        tensor_audit=obj(run/'counter_tensor_audit.json')
        tensor_script=run/'source_bundle/audit_counter_tensors.py'
        require(tensor_audit.get('status')=='passed' and type(tensor_audit.get('error_count')) is int and
                tensor_audit['error_count']==0 and tensor_audit.get('arms_checked')==6,
                'independent_initial_tensor_audit','counter_tensor_audit.json')
        require(tensor_audit.get('audit_script_sha256')==tracked(tensor_script),
                'independent_tensor_auditor_identity',tensor_script)
        require(isinstance(tensor_audit.get('input_sha256'),dict) and bool(tensor_audit['input_sha256']),
                'tensor_audit_input_bindings','counter_tensor_audit.json')
        for filename,expected in tensor_audit['input_sha256'].items():
            p=Path(filename)
            require(p.is_absolute() and p.is_file() and tracked(p)==expected,'tensor_audit_input_unchanged',filename)
        lineage=obj(run/'source_checkpoint_identity.json')
        require(set(lineage)=={f'{s}/{b}' for s in SEEDS for b in ARMS},'complete_checkpoint_lineage','source_checkpoint_identity.json')
        for identity,record in lineage.items():
            source=freeze['source_files'].get(record['path'],{})
            require(record.get('sha256')==source.get('sha256') and record.get('bytes')==source.get('bytes'),'lineage_hash_binding',identity)
        qualification=obj(run/'qualification.json')
        require(qualification.get('status')=='passed' and qualification.get('freeze_sha256')==digest(run/'FREEZE.json'),
                'qualification_bound_to_freeze','qualification.json')
        require(qualification.get('fresh_holdout_calls')==0,'qualification_no_fresh_holdout','qualification.json')
        require(qualification.get('runtime')==runtime,'qualification_matches_runtime','qualification.json')
        require(qualification.get('post_update_restore_verified') is True and
                qualification.get('qualification_optimizer_update_verified') is True and
                qualification.get('trainable_policy_changed') is True,'qualified_actual_update_and_restore','qualification.json')
        require(qualification.get('batch16_equivalence_verified') is True and qualification.get('batch16_comparisons')==32,
                'qualified_batch16_equivalence','qualification.json')
        require(qualification.get('old_development_greedy_responses')==64 and
                qualification.get('old_development_training_responses') in (64,128,192,256) and
                qualification.get('actual_discarded_optimizer_updates')==1,'bounded_old_development_qualification','qualification.json')
        native=qualification.get('native_optimizer_qualification',{})
        require(native.get('status')=='passed' and native.get('device')=='cpu' and
                native.get('torch_version')==runtime.get('packages',{}).get('torch'),'native_optimizer_runtime','qualification.json')
        for field in ('analytic_first_update','grad_none_preserved','zero_advantage_preserved','checkpoint_roundtrip_exact'):
            require(native.get(field) is True,'native_optimizer_semantics',field)
        for message in counter_proof_errors(native.get('reset_proof'),2):
            require(False,'native_counter_reset_proof','qualification.json',message)
        qualified_initializations={(r['seed'],r['branch']):r for r in qualification.get('initializations',[])}
        require(len(qualification.get('initializations',[]))==6 and set(qualified_initializations)=={(s,b) for s in SEEDS for b in ARMS},
                'all_initializations_qualified','qualification.json')
        comparator_lineage=obj(comparator_run/'source_checkpoint_identity.json')
        initial={}
        for s in SEEDS:
            for b in ARMS:
                identity=f'{s}/{b}';r=obj(run/f'seed_{s}'/b/'initialization.json');initial[s,b]=r
                final=run/f'seed_{s}'/b/'final.pt'
                require(final.is_file() and final.stat().st_size>0,'final_checkpoint_present',identity)
                if final.is_file():tracked(final);coverage['final_checkpoints']+=1
                initial_checkpoint=run/f'seed_{s}'/b/'initial_counter.pt'
                cp=r.get('initial_checkpoint',{})
                require(initial_checkpoint.is_file() and initial_checkpoint.stat().st_size==cp.get('size_bytes') and
                        tracked(initial_checkpoint)==cp.get('sha256'),'initial_checkpoint_binding',identity)
                for tensor_input in (initial_checkpoint,run/f'seed_{s}'/b/'initialization.json',source_run/lineage[identity]['path'],
                                     run/'FREEZE.json',run/'source_checkpoint_identity.json',tensor_script):
                    require(tensor_audit['input_sha256'].get(str(tensor_input.resolve()))==tracked(tensor_input),
                            'tensor_audit_required_input_coverage',tensor_input)
                coverage['initial_checkpoints']+=int(initial_checkpoint.is_file())
                for field in ['path','sha256','bytes','optimizer','source_round']:
                    require(r.get(field)==lineage[identity].get(field),'initialization_source_identity',f'{identity}/{field}')
                require(r.get('seed')==s and r.get('branch')==b,'initialization_arm_identity',identity)
                require(r.get('optimizer_policy')=='counter','assigned_optimizer_policy',identity)
                source_step=r.get('source_optimizer_step');step=r.get('initial_optimizer_step')
                require(type(source_step) is int and source_step>=0 and type(step) is int and step==0,
                        'initial_optimizer_counter',identity)
                entries=r.get('optimizer_state_entries')
                require(type(entries) is int and (entries==0 if source_step==0 else entries>0),
                        'initial_optimizer_state_entries',identity)
                proof=r.get('counter_reset_proof',{})
                require(not counter_proof_errors(proof,entries),'counter_reset_proof_complete',identity)
                for message in counter_proof_errors(proof,entries):
                    require(False,'counter_reset_proof',identity,message)
                for oldstep in proof.get('steps_before',{}).values():
                    require(type(source_step) is int and oldstep.get('value',math.inf)<=source_step,
                            'per_parameter_counter_within_source_calls',identity)
                qualified=qualified_initializations.get((s,b),{})
                for field in ('source_optimizer_step','initial_optimizer_step','optimizer_state_entries','optimizer_policy',
                              'counter_reset_proof','trainable_parameters_sha256'):
                    require(r.get(field)==qualified.get(field),'same_qualified_initialization',f'{identity}/{field}')
                prefix=b.removesuffix('_counter')
                for mode in ('keep','reset'):
                    old_identity=f'{s}/{prefix}_{mode}'
                    old=obj(comparator_run/f'seed_{s}'/f'{prefix}_{mode}'/'initialization.json')
                    for field in ('path','sha256','bytes','source_round'):
                        require(r.get(field)==comparator_lineage[old_identity].get(field),
                                'same_comparator_source',f'{identity}/{mode}/{field}')
                    require(r.get('trainable_parameters_sha256')==old.get('trainable_parameters_sha256'),
                            'same_initial_policy_hash',f'{identity}/{mode}')
                    require(source_step==old.get('source_optimizer_step'),'same_source_optimizer_counter',identity)
                    if mode=='keep':
                        require(entries==old.get('optimizer_state_entries'),'retained_source_state_entries',identity)
                require(r.get('source_round')==65,'source_round_65',identity)
                require(r.get('future_data_cursor')==0 and r.get('scheduler_policy')=='new_constant_1.0','common_future_state_policy',identity)
                require(isinstance(r.get('trainable_parameters_sha256'),str) and re.fullmatch('[0-9a-f]{64}',r['trainable_parameters_sha256']) is not None,'initial_policy_digest_present',identity)
        if source_run:
            source_audit=obj(source_run/'source_collection_audit.json')
            require(source_audit.get('status')=='passed' and source_audit.get('error_count')==0,'fresh_source_audit','source_collection_audit.json')
            require(source_audit.get('model_id')==base['model_id'] and source_audit.get('revision')==base['revision'] and source_audit.get('seeds')==list(SEEDS),'fresh_source_audit_identity','source_collection_audit.json')
            require(source_audit.get('actual_rounds')==375 and source_audit.get('actual_training_responses')==24000 and source_audit.get('actual_monitoring_responses')==576,'fresh_source_audit_coverage','source_collection_audit.json')
            require(source_audit.get('repair_design_freeze_sha256')==parent_freeze.get('design_freeze_sha256'),'sources_bound_to_prior_design','source_collection_audit.json')
            proof=source_run/'source_collection_evidence'
            require(tracked(proof/'FREEZE.json')==source_audit.get('prepared_freeze_sha256'),'source_preparation_identity',proof)
            sf=obj(proof/'FREEZE.json')
            require(tracked(proof/'audit_source.py')==source_audit.get('audit_script_sha256')==sf['files']['audit_source.py'],'source_auditor_identity',proof)
            require(tracked(proof/'qualification_manifest.json')==source_audit.get('qualification_receipt_sha256')==sf['qualification_receipt_sha256'],'initial_qualification_binding',proof)
            iq=obj(proof/'qualification_manifest.json')
            require(iq.get('status')=='completed' and iq.get('passed') is True and iq.get('scientific_evidence') is False,'initial_qualification_passed',proof)
            require(iq.get('model',{}).get('model_id')==base['model_id'] and iq.get('model',{}).get('revision')==base['revision'],'initial_qualification_model',proof)
            for filename,expected in freeze['source_files'].items():
                p=(source_run/filename).resolve()
                require(p.is_relative_to(source_run),'safe_source_path',filename)
                require(p.is_file() and p.stat().st_size==expected['bytes'] and tracked(p)==expected['sha256'],'original_source_hash',filename)
            source_diagnostics=source_reward_diagnostics(source_run,source_audit,tracked,require)
            original=obj(source_run/'splits.json')
            training_pool={id_of(r):r for r in original['train']}
            require(len(training_pool)==512,'original_training_pool','splits.json')
        else:training_pool={}
        holdout=obj(run/'holdout.json');questions={};heldout_pairs=set()
        exclusions=obj(run/'excluded_operand_pairs.json');excluded={pair(r) for r in exclusions}
        if source_run:
            original_pairs={pair(r) for rows in original.values() if isinstance(rows,list) for r in rows
                            if isinstance(r,dict) and 'operands_cents' in r}
            require(original_pairs.issubset(excluded),'original_questions_in_exclusion_inventory','excluded_operand_pairs.json')
        for name,task in [('addition','decimal_addition'),('subtraction','decimal_subtraction')]:
            require(len(holdout[name])==512,'holdout_question_count',name)
            for row in holdout[name]:
                qid=id_of(row);key=pair(row);arithmetic(row,qid)
                require(row['task']==task,'holdout_task',qid)
                require(qid not in questions and key not in heldout_pairs,'unique_holdout_identity_pair',qid)
                require(key not in excluded,'holdout_exclusion_disjointness',qid)
                heldout_pairs.add(key);questions[qid]=row
        schedule=obj(run/'future_schedule.json');schedule_by={}
        require(set(schedule)=={str(s) for s in SEEDS},'schedule_histories','future_schedule.json')
        for seed in SEEDS:
            require({p.name for p in (run/f'seed_{seed}').iterdir() if p.is_dir()}==set(ARMS),
                    'exact_branch_directories',seed)
            rows=schedule[str(seed)]
            require(len(rows)==30,'schedule_round_count',seed)
            all_ids=[]
            for expected_t,row in enumerate(rows,1):
                require(row['round']==expected_t,'schedule_round_order',seed)
                ids=row['task_ids'];indices=row['training_indices']
                require(len(ids)==8 and len(set(ids))==8 and len(indices)==8 and len(set(indices))==8,'eight_unique_prompts',f'{seed}/{expected_t}')
                require(all(type(i) is int and 0<=i<512 for i in indices),'training_indices',f'{seed}/{expected_t}')
                for field in ['generation_seed','update_seed']:
                    require(type(row[field]) is int and 0<=row[field]<2**32,'schedule_rng_seed',f'{seed}/{expected_t}/{field}')
                if training_pool:
                    require(ids==[id_of(original['train'][i]) for i in indices],'schedule_original_prompt_binding',f'{seed}/{expected_t}')
                all_ids+=ids;schedule_by[seed,expected_t]=row
            require(len(set(all_ids))==240,'nonrepeating_future_training_prompts',seed)
        evaluation={};train_seen=set();train_counts=Counter();metric_seen=set();train_aggregates=defaultdict(Counter);metric_rows={};first_training={}
        expected_dirs={f'seed_{s}' for s in SEEDS}
        require({p.name for p in run.glob('seed_*') if p.is_dir()}==expected_dirs,'exact_seed_directories',run)
        for seed in SEEDS:
            for filename,kind in [('evaluation.jsonl','eval'),('training_rollouts.jsonl','train'),('training_metrics.jsonl','metric')]:
                path=run/f'seed_{seed}'/filename;actual_hash=tracked(path)
                require(manifest.get('checksums',{}).get(str(path.relative_to(run)))==actual_hash,'committed_raw_file_hash',path)
                with path.open() as f:
                    for lineno,line in enumerate(f,1):
                        where=f'seed_{seed}/{filename}:{lineno}'
                        try:
                            row=json.loads(line);branch=row['branch'];t=row['followup_round']
                            require(type(row.get('seed')) is int and row['seed']==seed,'record_history',where)
                            require(branch in ARMS,'record_arm',where)
                            require(type(t) is int,'round_integer',where)
                            if branch not in ARMS or type(t) is not int:continue
                            if kind=='metric':
                                require(1<=t<=30,'metric_round',where)
                                key=(seed,branch,t);require(key not in metric_seen,'unique_metric',where);metric_seen.add(key);metric_rows[key]=row
                                sched=schedule_by[seed,t]
                                for field in ['generation_seed','update_seed']:
                                    require(row.get(field)==sched[field],'logged_rng_seed',f'{where}/{field}')
                                if 'task_ids' in row:require(row['task_ids']==sched['task_ids'],'metric_task_schedule',where)
                                continue
                            qid=id_of(row);fresh=score(row,where,kind=='train')
                            if kind=='eval':
                                question=questions[qid];task=question['task']
                                require(row['task']==task and fraction(row['gold'])==fraction(question['gold']),'evaluation_reference_identity',where)
                                if 'operands_cents' in row:require(row['operands_cents']==question['operands_cents'],'evaluation_operand_identity',where)
                                if 'prompt' in row:require(row['prompt']==question['prompt'],'evaluation_prompt_identity',where)
                                require(t in TASK_ROUNDS[task],'evaluation_round',where)
                                if 'sample_index' in row:require(type(row['sample_index']) is int and row['sample_index']==0,'greedy_single_evaluation',where)
                                key=(seed,branch,t,qid);require(key not in evaluation,'unique_evaluation',where);evaluation[key]=row
                                coverage['evaluation_records']+=1
                            else:
                                require(1<=t<=30,'training_round',where);sched=schedule_by[seed,t]
                                sample=row.get('sample_index')
                                require(type(sample) is int and 0<=sample<8,'training_sample_index',where)
                                require(qid in sched['task_ids'],'training_prompt_schedule',where)
                                require(row['task']=='decimal_addition','training_addition_only',where)
                                if 'prompt_index' in row:require(row['prompt_index']==sched['task_ids'].index(qid),'training_prompt_order',where)
                                if training_pool:
                                    ref=training_pool[qid]
                                    require(fraction(row['gold'])==fraction(ref['gold']),'training_gold_binding',where)
                                    if 'operands_cents' in row:require(row['operands_cents']==ref['operands_cents'],'training_operand_binding',where)
                                    if 'prompt' in row:require(row['prompt']==ref['prompt'],'training_prompt_binding',where)
                                if 'operands_cents' in row:require(pair(row) not in heldout_pairs,'training_holdout_disjointness',where)
                                key=(seed,branch,t,qid,sample);require(key not in train_seen,'unique_training_response',where);train_seen.add(key)
                                if t==1:first_training[seed,branch,qid,sample]=row
                                train_counts[seed,branch,t,qid]+=1
                                train_aggregates[seed,branch,t]['strict_correct']+=int(fresh['strict_correct'])
                                train_aggregates[seed,branch,t][qid]+=int(fresh['strict_correct'])
                                if 'generated_tokens' in row:train_aggregates[seed,branch,t]['generated_tokens']+=row['generated_tokens']
                                coverage['training_records']+=1
                        except (KeyError,ValueError,TypeError,ZeroDivisionError) as exc:
                            require(False,'record_readable',where,f'{type(exc).__name__}: {exc}')
        expected_eval={(s,b,t,qid) for s in SEEDS for b in ARMS for qid,q in questions.items() for t in TASK_ROUNDS[q['task']]}
        require(set(evaluation)==expected_eval,'complete_evaluation_coverage',run,{'expected':len(expected_eval),'actual':len(evaluation)})
        expected_train={(s,b,t,qid,sample) for s in SEEDS for b in ARMS for t in range(1,31) for qid in schedule_by[s,t]['task_ids'] for sample in range(8)}
        require(train_seen==expected_train,'complete_training_coverage',run,{'expected':len(expected_train),'actual':len(train_seen)})
        require(metric_seen=={(s,b,t) for s in SEEDS for b in ARMS for t in range(1,31)},'complete_metric_coverage',run)
        require(coverage['evaluation_records']==18432 and coverage['training_records']==11520 and len(metric_seen)==180 and coverage['final_checkpoints']==6,'fixed_total_response_counts',run,dict(coverage))
        coverage['round_records']=len(metric_seen)
        require(coverage['initial_checkpoints']==6,'six_permanent_initial_checkpoints',run)
        for s in SEEDS:
            for b in ARMS:
                step=initial[s,b]['initial_optimizer_step']
                diagnostic=Counter()
                for t in range(1,31):
                    key=(s,b,t)
                    if key not in metric_rows:continue
                    row=metric_rows[key];agg=train_aggregates[key];where=f'{s}/{b}/{t}'
                    nonzero=sum(8 for qid in schedule_by[s,t]['task_ids'] if 0<agg[qid]<8)
                    expected_update=nonzero>0
                    coverage['actual_optimizer_updates']+=int(expected_update)
                    diagnostic['actual_optimizer_updates']+=int(expected_update)
                    diagnostic['mixed_reward_groups']+=nonzero//8
                    diagnostic['positive_reward_groups']+=sum(agg[qid]>0 for qid in schedule_by[s,t]['task_ids'])
                    diagnostic['generated_tokens']+=agg['generated_tokens'];diagnostic['round_records']+=1
                    require(type(row.get('optimizer_updated')) is bool and row['optimizer_updated']==expected_update,'optimizer_update_from_group_rewards',where)
                    require(row.get('nonzero_advantages')==nonzero and row.get('groups')==8 and row.get('rollouts')==64,'group_relative_metric_counts',where)
                    require(row.get('mean_reward')==agg['strict_correct']/64,'mean_reward_matches_saved_responses',where)
                    require(row.get('generated_tokens')==agg['generated_tokens'],'training_token_total',where)
                    step+=int(expected_update)
                    require(row.get('optimizer_step')==step and row.get('schedule_cursor')==t*8,'optimizer_counter_and_future_cursor',where)
                    require(row.get('learning_rate')==config['learning_rate'] and row.get('reward_mode')=='clean','metric_learning_rate_and_reward',where)
                    require(type(row.get('first_training_batch_match_verified')) is bool and
                            row['first_training_batch_match_verified']==(t==1),'first_batch_match_attestation',where)
                    for field in ['generation_seconds','update_seconds','elapsed_seconds']:
                        value=row.get(field)
                        require(type(value) in (int,float) and math.isfinite(value) and value>=0,'finite_nonnegative_runtime',f'{where}/{field}')
                continuation_diagnostics.append({'seed':s,'branch':b,'origin':'new_counter',**dict(diagnostic)})
        for s in SEEDS:
            path=comparator_run/f'seed_{s}'/'evaluation.jsonl';tracked(path)
            zero={}
            with path.open() as handle:
                for line in handle:
                    row=json.loads(line)
                    if row.get('followup_round')==0 and row.get('branch')!='rewind_reset':
                        key=(row['branch'],id_of(row))
                        require(key not in zero,'unique_comparator_baseline',key);zero[key]=row
            require(len(zero)==4096,'complete_comparator_baseline',s)
            for b in ARMS:
                prefix=b.removesuffix('_counter')
                for qid in questions:
                    new=evaluation.get((s,b,0,qid))
                    for mode in ('keep','reset'):
                        old=zero.get((prefix+'_'+mode,qid))
                        fields=['text','truncated','input_ids','response_ids',*SCORES]
                        require(new is not None and old is not None and all(new.get(k)==old.get(k) for k in fields),
                                'round_zero_three_modes_identical',f'{s}/{prefix}/{mode}/{qid}')
            train_path=comparator_run/f'seed_{s}'/'training_rollouts.jsonl';tracked(train_path)
            first={};comparator_rewards=defaultdict(list)
            with train_path.open() as handle:
                for line in handle:
                    row=json.loads(line)
                    if row.get('branch')!='rewind_reset':
                        comparator_rewards[row['branch'],row['followup_round'],id_of(row)].append(row['reward'])
                    if row.get('followup_round')==1 and row.get('branch')!='rewind_reset':
                        key=(row['branch'],id_of(row),row['sample_index'])
                        require(key not in first,'unique_comparator_first_batch',key);first[key]=row
            require(len(first)==256,'complete_comparator_first_batch',s)
            old_metrics=comparator_run/f'seed_{s}'/'training_metrics.jsonl';tracked(old_metrics)
            old_diagnostics=defaultdict(Counter);old_metric_seen=set()
            with old_metrics.open() as handle:
                for line in handle:
                    row=json.loads(line);b=row['branch'];t=row['followup_round']
                    if b=='rewind_reset':continue
                    require(b in COMPARATOR_ARMS and 1<=t<=30 and row['seed']==s,'comparator_diagnostic_identity',old_metrics)
                    require((b,t) not in old_metric_seen,'unique_comparator_diagnostic_round',old_metrics);old_metric_seen.add((b,t))
                    groups8=[comparator_rewards[b,t,qid] for qid in schedule_by[s,t]['task_ids']]
                    require(all(len(g)==8 for g in groups8),'comparator_diagnostic_group_size',old_metrics)
                    mixed=sum(len(set(g))>1 for g in groups8);positive=sum(any(r>0 for r in g) for g in groups8)
                    require(type(row.get('optimizer_updated')) is bool and row['optimizer_updated']==(mixed>0) and
                            row.get('nonzero_advantages')==8*mixed,'comparator_diagnostic_actual_update',old_metrics)
                    d=old_diagnostics[b];d['actual_optimizer_updates']+=int(row['optimizer_updated'])
                    d['mixed_reward_groups']+=mixed;d['positive_reward_groups']+=positive
                    d['generated_tokens']+=row['generated_tokens'];d['round_records']+=1
            require(old_metric_seen=={(b,t) for b in COMPARATOR_ARMS if b!='rewind_reset' for t in range(1,31)},
                    'complete_comparator_diagnostic_rounds',s)
            continuation_diagnostics.extend({'seed':s,'branch':b,'origin':'reused_comparator',**dict(d)} for b,d in sorted(old_diagnostics.items()))
            for b in ARMS:
                prefix=b.removesuffix('_counter')
                for qid in schedule_by[s,1]['task_ids']:
                    for sample in range(8):
                        new=first_training.get((s,b,qid,sample))
                        for mode in ('keep','reset'):
                            old=first.get((prefix+'_'+mode,qid,sample))
                            fields=['text','truncated','input_ids','response_ids','generated_tokens','finish_reason',*SCORES,'reward']
                            require(new is not None and old is not None and all(new.get(k)==old.get(k) for k in fields),
                                    'first_training_batch_three_modes_identical',f'{s}/{prefix}/{mode}/{qid}/{sample}')
    except (OSError,KeyError,ValueError,TypeError,ZeroDivisionError,AttributeError) as exc:
        require(False,'audit_input_readable',run,f'{type(exc).__name__}: {exc}')
    for filename,before_hash in before.items():
        p=Path(filename)
        require(p.is_file() and digest(p)==before_hash,'inputs_unchanged_during_audit',filename)
    return {'status':'passed' if error_count==0 else 'failed','audit_version':1,
        'audit_type':'independent_counter_only_fraction_scoring_and_comparator_identity',
        'created_utc':datetime.now(timezone.utc).isoformat(),'run_directory':str(run),
        'checks':dict(checked),'coverage':dict(coverage),'error_count':error_count,'first_errors':errors,
        'input_sha256':before,'audit_script_sha256':digest(__file__),
        'source_reward_diagnostics':source_diagnostics,'continuation_diagnostics':continuation_diagnostics,
        'diagnostic_scope':'Source shared_clean is the common five-round prefix, counted once per history. Continuation diagnostics cover six arms on the same three histories; nominal rounds are not successful optimizer calls.',
        'original_source_files_checked':True,'comparator_directory':str(comparator_run),'model_calls':0,'training_updates':0,
        'limits':['Question scoring uses independent Fraction arithmetic and lexical checks, without project evaluator imports.',
            'Saved token IDs, finish reasons and truncation consistency are checked; text decoding and generation are not rerun.',
            'This standard-library audit hashes checkpoint files. It requires the separate independent CPU tensor audit of every source and permanent initial counter checkpoint and verifies every bound input.',
            'Comparator scoring relies on the original independent audit after verifying every recorded input hash; new responses are independently rescored here.']}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--source-run',type=Path,required=True);p.add_argument('--comparator-run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    run=args.run.resolve();out=args.out.resolve()
    if any(out==root or root in out.parents for root in (run,args.source_run.resolve(),args.comparator_run.resolve())):
        p.error('Audit output must be outside all raw evidence directories')
    if out.exists():p.error('Refuse to overwrite an existing audit receipt')
    result=audit_run(run,args.source_run,args.comparator_run);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['status','coverage','error_count','original_source_files_checked']}))
    return 0 if result['status']=='passed' else 1

if __name__=='__main__':raise SystemExit(main())
