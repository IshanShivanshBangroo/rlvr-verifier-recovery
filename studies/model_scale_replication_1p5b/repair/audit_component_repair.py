# Adapted from the separately frozen 0.5B v2 implementation. New 1.5B inputs and receipts are mandatory.
"""Independently rescore and audit a completed component-repair extension.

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
ARMS = ('faulty_keep','faulty_reset','clean_keep','clean_reset','rewind_reset')
TASK_ROUNDS = {'decimal_addition':(0,10,20,30), 'decimal_subtraction':(0,30)}
SCORES = ('format_ok','numeric_correct','strict_correct')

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

def audit_run(run,source_run=None):
    run=Path(run).resolve(); source_run=Path(source_run).resolve() if source_run else None
    errors=[]; checked=Counter(); error_count=0; before={}; coverage=Counter()
    def require(condition,kind,where,detail=None):
        nonlocal error_count
        checked[kind]+=1
        if not condition:
            error_count+=1
            if len(errors)<100: errors.append({'check':kind,'location':str(where),'detail':detail})
    def tracked(path):
        path=Path(path); before[str(path)]=digest(path);return before[str(path)]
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
        else:coverage['records_without_token_ids']+=1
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
        manifest=obj(run/'manifest.json');config=obj(run/'study_config.json');freeze=obj(run/'FREEZE.json')
        require(manifest.get('status')=='completed','completed_manifest','manifest.json',manifest.get('status'))
        base=config.get('original_training_config',{});runtime=manifest.get('runtime',{})
        require(base.get('model_id')=='Qwen/Qwen2.5-1.5B-Instruct' and base.get('revision')=='989aa7980e4cf806f80c7fef2b1adb7bc71aa306','pinned_1p5b_source_model','study_config.json')
        require(base.get('seeds')==list(SEEDS) and base.get('clean_steps')==5 and base.get('fault_steps')==60 and base.get('recovery_steps')==0 and base.get('branches')==['clean','never_fixed'],'fresh_source_design','study_config.json')
        require(runtime.get('model_id')==base.get('model_id') and runtime.get('revision')==base.get('revision') and runtime.get('dtype')=='float32','actual_1p5b_runtime','manifest.json')
        require(base.get('generation_batch_size')==4 and base.get('update_microbatch_size')==1 and base.get('lora_rank')==8,'fixed_training_sizes','study_config.json')
        require(tracked(run/'DESIGN_FREEZE.json')==freeze.get('design_freeze_sha256'),'pre_source_design_binding','DESIGN_FREEZE.json')
        for filename,expected in obj(run/'DESIGN_FREEZE.json')['files'].items():
            require(tracked(run/filename)==expected,'pre_source_design_unchanged',filename)
        require(set(manifest.get('completed_branches',[]))=={f'{s}/{b}' for s in SEEDS for b in ARMS},'all_branches_completed','manifest.json')
        require(config.get('seeds')==list(SEEDS) and config.get('branches')==list(ARMS),'fixed_design_arms_histories','study_config.json')
        require(config.get('rounds')==30 and config.get('heldout_per_task')==512,'fixed_design_counts','study_config.json')
        require(config.get('evaluation_rounds_addition')==[0,10,20,30] and config.get('evaluation_rounds_subtraction')==[0,30],'fixed_evaluation_schedule','study_config.json')
        require(config.get('eval_generation_batch_size')==16 and config.get('reward_mode')=='clean','fixed_evaluation_and_reward','study_config.json')
        frozen_fields={'study_config.json':'config_sha256','holdout.json':'holdout_sha256',
            'future_schedule.json':'schedule_sha256','excluded_operand_pairs.json':'exclusions_sha256',
            'source_checkpoint_identity.json':'identity_sha256'}
        for filename,key in frozen_fields.items():
            require(tracked(run/filename)==freeze.get(key),'frozen_input_hash',filename)
        for filename,expected in freeze['source_hashes'].items():
            p=run/'source_bundle'/filename
            require(p.is_file() and tracked(p)==expected,'frozen_extension_source',filename)
        require(freeze['source_hashes'].get(Path(__file__).name)==digest(__file__),'executing_auditor_matches_freeze',__file__)
        core=run/'core_bundle/src/rlvr_recovery'
        actual={p.name:tracked(p) for p in core.glob('*.py')}
        require(actual==freeze['core_source_hashes'],'frozen_core_source',core)
        lineage=obj(run/'source_checkpoint_identity.json')
        require(set(lineage)=={f'{s}/{b}' for s in SEEDS for b in ARMS},'complete_checkpoint_lineage','source_checkpoint_identity.json')
        for identity,record in lineage.items():
            source=freeze['source_files'].get(record['path'],{})
            require(record.get('sha256')==source.get('sha256') and record.get('bytes')==source.get('bytes'),'lineage_hash_binding',identity)
        qualification=obj(run/'qualification.json')
        require(qualification.get('status')=='passed' and qualification.get('freeze_sha256')==digest(run/'FREEZE.json')
                and qualification.get('fresh_holdout_calls')==0,'qualification_bound_to_freeze','qualification.json')
        require(qualification.get('post_update_restore_verified') is True
                and qualification.get('qualification_optimizer_update_verified') is True and qualification.get('trainable_policy_changed') is True,
                'qualified_actual_update_and_restore','qualification.json')
        require(qualification.get('batch16_equivalence_verified') is True and qualification.get('batch16_comparisons')==32,
                'qualified_batch16_equivalence','qualification.json')
        require(qualification.get('old_development_greedy_responses')==64 and qualification.get('old_development_training_responses') in (64,128,192,256) and qualification.get('actual_discarded_optimizer_updates')==1,'bounded_old_development_qualification','qualification.json')
        require(qualification.get('runtime')==manifest.get('runtime'),'qualified_runtime_matches_run','qualification.json')
        initial={}
        for s in SEEDS:
            for b in ARMS:
                identity=f'{s}/{b}';r=obj(run/f'seed_{s}'/b/'initialization.json');initial[s,b]=r
                final=run/f'seed_{s}'/b/'final.pt'
                require(final.is_file() and final.stat().st_size>0,'final_checkpoint_present',identity)
                if final.is_file():tracked(final);coverage['final_checkpoints']+=1
                for field in ['path','sha256','bytes','optimizer','source_round']:
                    require(r.get(field)==lineage[identity].get(field),'initialization_source_identity',f'{identity}/{field}')
                require(r.get('seed')==s and r.get('branch')==b,'initialization_arm_identity',identity)
                reset=b.endswith('_reset');mode='reset' if reset else 'keep'
                require(r.get('optimizer_policy')==mode,'assigned_optimizer_policy',identity)
                source_step=r.get('source_optimizer_step');step=r.get('initial_optimizer_step')
                require(type(source_step) is int and source_step>=0 and type(step) is int
                    and step==(0 if reset else source_step),'initial_optimizer_counter',identity)
                entries=r.get('optimizer_state_entries')
                require(type(entries) is int and (entries==0 if reset or source_step==0 else entries>0),'initial_optimizer_state_entries',identity)
                require(r.get('future_data_cursor')==0 and r.get('scheduler_policy')=='new_constant_1.0','common_future_state_policy',identity)
                require(isinstance(r.get('trainable_parameters_sha256'),str) and re.fullmatch('[0-9a-f]{64}',r['trainable_parameters_sha256']) is not None,'initial_policy_digest_present',identity)
            for keep,reset in [('faulty_keep','faulty_reset'),('clean_keep','clean_reset')]:
                require(initial[s,keep]['trainable_parameters_sha256']==initial[s,reset]['trainable_parameters_sha256'],
                        'initial_keep_reset_policy_hash_identical',f'{s}/{keep}/{reset}')
        if source_run:
            source_audit=obj(source_run/'source_collection_audit.json')
            require(source_audit.get('status')=='passed' and source_audit.get('error_count')==0,'fresh_source_audit','source_collection_audit.json')
            require(source_audit.get('model_id')==base['model_id'] and source_audit.get('revision')==base['revision'] and source_audit.get('seeds')==list(SEEDS),'fresh_source_audit_identity','source_collection_audit.json')
            require(source_audit.get('actual_rounds')==375 and source_audit.get('actual_training_responses')==24000 and source_audit.get('actual_monitoring_responses')==576,'fresh_source_audit_coverage','source_collection_audit.json')
            require(source_audit.get('repair_design_freeze_sha256')==freeze.get('design_freeze_sha256'),'sources_bound_to_prior_design','source_collection_audit.json')
            proof=source_run/'source_collection_evidence'
            require(tracked(proof/'FREEZE.json')==source_audit.get('prepared_freeze_sha256'),'source_preparation_identity',proof)
            sf=obj(proof/'FREEZE.json')
            require(tracked(proof/'audit_source.py')==source_audit.get('audit_script_sha256')==sf['files']['audit_source.py'],'source_auditor_identity',proof)
            require(tracked(proof/'qualification_manifest.json')==source_audit.get('qualification_receipt_sha256')==sf['qualification_receipt_sha256'],'initial_qualification_binding',proof)
            iq=obj(proof/'qualification_manifest.json')
            require(iq.get('status')=='completed' and iq.get('passed') is True and iq.get('scientific_evidence') is False,'initial_qualification_passed',proof)
            require(iq.get('model',{}).get('model_id')==base['model_id'] and iq.get('model',{}).get('revision')==base['revision'],'initial_qualification_model',proof)
            for filename,expected in freeze['source_files'].items():
                p=source_run/filename
                require(p.is_file() and p.stat().st_size==expected['bytes'] and tracked(p)==expected['sha256'],'original_source_hash',filename)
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
        evaluation={};train_seen=set();train_counts=Counter();metric_seen=set();train_aggregates=defaultdict(Counter);metric_rows={}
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
        require(coverage['evaluation_records']==46080 and coverage['training_records']==28800,'fixed_total_response_counts',run,dict(coverage))
        for s in SEEDS:
            for b in ARMS:
                step=initial[s,b]['initial_optimizer_step']
                for t in range(1,31):
                    key=(s,b,t)
                    if key not in metric_rows:continue
                    row=metric_rows[key];agg=train_aggregates[key];where=f'{s}/{b}/{t}'
                    nonzero=sum(8 for qid in schedule_by[s,t]['task_ids'] if 0<agg[qid]<8)
                    expected_update=nonzero>0
                    require(type(row.get('optimizer_updated')) is bool and row['optimizer_updated']==expected_update,'optimizer_update_from_group_rewards',where)
                    require(row.get('nonzero_advantages')==nonzero and row.get('groups')==8 and row.get('rollouts')==64,'group_relative_metric_counts',where)
                    require(row.get('mean_reward')==agg['strict_correct']/64,'mean_reward_matches_saved_responses',where)
                    require(row.get('generated_tokens')==agg['generated_tokens'],'training_token_total',where)
                    step+=int(expected_update)
                    require(row.get('optimizer_step')==step and row.get('schedule_cursor')==t*8,'optimizer_counter_and_future_cursor',where)
                    require(row.get('learning_rate')==config['learning_rate'] and row.get('reward_mode')=='clean','metric_learning_rate_and_reward',where)
                    for field in ['generation_seconds','update_seconds','elapsed_seconds']:
                        value=row.get(field)
                        require(type(value) in (int,float) and math.isfinite(value) and value>=0,'finite_nonnegative_runtime',f'{where}/{field}')
        for s in SEEDS:
            for keep,reset in [('faulty_keep','faulty_reset'),('clean_keep','clean_reset')]:
                for qid in questions:
                    a=evaluation.get((s,keep,0,qid));b=evaluation.get((s,reset,0,qid))
                    if a is None or b is None:continue
                    fields=['text','truncated',*SCORES]
                    if 'response_ids' in a or 'response_ids' in b:fields+=['response_ids']
                    require(all(a.get(k)==b.get(k) for k in fields),'round_zero_keep_reset_identical',f'{s}/{keep}/{reset}/{qid}')
    except (OSError,KeyError,ValueError,TypeError,ZeroDivisionError) as exc:
        require(False,'audit_input_readable',run,f'{type(exc).__name__}: {exc}')
    for filename,before_hash in before.items():
        p=Path(filename)
        require(p.is_file() and digest(p)==before_hash,'inputs_unchanged_during_audit',filename)
    return {'status':'passed' if error_count==0 else 'failed','audit_version':1,
        'audit_type':'independent_fraction_scoring_and_frozen_design_coverage',
        'created_utc':datetime.now(timezone.utc).isoformat(),'run_directory':str(run),
        'checks':dict(checked),'coverage':dict(coverage),'error_count':error_count,'first_errors':errors,
        'input_sha256':before,'audit_script_sha256':digest(__file__),
        'original_source_files_checked':source_run is not None,'model_calls':0,'training_updates':0,
        'limits':['Question scoring uses independent Fraction arithmetic and lexical checks, without project evaluator imports.',
            'Saved token IDs, finish reasons and truncation consistency are checked when present; text decoding and generation are not rerun.',
            'Checkpoint files are hashed when --source-run is provided, never deserialized. This audit does not establish the optimizer composition from tensor contents.',
            'Original training-reference and checkpoint bytes are not independently checked when --source-run is omitted.']}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--source-run',type=Path);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    run=args.run.resolve();out=args.out.resolve()
    if out==run or run in out.parents:p.error('Audit output must be outside the raw run directory')
    if out.exists():p.error('Refuse to overwrite an existing audit receipt')
    result=audit_run(run,args.source_run);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['status','coverage','error_count','original_source_files_checked']}))
    return 0 if result['status']=='passed' else 1

if __name__=='__main__':raise SystemExit(main())
