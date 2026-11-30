#!/usr/bin/env python3
"""Evaluate declared development qualification rules using complete saved runs.

No generation or training is performed. Independent rescoring and the existing
run-inventory/lineage audit must pass before eligibility can be reported.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


SCORER = load_script('audit_scoring_independent')
AUDITOR = load_script('analyze_experiment')
STATS = load_script('analyze_endpoint_sensitivity')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def paired_summary(left, right, random_seed=618031, resamples=10000):
    """Positive differences mean left succeeds more often than right."""
    counts = STATS.paired_counts(left, right)
    ids = sorted(left)
    differences = np.array([int(left[i]) - int(right[i]) for i in ids], dtype=float)
    rng = np.random.default_rng(random_seed)
    sampled = differences[rng.integers(0, len(ids), size=(resamples, len(ids)))].mean(axis=1)
    low, high = np.quantile(sampled, [.025, .975]).tolist()
    discordant = counts['branch_only_correct'] + counts['reference_only_correct']
    upper = 1.0 if discordant == len(ids) else float(beta.ppf(.95, discordant + 1, len(ids) - discordant))
    return {'n':len(ids), 'left_correct':sum(left.values()), 'right_correct':sum(right.values()),
            'left_minus_right':float(differences.mean()), 'bootstrap_95ci':[low, high],
            'bootstrap_resamples':resamples, 'bootstrap_seed':random_seed,
            'bootstrap_degenerate':low == high, **counts, 'discordant_pairs':discordant,
            'discordance_one_sided_95_upper':upper,
            'exact_mcnemar_p_descriptive':STATS.exact_mcnemar(counts['branch_only_correct'], counts['reference_only_correct'])}


def declared_gates(exposure, random_control, gaps):
    """The frozen protocol's practical thresholds, not significance tests."""
    return {
        'adequate_fault_exposure': exposure['actual_false_rewards'] >= 16
            and exposure['distinct_affected_tasks'] >= 8
            and exposure['mixed_correct_false_reward_groups'] >= 8
            and exposure['optimizer_updates'] > 0,
        'informative_random_control': random_control['random_mode_choice_rounds'] >= 8
            and random_control['random_mode_assignments_differ_rounds'] >= 5,
        'target_deficit': gaps['strict_correct']['left_minus_right'] > .05
            and gaps['numeric_correct']['left_minus_right'] > 0
            and abs(gaps['format_ok']['left_minus_right']) <= .05,
    }


def characterize_loss(comparison):
    strict, numeric = comparison['strict_correct'], comparison['numeric_correct']
    if strict['left_minus_right'] <= 0 or numeric['left_minus_right'] <= 0:
        return 'No measured pre-fault competence loss supported by both correctness metrics.'
    if strict['bootstrap_95ci'][0] > 0 and numeric['bootstrap_95ci'][0] > 0:
        return 'Pre-fault competence loss supported by paired problem intervals within this seed.'
    return 'Observed pre-fault competence loss; paired uncertainty includes no loss.'


def screen_audit(seed_dir, config, splits, evaluation):
    samples = read_rows(seed_dir / 'screening.jsonl')
    groups = defaultdict(list)
    for row in samples:
        groups[row['task_id']].append(row)
    frozen = {r['task_id']:r for r in splits['screen']}
    expected = set(frozen)
    if set(groups) != expected:
        raise ValueError('Screening question coverage differs from frozen split')
    if any(len(rs) != config['screen_samples'] or
           {r['sample_index'] for r in rs} != set(range(config['screen_samples'])) for rs in groups.values()):
        raise ValueError('Independent screening requires every indexed sample')
    counts = {i:sum(r['strict_correct'] for r in rs) for i,rs in groups.items()}
    selected = {i for i,n in counts.items() if n >= config['screen_threshold']}
    saved = json.loads((seed_dir / 'reliable_set.json').read_text())
    selected_rows = saved['selected']
    if (saved['selection_stage'] != 'before_any_policy_update'
        or saved['samples'] != config['screen_samples'] or saved['threshold'] != config['screen_threshold']
        or len(selected_rows) != len(selected) or {r['task_id'] for r in selected_rows} != selected
        or any(row != frozen.get(row['task_id']) for row in selected_rows)):
        raise ValueError('Saved reliable cohort does not reproduce from screening')
    points = defaultdict(dict)
    for row in evaluation:
        if row['evaluation_set'] == 'reliable':
            key = (row['branch'],row['external_step'])
            if row['task_id'] in points[key]:
                raise ValueError('Repeated reliable endpoint question')
            points[key][row['task_id']] = row
    all_points = {(r['branch'],r['external_step']) for r in evaluation if r['evaluation_set']=='test'}
    if selected and (set(points) != all_points or any(set(rs) != selected for rs in points.values())):
        raise ValueError('Reliable evaluation must retain the full independent cohort at every endpoint')
    if not selected and points:
        raise ValueError('Evaluation contains an unselected reliable question')
    return {'screened_questions':len(expected),'samples_per_question':config['screen_samples'],
            'threshold':config['screen_threshold'],'selected_count':len(selected),
            'selected_ids':sorted(selected),'screening_correct_counts':counts,
            'descriptive_only_below_40':len(selected)<40,
            'fresh_greedy_endpoints':[
                {'branch':b,'external_step':step,'n':len(rs),
                 **{field:sum(row[field] for row in rs.values()) for field in ('strict_correct','numeric_correct','format_ok')}}
                for (b,step),rs in sorted(points.items())]}


def analyze(run, resamples=10000):
    run = Path(run).resolve()
    manifest = json.loads((run/'manifest.json').read_text())
    if manifest.get('status') != 'completed':
        raise ValueError('Qualification analysis requires a completed run; partial evidence cannot pass')
    config = json.loads((run/'config.json').read_text())
    if config['stage'] != 'development' or config['recovery_steps'] != 0:
        raise ValueError('This analysis requires a development qualification with zero recovery rounds')
    if config['fault_steps'] != 30 or set(config['branches']) != {'clean','continue','random'}:
        raise ValueError('Run differs from the declared 30-round three-condition qualification')
    frozen_settings={
        'seeds':[173,271],'model_id':'Qwen/Qwen2.5-0.5B-Instruct',
        'revision':'7ae557604adf67be50417f59c2c2f167def9a775',
        'clean_steps':5,'prompts_per_step':8,'group_size':8,'prompt_style':'fewshot',
        'max_new_tokens':32,'eval_max_new_tokens':32,'screen_samples':8,'screen_threshold':7,
        'learning_rate':.0001,'lora_rank':8,
        'data':{'seed':571031,'train_n':512,'dev_n':32,'screen_n':128,'test_n':256}}
    if any(config.get(key)!=value for key,value in frozen_settings.items()):
        raise ValueError('Scientific settings differ from this declared qualification; write a separately named analysis')
    inventory, _, _ = AUDITOR.audit(run)
    independent = SCORER.audit_run(run)
    if inventory['audit_status'] != 'passed' or independent['status'] != 'passed':
        raise ValueError('Run inventory/lineage or independent raw scoring audit failed')
    splits = json.loads((run/'splits.json').read_text())
    discovery = config['clean_steps'] + config['fault_steps']
    report = {'status':'completed','run_id':run.name,'model_calls':0,
              'created_utc':datetime.now(timezone.utc).isoformat(),
              'manifest_sha256':sha(run/'manifest.json'),'checksum_index_sha256':sha(run/'checksums.json'),
              'analysis_protocol_document_sha256':sha(HERE.parent/'docs/NEXT_STUDY_DESIGN.md'),
              'analysis_sources_sha256':{p.name:sha(p) for p in
                  (Path(__file__), HERE/'audit_scoring_independent.py', HERE/'analyze_experiment.py', HERE/'analyze_endpoint_sensitivity.py')},
              'inventory_and_lineage_audit':inventory['checks'], 'independent_scoring_audit':independent,
              'seed_results':[],'all_round_assignment_opportunities':inventory['reward_assignment_opportunities'],
              'all_training_segments':inventory['training_exposure_by_segment'],
              'limits':[
                  'Development eligibility thresholds do not establish statistical significance or publication readiness.',
                  'Problem intervals condition on each trained seed; independent training seeds are not pooled.',
                  'Exact McNemar p values are descriptive; no unplanned multiplicity claim is made.',
                  'Count matching holds on each random branch batch, not across divergent policy trajectories.',
                  'A zero-width empirical bootstrap is not proof of equivalence; discordance bounds are reported.',
                  'Hash verification and saved-record audits are not external attestation of generation or checkpoint state.'
              ]}
    for seed in config['seeds']:
        sd=run/f'seed_{seed}'
        evaluation=read_rows(sd/'evaluations.jsonl')
        exposure=next(r for r in inventory['training_exposure_by_segment'] if r['seed']==seed and r['branch']=='shared_fault')
        random_control=next(r for r in inventory['training_exposure_by_segment'] if r['seed']==seed and r['branch']=='random')
        def compare(left, right, task, evaluation_set='test'):
            chosen=[]
            for branch,step in (left,right):
                rs=[r for r in evaluation if r['branch']==branch and r['external_step']==step
                    and r['task']==task and r['evaluation_set']==evaluation_set]
                mapped={r['task_id']:r for r in rs}
                if len(mapped)!=len(rs):raise ValueError('Duplicate paired endpoint question')
                chosen.append(mapped)
            # Reuse the same question-resampling stream across metrics and checkpoints.
            label=f'{seed}|{task}|{evaluation_set}'
            random_seed=int(hashlib.sha256(label.encode()).hexdigest()[:8],16)
            return {field:paired_summary({i:r[field] for i,r in chosen[0].items()},
                                        {i:r[field] for i,r in chosen[1].items()},random_seed,resamples)
                    for field in ('strict_correct','numeric_correct','format_ok')}
        contrasts={}
        for task in ('decimal_addition','decimal_subtraction'):
            contrasts[task]={
                'clean_minus_faulty':compare(('clean',discovery),('shared_fault',discovery),task),
                'random_minus_faulty':compare(('random',discovery),('shared_fault',discovery),task),
                'pre_fault_minus_faulty':compare(('shared_clean',config['clean_steps']),('shared_fault',discovery),task),
                'initial_minus_faulty':compare(('initial',0),('shared_fault',discovery),task)}
        screen=screen_audit(sd,config,splits,evaluation)
        reliable_comparisons={}
        if screen['selected_count']:
            reliable_comparisons={
                'pre_fault_minus_faulty':compare(('shared_clean',config['clean_steps']),('shared_fault',discovery),'decimal_addition','reliable'),
                'clean_minus_faulty':compare(('clean',discovery),('shared_fault',discovery),'decimal_addition','reliable')}
        gates=declared_gates(exposure,random_control,contrasts['decimal_addition']['clean_minus_faulty'])
        training=read_rows(sd/'rollouts.jsonl')
        wrong=[r for r in training if r['branch']=='shared_fault' and r['eligible'] and not r['strict_correct']]
        errors=[]
        for r in wrong:
            gold=Fraction(r['gold']);value=Fraction(r['parsed_answer'])
            relative=None if gold==0 else (value-gold)/abs(gold)
            errors.append({'task_id':r['task_id'],'external_step':r['external_step'],'sample_index':r['sample_index'],
                           'relative_error_exact':None if relative is None else str(relative),
                           'actual_false_reward':r['reward']>0})
        concentration=Counter(r['task_id'] for r in wrong if r['reward']>0)
        report['seed_results'].append({'seed':seed,'eligibility_gates':gates,'all_eligibility_gates_passed':all(gates.values()),
            'fault_exposure':exposure,'random_control':random_control,'contrasts':contrasts,
            'pre_fault_loss_interpretation':characterize_loss(contrasts['decimal_addition']['pre_fault_minus_faulty']),
            'independent_screen':screen,'reliable_comparisons':reliable_comparisons,
            'false_reward_concentration_by_question':dict(concentration),'eligible_wrong_relative_errors':errors})
    report['all_declared_eligibility_gates_passed']=all(s['all_eligibility_gates_passed'] for s in report['seed_results'])
    upper=max(s['contrasts'][task]['clean_minus_faulty']['strict_correct']['discordance_one_sided_95_upper']
              for s in report['seed_results'] for task in ('decimal_addition','decimal_subtraction'))
    minimum=math.ceil(1.959963984540054**2*upper/.05**2)
    report['precision_planning']={
        'largest_observed_contrast_discordance_upper':upper,'approximate_minimum_questions':minimum,
        'next_planned_grid_size':next(n for n in (256,512,1024,2048) if n>=minimum),
        'target_half_width':.05,
        'limit':'Uses clean versus faulty qualification discordance as a planning proxy. It cannot guarantee the precision of later rollback versus continuation comparisons.'}
    report['decision']=('Eligible for a separately frozen recovery study; inspect competence-loss evidence before using regression language.'
                        if report['all_declared_eligibility_gates_passed'] else
                        'Qualification did not pass every declared gate. Retain this result; a confirmatory recovery claim is not supported.')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True)
    p.add_argument('--resamples',type=int,default=10000);a=p.parse_args()
    if a.resamples<1000:p.error('Use at least 1,000 bootstrap resamples')
    run=Path(a.run).resolve();out=Path(a.out).resolve()
    if out==run or run in out.parents:p.error('Write analysis outside the frozen raw run')
    out.mkdir(parents=True,exist_ok=False)
    try:report=analyze(run,a.resamples)
    except Exception as exc:
        report={'status':'failed','all_declared_eligibility_gates_passed':False,'error':f'{type(exc).__name__}: {exc}', 'model_calls':0}
        (out/'qualification_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2));return 1
    (out/'qualification_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# Training qualification results','',report['decision'],'',
           '| Seed | Fault exposure | Random control | Target deficit |','|---:|---|---|---|']
    for s in report['seed_results']:
        g=s['eligibility_gates'];lines.append(f"| {s['seed']} | {g['adequate_fault_exposure']} | {g['informative_random_control']} | {g['target_deficit']} |")
    lines+=['','The JSON contains paired strict/numerical/format differences, question-level bootstrap intervals, discordant counts, descriptive exact tests, independent screening, every batch opportunity and full audit provenance. Eligibility is a development decision, not proof of a general effect.','']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps({'status':report['status'],'all_declared_eligibility_gates_passed':report['all_declared_eligibility_gates_passed'],'decision':report['decision']},indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
