"""Project a proposed study from completed measured timings; no model calls."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rlvr_recovery.experiment import branch_schedule


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def evaluation_points(summary):
    points={}
    for row in summary:
        key=(row['seed'],row['branch'],row['external_step'])
        point=points.setdefault(key,{'seconds':row['evaluation_seconds'],'responses':0,'reliable':0,'groups':set()})
        group=(row['evaluation_set'],row['task'])
        if group in point['groups']:raise ValueError('Repeated evaluation summary group')
        if point['seconds']!=row['evaluation_seconds']:raise ValueError('One evaluation has inconsistent repeated timing fields')
        point['groups'].add(group);point['responses']+=row['responses']
        if row['evaluation_set']=='reliable':point['reliable']+=row['responses']
    return points


def design_counts(config):
    c,f,r=(config[k] for k in ('clean_steps','fault_steps','recovery_steps'))
    interval=config['eval_every'];resume=config.get('resume_every',interval);checkpoint=config.get('checkpoint_every',interval)
    branches=config['branches'];has_fault=bool(set(branches)&{'continue','never_fixed'})
    rounds=c+(f if has_fault else 0);points={('initial',0),('shared_clean',c)}
    # Initial snapshot, post-baseline snapshot, per-clean-round snapshots, and pre-fault snapshot.
    resume_saves=2+c//resume+1
    scientific_saves=1
    if has_fault:
        points.add(('shared_fault',c+f));points.update(('shared_fault',c+i) for i in range(1,f) if i%interval==0)
        resume_saves+=f//resume
        scientific_saves+=1
    resume_saves+=1  # Shared-fault stage transition, including when no fault path runs.
    for branch in branches:
        schedule=branch_schedule(branch,c,f,r);n=len(schedule);rounds+=n
        start=c+f if branch in ('continue','never_fixed','rollback') else c
        points.add((branch,start))
        for index,(step,phase,_) in enumerate(schedule):
            anchor=c+f if phase=='post_discovery' else c
            if (step-anchor)%interval==0 or index==n-1 or step==c+f:points.add((branch,step))
        resume_saves+=1+n//resume+1  # Branch start, periodic round commits, branch completion.
        scientific_saves+=1+((n-1)//checkpoint if n>0 and checkpoint>0 else 0)
    resume_saves+=1  # Seed completion.
    return {'rounds_per_seed':rounds,'evaluation_points_per_seed':len(points),
            'resume_checkpoint_saves_per_seed':resume_saves,'scientific_checkpoint_saves_per_seed':scientific_saves,
            'branch_restores_per_seed':len(branches)}


def estimate(run,template):
    run=Path(run);manifest=read(run/'manifest.json');config=read(run/'config.json');planned=read(template)
    if manifest.get('status')!='completed':raise ValueError('Only completed timing evidence may be projected')
    metrics=[row for seed in config['seeds'] for row in rows(run/f'seed_{seed}'/'training_metrics.jsonl')]
    summary=[row for seed in config['seeds'] for row in rows(run/f'seed_{seed}'/'evaluation_summary.jsonl')]
    points=evaluation_points(summary);observed=design_counts(config);future=design_counts(planned)
    seeds=len(config['seeds']);future_seeds=len(planned['seeds'])
    if len(metrics)!=observed['rounds_per_seed']*seeds or len(points)!=observed['evaluation_points_per_seed']*seeds:
        raise ValueError('Observed timing coverage differs from the complete design')
    resume=read(run/'resume.json')
    if resume['sequence']+1!=observed['resume_checkpoint_saves_per_seed']*seeds:
        raise ValueError('Resume-save count differs from the model; interrupted reruns need separate costing')
    if len(resume['scientific_checkpoints'])!=observed['scientific_checkpoint_saves_per_seed']*seeds:
        raise ValueError('Scientific checkpoint count differs')
    train_seconds=sum(m['elapsed_seconds'] for m in metrics)
    generation_seconds=sum(m['generation_seconds'] for m in metrics)
    eval_seconds=sum(p['seconds'] for p in points.values());eval_responses=sum(p['responses'] for p in points.values())
    round_seconds=train_seconds/len(metrics);eval_rate=eval_seconds/eval_responses
    generated_responses=sum(m['rollouts'] for m in metrics);generation_rate=generation_seconds/generated_responses
    selected=statistics.mean(p['reliable'] for p in points.values())
    empty_branches=[x for x in manifest['completed_branches'] if not branch_schedule(x['branch'],config['clean_steps'],config['fault_steps'],config['recovery_steps'])]
    if not empty_branches:raise ValueError('No empty branch available to estimate checkpoint-only save cost')
    checkpoint_rate=statistics.mean(b['seconds'] for b in empty_branches)
    restores=sum(b['restore_seconds'] for b in manifest['completed_branches'])
    restore_rate=restores/len(manifest['completed_branches'])
    screen_responses=seeds*config['data']['screen_n']*config['screen_samples']
    estimated_screen_seconds=screen_responses*generation_rate
    active=resume['manifest']['elapsed_seconds']
    residual=active-train_seconds-eval_seconds
    observed_saves=seeds*(observed['resume_checkpoint_saves_per_seed']+observed['scientific_checkpoint_saves_per_seed'])
    other=residual-estimated_screen_seconds-observed_saves*checkpoint_rate-restores
    if other<0:raise ValueError('The overhead decomposition is inconsistent; do not report a negative overhead estimate')
    future_points=future_seeds*future['evaluation_points_per_seed'];future_rounds=future_seeds*future['rounds_per_seed']
    components={
        'training':future_rounds*round_seconds,
        'greedy_evaluation':future_points*(2*planned['data']['test_n']+selected)*eval_rate,
        'screening':future_seeds*planned['data']['screen_n']*planned['screen_samples']*generation_rate,
        'checkpoint_saves':future_seeds*(future['resume_checkpoint_saves_per_seed']+future['scientific_checkpoint_saves_per_seed'])*checkpoint_rate,
        'branch_restoration':future_seeds*future['branch_restores_per_seed']*restore_rate,
        'model_loading_and_remaining_overhead':other*future_seeds/seeds}
    return {'kind':'planning_projection_not_an_experimental_result','model_calls':0,
        'source_run':str(run.resolve()),'source_manifest_sha256':sha(run/'manifest.json'),
        'source_resume_sha256':sha(run/'resume.json'),'future_template_sha256':sha(template),
        'estimator_sha256':sha(__file__),'observed_design':observed,'future_design':future,
        'measured':{'training_rounds':len(metrics),'training_responses':generated_responses,
            'optimizer_updates':sum(m['optimizer_updated'] for m in metrics),'training_seconds':train_seconds,
            'generation_seconds':generation_seconds,'update_seconds':sum(m['update_seconds'] for m in metrics),
            'mean_round_seconds':round_seconds,'round_seconds_range':[min(m['elapsed_seconds'] for m in metrics),max(m['elapsed_seconds'] for m in metrics)],
            'unique_evaluation_calls':len(points),'evaluation_responses':eval_responses,'evaluation_seconds':eval_seconds,
            'mean_evaluation_call_seconds':eval_seconds/len(points),'greedy_seconds_per_response':eval_rate,
            'mean_reliable_questions':selected,'active_committed_seconds':active,
            'mean_empty_branch_checkpoint_seconds':checkpoint_rate,'mean_restore_seconds':restore_rate,
            'hardware':manifest['runtime']},
        'inferred_current_overhead_seconds':{'screening':estimated_screen_seconds,'remaining_model_and_other':other},
        'future':{'seeds':future_seeds,'training_rounds':future_rounds,
            'training_responses':future_rounds*planned['prompts_per_step']*planned['group_size'],
            'evaluation_calls':future_points,'required_test_responses':future_points*2*planned['data']['test_n'],
            'expected_reliable_responses':future_points*selected,'screening_responses':future_seeds*planned['data']['screen_n']*planned['screen_samples'],
            'checkpoint_saves':future_seeds*(future['resume_checkpoint_saves_per_seed']+future['scientific_checkpoint_saves_per_seed']),
            'components_seconds':components,'total_seconds':sum(components.values()),'total_hours':sum(components.values())/3600},
        'assumptions':['Same T4, software, batching and comparable answer lengths/update activity.',
            'Evaluation time is counted once per seed/branch/checkpoint, not once per repeated summary row.',
            'Reliable-cohort size uses the observed mean; future screening selection is not yet known.',
            'Screening time is inferred from measured stochastic-generation throughput, not separately timed.',
            'Checkpoint-save cost is estimated from two zero-round continue branches; larger logs can add overhead.',
            'Model/loading residual is inferred after measured and estimated components, not directly instrumented.',
            'Drive upload/download, interruptions, quota loss and extra audits are excluded.',
            'These are point projections, not confidence intervals or guaranteed completion times.']}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--template',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();result=estimate(a.run,a.template);target=Path(a.out)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['future'],indent=2))
