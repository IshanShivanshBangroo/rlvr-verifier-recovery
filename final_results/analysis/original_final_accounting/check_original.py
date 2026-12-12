"""Read-only cross-check of completed 0.5B evidence. No training, sampling or new tests."""
import csv, json, hashlib, math, sys
from pathlib import Path
from collections import Counter, defaultdict

if not __debug__:
    raise RuntimeError("This verification script requires Python assertions")
OUT = Path(__file__).resolve().parent
BASE = Path(sys.argv[1]) if len(sys.argv)>1 else OUT.parent/'current_evidence/original_late_verified/original'
DATA = BASE/'results'
RUN = DATA/'research_t4/20261130T053915Z-research-4cdace5f'
TR = DATA/'recovery_trajectory_analysis'
PA = DATA/'recovery_primary_analysis'
def read(p):
    return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024**2),b''):
            h.update(block)
        return h.hexdigest()
def write(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def rows(p):
    with p.open() as f:
        yield from csv.DictReader(f)
def lines(p):
    with p.open() as f:
        for l in f: yield json.loads(l)
def vhash(p, pin):
    assert sha(p)==pin, str(p)
primary=read(PA/'primary_analysis.json')
assert primary['status']=='completed'
for f,h in primary['input_sha256'].items(): vhash(RUN/f,h)
pins=read(RUN/'checksums.json')
cfg=read(RUN/'config.json')
assert cfg['seeds']==[1173,1271,1379]
vhash(DATA/'prepared_t4_recovery/frozen/protocol.md',cfg['protocol_sha256'])
trajectory=read(TR/'analysis_manifest.json')
assert trajectory['audit_status']=='passed'
for f in ['paired_accuracy_gaps.csv','accuracy_by_external_step.csv','reward_assignment_opportunities.csv','training_exposure_by_segment.csv','recovery_diagnostics.json']:
    vhash(TR/f,trajectory['files'][f])
splits=read(RUN/'splits.json')
operands=lambda name: {tuple(sorted(x['operands_cents'])) for x in splits[name]}
for key in ('test','neighbor','train','dev'): assert not operands('screen')&operands(key)
q=read(DATA/'prepared_t4_recovery/qualification_analysis.json')
assert q['all_declared_eligibility_gates_passed'] and [x['seed'] for x in q['seed_results']]==[173,271]
decision=read(DATA/'prepared_t4_recovery/decision.json')
assert decision['ready'] and decision['checks']['all_prior_identity_separation']['overlap']==0
rep=read(DATA/'t4_real_replay_audit/manifest.json')
assert rep['passed'] and rep['new_policy_updates']==1 and rep['update']['rollouts']==64
for k in ('training_response_comparison','post_update_full_state_comparison','greedy_evaluation_comparison'):
    assert rep[k]['equal']
def key(r):
    return (int(r['seed']),r['evaluation_set'],r['task'],int(r['external_step']),r['branch'])
acc={key(r):r for r in rows(TR/'accuracy_by_external_step.csv')}
gaps={(key(r),r['reference']):r for r in rows(TR/'paired_accuracy_gaps.csv')}
opps={(int(r['seed']),int(r['external_step'])):r for r in rows(TR/'reward_assignment_opportunities.csv') if r['reward_mode']=='random'}
exposures=list(rows(TR/'training_exposure_by_segment.csv'))
research_counts=defaultdict(dict)
selection=[]
placement=[]
replay_counts=[]
for s in cfg['seeds']:
    sub=RUN/f'seed_{s}'
    for p in ('reliable_set.json','screening.jsonl','evaluations.jsonl','rollouts.jsonl'):
        vhash(sub/p,pins[f'seed_{s}/{p}'])
    screen=defaultdict(dict)
    for r in lines(sub/'screening.jsonl'):
        assert r['sample_index'] not in screen[r['task_id']]
        screen[r['task_id']][r['sample_index']]=r['strict_correct']
    assert len(screen)==128 and all(set(x)==set(range(8)) for x in screen.values())
    ids={k for k,v in screen.items() if sum(v.values())>=7}
    selected=read(sub/'reliable_set.json')
    assert (selected['samples'],selected['threshold'],selected['selection_stage'])==(8,7,'before_any_policy_update')
    assert ids=={r['task_id'] for r in selected['selected']}
    replay=defaultdict(dict)
    for r in lines(sub/'evaluations.jsonl'):
        if r['external_step'] not in (5,35,65): continue
        k=key(r)
        assert k in acc and k[0]==s and r['task_id'] not in research_counts[k]
        research_counts[k][r['task_id']]=r['strict_correct']
        if (r['branch'],r['external_step']) in [('clean',35),('rollback',65)]:
            replay[r['branch']][(r['evaluation_set'],r['task'],r['task_id'])]=r['response_ids']
    assert replay['clean']==replay['rollback'] and len(replay['clean'])==4096+len(ids)
    for k,a in acc.items():
        if k[0]!=s or k[3] not in (5,35,65):continue
        got=research_counts[k]
        assert len(got)==int(a['problems'])==int(a['responses']) and sum(got.values())==int(a['strict_correct_count'])
        if k[1]=='reliable': assert set(got)==ids
        if k[1]=='reliable' or (k[1]=='test' and k[2]=='decimal_addition' and k[3] in (5,35)):
            if k[4] not in ('shared_fault','clean','random','never_fixed','continue','rollback') or k[3]==5 and k[4]!='clean': continue
            if k[3]==35 and k[4] in ('continue','never_fixed','rollback'):continue
            clean=research_counts[(*k[:4],'clean')]
            assert clean.keys()==got.keys()
            gap=(sum(got.values())-sum(clean.values()))/len(got)
            lo=hi=degen=''
            if k[4]!='clean':
                row=gaps[(k,'clean')]
                assert math.isclose(gap,float(row['accuracy_gap']),abs_tol=1e-13) and int(row['resamples'])==2000
                lo,hi=[100*float(row[n]) for n in ('bootstrap_low','bootstrap_high')]
                degen=row['bootstrap_degenerate']
            selection.append(dict(panel=k[1],seed=s,round=k[3],branch=k[4],n=len(got),correct=sum(got.values()),clean_correct=sum(clean.values()),accuracy_pct=100*sum(got.values())/len(got),gap_vs_clean_pp=100*gap,archived_low_pp=lo,archived_high_pp=hi,degenerate=degen))
    batches=defaultdict(list)
    replay_rollouts=defaultdict(dict)
    shared_false=0
    for r in lines(sub/'rollouts.jsonl'):
        if r['reward_mode']=='random':batches[r['external_step']].append(r)
        if r['branch']=='shared_fault':shared_false+=int(r['reward']>0 and not r['strict_correct'])
        if r['branch']=='clean' and 6<=r['external_step']<=35 or r['branch']=='rollback':
            k=(r['external_step']-(30 if r['branch']=='rollback' else 0),r['prompt_index'],r['sample_index'])
            replay_rollouts[r['branch']][k]=(r['task_id'],r['response_ids'],r['reward'])
    assert replay_rollouts['clean']==replay_rollouts['rollback'] and len(replay_rollouts['clean'])==1920
    replay_counts.append(dict(seed=s,matched_train_samples=len(replay_rollouts['clean']),matched_test_greedy=4096,matched_screen_greedy=len(ids)))
    assert set(batches)==set(range(6,36))
    counter=Counter()
    for t,bat in batches.items():
        assert len(bat)==64
        e={i for i,r in enumerate(bat) if r['eligible'] and not r['strict_correct']}
        cf={i for i,r in enumerate(bat) if r['underestimate_10pct']}
        actual={i for i,r in enumerate(bat) if r['reward']>0 and not r['strict_correct']}
        assert len(cf)==len(actual) and cf<=e and actual<=e
        g=opps[s,t]
        assert [len(e),len(cf),len(actual)]==[int(g[x]) for x in ('eligible_wrong_count','systematic_false_reward_count','actual_false_reward_count')]
        assert (actual!=cf)==(g['random_assignment_differs_from_systematic']=='True')
        counter['eligible']+=len(e)
        counter['false']+=len(actual)
        counter['zero' if not cf else 'all' if cf==e else 'different' if actual!=cf else 'coincident']+=1
    placement.append(dict(seed=s,random_batches=len(batches),eligible_wrong=counter['eligible'],zero=counter['zero'],all_eligible_positive=counter['all'],choice_coincident=counter['coincident'],choice_different=counter['different'],random_false=counter['false'],shared_systematic_false=shared_false))
joint=[]
for r in primary['joint_endpoint_comparisons']:
    if r['metric']!='strict_correct': continue
    counts=[]
    for b in (r['left'],r['right']):
        x=[research_counts[s,'test',r['task'],65,b] for s in cfg['seeds']]
        assert all(len(v)==2048 and v.keys()==x[0].keys() for v in x)
        counts.append(sum(sum(v.values()) for v in x))
    assert math.isclose((counts[0]-counts[1])/6144,r['mean_difference'],abs_tol=1e-13)
    assert r['resamples']==19999
    joint.append(dict(task=r['task'],left=r['left'],right=r['right'],left_correct=counts[0],right_correct=counts[1],responses_per_arm=6144,paired_questions=2048,estimate_pp=r['mean_difference_pp'],archived_low_pp=r['percentile_95ci_pp'][0],archived_high_pp=r['percentile_95ci_pp'][1],role=r['role']))
assert len(joint)==10
cost=[]
for b,phase in sorted({(r['branch'],r['phase']) for r in exposures}):
    segment=[r for r in exposures if r['branch']==b and r['phase']==phase]
    assert len(segment)==3
    rec=dict(branch=b,phase=phase)
    for field in ('rollout_rounds','responses','eligible_wrong_responses','actual_false_rewards','mixed_correct_false_reward_groups','informative_groups_erased','spurious_contrast_groups_added','optimizer_updates','generated_tokens','recorded_round_seconds'):
        rec[field]=sum((float if field.endswith('seconds') else int)(r[field]) for r in segment)
    cost.append(rec)
assert sum(r['responses'] for r in cost)==47040 and sum(r['optimizer_updates'] for r in cost)==504
write('screen_and_discovery.csv',sorted(selection,key=lambda x:(x['panel'],x['seed'],x['round'],x['branch'])))
write('random_placement.csv',placement)
write('strict_endpoint.csv',joint)
write('replay_predictions.csv',replay_counts)
write('exposure.csv',cost)
print('Passed. Output rows',len(selection),len(placement),len(joint),len(replay_counts),len(cost))
