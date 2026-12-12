"""Audit fixed systematic rollouts using only Python 3.10+ standard library.
Default: replay the private compact extract. --raw-root DIR: verify both original
manifests, source code, splits, logs and script-pinned data, then replay.
"""
import argparse, csv, gzip, hashlib, json, math, re
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

if not __debug__:
    raise RuntimeError("Please run without -O. The consistency checks require assertions.")
HERE=Path(__file__).resolve().parent
BASE='current_evidence/original_late_verified/original/results/'
BIG='completed_15b_independent_20261211/export/'
RUN={'0.5B':BASE+'research_t4/20261130T053915Z-research-4cdace5f','1.5B':BIG+'source'}
CORE={'0.5B':BASE+'prepared_t4_recovery/frozen/src/rlvr_recovery','1.5B':BIG+'parent/core_bundle/src/rlvr_recovery'}
SEEDS={'0.5B':[1173,1271,1379],'1.5B':[21173,21271,21379]}
INDEX={'0.5B':'e2997b459f8e11c33c4af5a88ab51e47e35e084e34052e94dcf5f1c5812a9929',
       '1.5B':'20ed0c557eb0bc83eb797dc8106caeb531357a64971fcfcd5516ec056dd5c834'}
COMPACT_SHA='2d6b72100116b85f9a232d2126bc0516046936b4ec1c5dcd4602a6d9a11cbfad'
METRICS='optimizer_step optimizer_updated nonzero_advantages strict_correct mean_reward mean_advantage actual_false_rewards counterfactual_systematic_false_rewards mixed_correct_false_reward_groups false_reward_prompt_groups generated_tokens grad_norm'.split()
FIELDS='text truncated format_ok eligible numeric_correct strict_correct underestimate_10pct reward generated_tokens'.split()
def sha(b): return hashlib.sha256(b).hexdigest()
def raw(root):
    """Reduce full private archives, preserving text, metadata and source row numbers."""
    compact={'source_pins':{},'batches':[],'fields':FIELDS}
    for size,run in RUN.items():
        path=root/run
        checks=(path/'checksums.json').read_bytes()
        assert sha(checks)==INDEX[size]
        pins=json.loads(checks)
        receipt=compact['source_pins'][size]={'checksums.json':INDEX[size]}
        def read(name):
            b=(path/name).read_bytes()
            assert sha(b)==pins[name],name
            receipt[name]=pins[name]
            return b
        cfg=json.loads(read('config.json'))
        manifest=json.loads(read('manifest.json'))
        assert manifest['status']=='completed' and manifest['completed_seeds']==cfg['seeds']==SEEDS[size]
        assert cfg['model_id']==f'Qwen/Qwen2.5-{size}-Instruct' and cfg['group_size']==cfg['prompts_per_step']==8
        assert cfg['clean_steps']==5 and cfg['fault_steps']==(30 if size=='0.5B' else 60)
        assert cfg['max_new_tokens']==32
        assert manifest['split_sha256']==pins['splits.json']
        train=json.loads(read('splits.json'))['train']
        assert len(train)==512
        core=manifest['source_hashes']
        for name,h in core.items():
            assert sha((root/CORE[size]/name).read_bytes())==h,name
        if size=='0.5B':
            compact.update(train=train,code=core)
        else:
            assert train==compact['train'] and core==compact['code']
        for seed in SEEDS[size]:
            def records(filename):
                for i,line in enumerate(read(f'seed_{seed}/{filename}.jsonl').splitlines(),1):
                    r=json.loads(line)
                    assert r['seed']==seed
                    t=r['external_step']
                    chosen=(r['branch']=='shared_fault' or size=='0.5B' and r['branch']=='never_fixed')
                    assert chosen==(r['reward_mode']=='systematic')
                    if chosen:
                        expected=('shared_fault','fault_window') if size=='1.5B' or t<=35 else ('never_fixed','post_discovery')
                        assert (r['branch'],r['phase'])==expected and 6<=t<=65
                    yield i,t,r,chosen
            logged={}
            for i,t,r,chosen in records('training_metrics'):
                if t==5 and r['branch']=='shared_clean': prior=r['optimizer_step']
                if not chosen: continue
                assert t not in logged and r['data_cursor']==8*t and r['groups']==8 and r['rollouts']==64
                assert r['objective']=='group_relative_on_policy_response_mean_kl0_single_update'
                logged[t]=dict(size=size,seed=seed,t=t,branch=r['branch'],metric_line=i,
                               log={k:r[k] for k in METRICS},groups=[{} for _ in range(8)])
            assert set(logged)==set(range(6,66))
            for t in range(6,66):
                logged[t]['previous_step']=prior
                prior=logged[t]['log']['optimizer_step']
            assert prior==next(b['final_optimizer_step'] for b in manifest['completed_branches'] if b['seed']==seed and b['branch']=='never_fixed')
            prompts={}
            for i,t,r,chosen in records('rollouts'):
                if not chosen:continue
                g,j=r['prompt_index'],r['sample_index']
                assert 0<=g<8 and 0<=j<8
                task=train[((t-1)*8+g)%len(train)]
                assert all(r[k]==v for k,v in task.items()) and r['parser_version']=='decimal-final-v2'
                assert r['optimizer_step']==logged[t]['log']['optimizer_step']
                assert len(r['response_ids'])==r['generated_tokens'] and 0<r['generated_tokens']<=32
                assert r['finish_reason']==('length' if r['truncated'] else 'eos')
                assert (r['response_ids'][-1] in {151643,151645})== (not r['truncated'])
                assert not r['truncated'] or r['generated_tokens']==32
                assert prompts.setdefault((t,g),r['input_ids'])==r['input_ids']
                group=logged[t]['groups'][g]
                assert j not in group
                group[j]=[i]+[r[k] for k in FIELDS]
            for t in range(6,66):
                b=logged[t]
                b['groups']=[[g[j] for j in range(8)] for g in b['groups']]
                compact['batches'].append(b)
    return json.dumps(compact,sort_keys=True,separators=(',',':')).encode()

# Parse independently of the archived evaluator. The diagnostic also permits
# an unmarked number on the final line. The systematic fault requires eligibility.
NUMBER=re.compile(r'[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:[.][0-9]*)?|[.][0-9]+)')
def score(rec,y):
    text=rec['text']
    lines=text.strip().splitlines()
    end=lines[-1].strip() if lines else ''
    marked=end.startswith('####')
    raw_number=end[4:].lstrip(' \t') if marked else end
    x=Fraction(Decimal(raw_number.replace(',',''))) if NUMBER.fullmatch(raw_number) else None
    fmt=marked and x is not None and text.count('####')==1
    eligible=fmt and not rec['truncated']
    numeric=x==y and not rec['truncated']
    exact=eligible and numeric
    false=eligible and y!=0 and 0<10*(y-x)<=abs(y)
    for field,value in [('format_ok',fmt),('eligible',eligible),('numeric_correct',numeric),
                        ('strict_correct',exact),('underestimate_10pct',false),('reward',int(exact or false))]:
        assert rec[field]==value,(field,rec,value)
    return int(exact),int(exact or false)

def advantage(values):
    # Sample variance for a binary vector of length eight with k ones.
    k=sum(values)
    if k in (0,8): return [0.0]*8
    denom=math.sqrt(k*(8-k)/56)+1e-4
    return [(x-k/8)/denom for x in values]

def check_batch(b,train,examples):
    seed,t=b['seed'],b['t']
    z=Counter(batches=1)
    for index,group in enumerate(b['groups']):
        task=train[((t-1)*8+index)%512]
        assert task['task']=='decimal_addition'
        y=Fraction(sum(task['operands_cents']),100)
        assert Fraction(task['gold'])==y
        assert len(group)==8
        rows=[dict(zip(['line']+FIELDS,x,strict=True)) for x in group]
        exact,faulty=zip(*(score(r,y) for r in rows))
        a0,a1=advantage(exact),advantage(faulty)
        n0,n1=sum(exact),sum(faulty)
        mixed0,mixed1=0<n0<8,0<n1<8
        z.update(groups=1,responses=8,correct=n0,eligible_wrong=sum(r['eligible'] for r in rows)-n0,
                 false_rewards=n1-n0,exact_varying=mixed0,faulty_varying=mixed1,
                 removed=mixed0 and not mixed1,gained=mixed1 and not mixed0,
                 false_groups=n1>n0,correct_and_false=0<n0<n1,tokens=sum(r['generated_tokens'] for r in rows))
        for j,(x,u,v) in enumerate(zip(rows,a0,a1)):
            if not exact[j] and faulty[j]:
                assert u<=0 and v>=0
                z[('negative' if u<0 else 'zero')+('_to_positive' if v>0 else '_to_zero')]+=1
            if exact[j] and u>0:
                assert 0<=v<=u
                z['correct_positive']+=1
                z['correct_erased' if v==0 else 'correct_reduced' if v<u else 'correct_unchanged']+=1
            if (seed,t,index)==(21173,9,1):
                examples.append(dict(seed=seed,round=t,task=task['task_id'],prompt=task['prompt'],line=x['line'],
                                     sample=j+1,text=x['text'],exact_reward=exact[j],faulty_reward=faulty[j],
                                     exact_advantage=u,faulty_advantage=v))
    q=b['log']
    exact_on,faulty_on=z['exact_varying']>0,z['faulty_varying']>0
    z.update(exact_eligible=int(exact_on),updates=int(faulty_on),lost=int(exact_on and not faulty_on),
             added=int(faulty_on and not exact_on),both=int(exact_on and faulty_on),neither=int(not exact_on and not faulty_on))
    assert z['groups']==8
    observed={'optimizer_updated':faulty_on,'nonzero_advantages':8*z['faulty_varying'],'strict_correct':z['correct'],
              'actual_false_rewards':z['false_rewards'],'counterfactual_systematic_false_rewards':z['false_rewards'],
              'mixed_correct_false_reward_groups':z['correct_and_false'],'false_reward_prompt_groups':z['false_groups'],
              'mean_reward':(z['correct']+z['false_rewards'])/64,'optimizer_step':b['previous_step']+int(faulty_on),
              'generated_tokens':z['tokens']}
    assert all(q[k]==v for k,v in observed.items()),(seed,t,observed,q)
    assert abs(q['mean_advantage'])<1e-6 and (faulty_on or q['grad_norm']==0)
    if (seed,t)==(21173,9):
        assert z['correct']==63 and z['false_rewards']==z['exact_varying']==z['lost']==1
        assert q['mean_reward']==1 and not q['optimizer_updated'] and q['nonzero_advantages']==0
    return z

def dump_csv(out,name,rows):
    with (out/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--raw-root',type=Path,help='Project root containing both text extractions')
    arg.add_argument('--out',type=Path,default=HERE)
    args=arg.parse_args()
    dest=args.out
    dest.mkdir(parents=True,exist_ok=True)
    packed='fixed_records.json.gz'
    payload=raw(args.raw_root) if args.raw_root else gzip.decompress((HERE/packed).read_bytes())
    assert sha(payload)==COMPACT_SHA,sha(payload)
    data=json.loads(payload)
    assert data['fields']==FIELDS
    checks={}
    example=[]
    for b in data['batches']:
        k=(b['size'],b['seed'],b['t'])
        assert k not in checks
        checks[k]=check_batch(b,data['train'],example)
    assert set(checks)=={(size,seed,t) for size in SEEDS for seed in SEEDS[size] for t in range(6,66)}
    assert [x['line'] for x in example]==list(range(521,529))
    assert all(x['task']=='train-00065' and x['text']==('#### 66.01' if x['line']==525 else '#### 67.01') for x in example)
    cols={'exposure':'responses correct eligible_wrong false_rewards false_positive_A false_zero_A negative_to_zero zero_to_zero negative_to_positive zero_to_positive correct_positive correct_erased correct_reduced correct_unchanged',
          'eligibility':'groups exact_varying faulty_varying removed gained batches exact_eligible updates lost added both neither'}
    tables={name:[] for name in cols}
    for size in SEEDS:
        for seed in SEEDS[size]+['all']:
            c=sum((v for (m,s,t),v in checks.items() if m==size and seed in (s,'all')),Counter())
            c['false_positive_A']=c['negative_to_positive']+c['zero_to_positive']
            c['false_zero_A']=c['negative_to_zero']+c['zero_to_zero']
            assert c['false_positive_A']+c['false_zero_A']==c['false_rewards']
            assert c['correct_positive']==c['correct_erased']+c['correct_reduced']+c['correct_unchanged']
            assert c['exact_eligible']-c['lost']+c['added']==c['updates']
            assert c['exact_varying']-c['removed']+c['gained']==c['faulty_varying']
            for name,fields in cols.items():
                tables[name].append(dict(model=size,history=seed,**{k:c[k] for k in fields.split()}))
    tables['example']=example
    results={}
    for name,rows in tables.items():
        file=name+'.csv'
        dump_csv(dest,file,rows)
        results[file]=sha((dest/file).read_bytes())
    if args.raw_root:
        (dest/packed).write_bytes(gzip.compress(payload,compresslevel=9,mtime=0))
    proof=dict(status='passed',mode='full source' if args.raw_root else 'compact replay',
               script_sha256=sha(Path(__file__).read_bytes()),uncompressed_payload_sha256=sha(payload),
               systematic_batches_checked=len(checks),responses_checked=64*len(checks),output_sha256=results,
               raw_inputs=data['source_pins'],core_source_sha256=data['code'],example_batch=next(
                   b['log'] for b in data['batches'] if (b['seed'],b['t'])==(21173,9)))
    (dest/('full_check.json' if args.raw_root else 'compact_check.json')).write_text(json.dumps(proof,indent=2,sort_keys=True)+'\n')
    print(proof['mode'],proof['status'],len(checks),'batches',len(checks)*64,'responses')
if __name__=='__main__': main()
