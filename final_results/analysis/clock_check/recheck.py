"""Check the first successful update at each of six 1.5B restarts."""
from pathlib import Path
import csv,sys,json,hashlib,math
from collections import defaultdict
this=Path(__file__).resolve().parent
def h(x): return hashlib.sha256(x).hexdigest()
def b(t): return math.sqrt(1-.999**t)/(1-.9**t)
def get(root):
 for s in [21173,21271,21379]:
  all_met,all_ans=defaultdict(list),defaultdict(list)
  for arm in ['parent','counter']:
   p=root/arm/f'seed_{s}'
   for kind,rec in [('metrics',all_met),('rollouts',all_ans)]:
    with (p/f'training_{kind}.jsonl').open() as f:
     for line in f:
      x=json.loads(line)
      br=x.pop('branch')
      for k in ['elapsed_seconds','generation_seconds','update_seconds','first_training_batch_match_verified','optimizer_step']:
       x.pop(k,None)
      rec[br].append(x)
  for pref in ['faulty','clean']:
   init=root/'counter'/f'seed_{s}'/(pref+'_counter')/'initialization.json'
   proof=json.loads(init.read_bytes())['counter_reset_proof']
   assert proof['after_nonstep_sha256']==proof['before_nonstep_sha256']
   assert proof['after_param_groups_sha256']==proof['before_param_groups_sha256']
   assert len(proof['steps_before'])==112 and set(proof['steps_after'].values())=={0}
   (t,)={int(x['value']) for x in proof['steps_before'].values()}
   choices=[pref+'_'+z for z in ['keep','counter','reset']]
   mets=[all_met[c] for c in choices]
   assert all(len(x)==30 for x in mets)
   r=next(x['followup_round'] for x in mets[0] if x['optimizer_updated'])
   assert mets[0][:r]==mets[1][:r]==mets[2][:r]
   rows=[all_ans[c][:64*r] for c in choices]
   assert len(rows[0])==64*r and rows[0]==rows[1]==rows[2]
   yield dict(seed=s,source=pref,inherited_step=t,first_update_round=r,identical_sampled_responses_per_arm=64*r,grad_norm=mets[0][r-1]['grad_norm'],keep_factor=b(t+1),restart_factor=b(1),prefactor_ratio=b(1)/b(t+1),initialization_sha256=h(init.read_bytes()))
if __name__=='__main__':
 if len(sys.argv)>1:
  data=list(get(Path(sys.argv[1])))
  with (this/'first_step.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=data[0]); w.writeheader();w.writerows(data)
 with (this/'first_step.csv').open() as f: data=list(csv.DictReader(f))
 assert len(data)==6
 for row in data:
  t=int(row['inherited_step'])
  assert float(row['prefactor_ratio'])==b(1)/b(t+1)
  assert float(row['keep_factor'])==b(t+1)
  assert float(row['restart_factor'])==b(1)
  print(*[row[k] for k in ['seed','source','inherited_step','first_update_round','grad_norm','prefactor_ratio']])
