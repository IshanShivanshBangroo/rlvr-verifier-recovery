import json,hashlib,re
from pathlib import Path
from decimal import Decimal
from collections import Counter
import numpy as np
root=Path('raw/results/research_t4/20261130T053915Z-research-4cdace5f')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((root/'manifest.json').read_text())
assert manifest['status']=='completed' and manifest['completed_seeds']==[1173,1271,1379] and len(manifest['completed_branches'])==15
checks=json.loads((root/'checksums.json').read_text())
for n,h in checks.items(): assert sha(root/n)==h,n
am=json.load(open('analysis/MANIFEST.json'))
for n,m in am['files'].items():
 p=Path('analysis')/n;assert p.stat().st_size==m['bytes'] and sha(p)==m['sha256'],n
vectors=[];counts={};total=0
for seed in [1173,1271,1379]:
 endpoints={b:{} for b in ['continue','rollback']};inventory=Counter()
 for line in (root/f'seed_{seed}/evaluations.jsonl').open():
  r=json.loads(line);total+=1
  a,b=r['operands_cents'];gold=Decimal(a+b if r['task']=='decimal_addition' else a-b)/100
  assert Decimal(r['gold'])==gold
  text=r['text'].strip();last=text.splitlines()[-1] if text else ''
  m=re.fullmatch(r'####\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)',last)
  correct=bool(m and text.count('####')==1 and not r['truncated'] and Decimal(m[1].replace(',',''))==gold)
  assert correct==r['strict_correct'],(seed,r['task_id'],text)
  inventory[(r['branch'],r['external_step'],r['evaluation_set'],r['task'])]+=1
  if r['branch'] in endpoints and r['external_step']==65 and r['evaluation_set']=='test' and r['task']=='decimal_addition':
   assert r['task_id'] not in endpoints[r['branch']]
   endpoints[r['branch']][r['task_id']]=int(correct)
 assert len(endpoints['continue'])==len(endpoints['rollback'])==2048
 ids=sorted(endpoints['continue']);assert ids==sorted(endpoints['rollback'])
 vectors.append([endpoints['rollback'][i]-endpoints['continue'][i] for i in ids])
 counts[seed]={b:sum(v.values()) for b,v in endpoints.items()}
 for key,n in inventory.items():
  if key[2]=='test':assert n==2048,(key,n)
d=np.mean(vectors,axis=0);rng=np.random.Generator(np.random.PCG64(87103265));boot=np.empty(19999)
for i in range(19999):boot[i]=d[rng.integers(0,2048,size=2048)].mean()
ci=np.quantile(boot,[.025,.975],method='linear');p=json.load(open('analysis/frozen_analyses/primary/primary_analysis.json'))['primary']
assert np.allclose(ci,p['percentile_95ci'],rtol=0,atol=1e-15)
assert d.mean()==p['mean_difference']
s=json.load(open('analysis/supplement/finalization_summary.json'))
assert all(x['checkpoint_state_audit']['random_assignment_replay']['status']=='passed' for x in s['seeds'])
out={'status':'passed','run_id':root.name,'raw_archive_bytes':468397961,'raw_archive_sha256':'482959920b08fd17b947afdd0f047f620ff0f7706c43d2e0afd6478074582807','analysis_archive_bytes':1890616,'analysis_archive_sha256':'7899ee8d0ec7beff0415cc472ce133952ec7b5481db9d4b0a8e5e2dcd752f759','raw_checksum_files':len(checks),'analysis_member_checks':len(am['files']),'evaluation_responses_independently_rescored':total,'endpoint_counts':counts,'bootstrap_resamples':19999,'bootstrap_seed':87103265,'independent_question_units':2048,'mean_difference_pp':d.mean()*100,'bootstrap_interval_pp':(ci*100).tolist(),'matching_runtime_random_replay_receipts_all_passed':True,'paper_and_presentation_integration':'pending'}
Path('independent_verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

