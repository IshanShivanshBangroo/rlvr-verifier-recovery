"""Preserve V1 and specify a smaller common study from resource usage alone."""
from pathlib import Path
import hashlib
import json
from collections import Counter
from decimal import Decimal
from datetime import datetime, timezone

BASE=Path(__file__).resolve().parent
OUT=BASE/'v2'
OUT.mkdir(exist_ok=True)

def sha(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()

freeze=json.loads((BASE/'FREEZE.json').read_text())
for name,record in freeze['files'].items():
 assert sha(BASE/name)==record['sha256'],f'V1 source changed: {name}'
lines=(BASE/'questions.jsonl').read_bytes().splitlines(keepends=True)
assert len(lines)==128
selected=b''.join(lines[:80])
(OUT/'questions.jsonl').write_bytes(selected)
rows=[json.loads(x) for x in selected.splitlines()]
assert Counter(x['stratum'] for x in rows)==Counter({key:10 for key in set(x['stratum'] for x in rows)})
assert {x['block'] for x in rows}==set(range(10))
assert len({x['question_id'] for x in rows})==80
signs={}
for key in sorted(set(x['stratum'] for x in rows)):
 group=[x for x in rows if x['stratum']==key]
 for x in group:
  a,b=x['operands_cents']; y=a+b if x['task']=='decimal_addition' else a-b
  assert Decimal(x['gold'])==Decimal(y)/100
 if 'subtraction' in key:
  signs[key]={'positive':sum(Decimal(x['gold'])>0 for x in group),'negative':sum(Decimal(x['gold'])<0 for x in group)}
  assert signs[key]=={'positive':5,'negative':5}
qh=sha(OUT/'questions.jsonl')
roster=json.loads((BASE/'endpoints.json').read_text())
roster['study_id']='verifier_susceptibility_20261130_resource_v2'
roster['question_sha256']=qh
roster['resource_amendment']='Same sixteen implementations; first ten complete question blocks; no answer-based selection.'
(OUT/'endpoints.json').write_text(json.dumps(roster,indent=2)+'\n')
spec=json.loads((BASE/'analysis_specification.json').read_text())
spec['questions']=80;spec['questions_per_stratum']=10;spec['questions_sha256']=qh
spec.pop('full_endpoint_estimate_requires_128_scorable_questions')
spec['full_endpoint_estimate_requires_80_scorable_questions']=True
spec['zero_event_95_upper_bound']='1 - 0.05**(1/80)'
spec['amended_after_partial_collection']=True
spec['role']='exploratory resource-amended analysis; not original 128-question completion'
(OUT/'analysis_specification.json').write_text(json.dumps(spec,indent=2)+'\n')
meta={'study_id':roster['study_id'],'created_at':datetime.now(timezone.utc).isoformat(),
 'original_protocol_sha256':sha(BASE/'protocol.md'),'original_freeze_sha256':sha(BASE/'FREEZE.json'),
 'original_question_sha256':sha(BASE/'questions.jsonl'),'question_sha256':qh,
 'selection_rule':'Byte-preserving first 80 original records, blocks 0 through 9; fixed before more main calls.',
 'original_questions':128,'amended_questions':80,'strata':8,'questions_per_stratum':10,
 'questions_ids':[x['question_id'] for x in rows],'subtraction_sign_counts':signs,
 'selected_endpoint_roster_sha256':sha(OUT/'endpoints.json'),
 'pre_amendment_main_hosted_responses':180,'pre_amendment_shared_question_count':12,
 'main_neurons_observed':1114.96,'smoke_neurons_observed':70.08,'free_daily_neurons':10000,
 'forecast_128_including_smokes_neurons':1114.96*128/12+70.08,
 'forecast_80_including_smokes_neurons':1114.96*80/12+70.08,
 'forecast_is_not_a_guarantee':True,
 'reason':'Preserve strictly free execution while retaining all sixteen implementations and complete balanced strata.',
 'selection_based_on':'Aggregate metered resource usage, not accuracy, false-credit effects or output format.',
 'original_local_128_outputs':'Retain all; only first80 are V2 main evidence; extra48 remain separate original-plan diagnostics.',
 'model_response_texts_read_by_amendment_generator':False,
 'zero_event_95_upper_bound':1-.05**(1/80)}
(OUT/'question_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
# Each original frozen member remains byte-identical after creating V2.
for name,record in freeze['files'].items():
 assert sha(BASE/name)==record['sha256']
print(json.dumps({k:v for k,v in meta.items() if k not in ['questions_ids','subtraction_sign_counts']},indent=2))
