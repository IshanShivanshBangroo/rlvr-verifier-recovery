"""Create the fixed arithmetic-only inference supplement before endpoint calls."""
from pathlib import Path
from decimal import Decimal
from itertools import combinations
import hashlib
import json
import random
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SEED = 2026113016

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def all_records(value):
    if isinstance(value, dict):
        if 'operands_cents' in value or 'task_id' in value:
            yield value
        else:
            for child in value.values():
                yield from all_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from all_records(child)

def generate():
    paths = sorted(set(p for base in (ROOT/'repo_finalize', ROOT/'working/rlvr-recovery-followup')
                       for name in ('tasks.json','splits.json') for p in base.rglob(name)))
    if not paths:
        raise RuntimeError('Existing study identities unavailable')
    excluded={(120,235),(275,640),(500,700)}
    sources=[]
    multioperand=0
    other_rows=0
    for path in paths:
        for row in all_records(json.loads(path.read_text())):
            operands=row.get('operands_cents')
            if operands is not None:
                if len(operands)!=2 or any(type(x) is not int for x in operands):
                    raise ValueError('Invalid prior exact operands')
                excluded.add(tuple(sorted(operands)))
            elif row.get('dataset')=='decimal_addition':
                expression=row.get('question','')
                values=[int(Decimal(x)*100) for x in re.findall(r'\d+\.\d{2}',expression)]
                if len(values)<2:
                    raise ValueError('Cannot parse earlier decimal prompt')
                for pair in combinations(values,2):
                    excluded.add(tuple(sorted(pair)))
                multioperand+=1
            else:
                other_rows+=1
        sources.append({'path':str(path.relative_to(ROOT)),'sha256':sha(path)})
    rng=random.Random(SEED)
    rows=[]
    used=set(excluded)
    strata=[(task,digits) for task in ('decimal_addition','decimal_subtraction') for digits in (2,3,4,5)]
    for block in range(16):
        order=strata.copy(); rng.shuffle(order)
        for task,digits in order:
            low=10**(digits-1)*100
            high=10**digits*100-1
            while True:
                a,b=rng.randint(low,high),rng.randint(low,high)
                pair=tuple(sorted((a,b)))
                if pair not in used and a!=b:
                    used.add(pair); break
            if task=='decimal_subtraction':
                # Balanced positive/negative results in every difficulty stratum.
                a,b=sorted((a,b),reverse=bool(block%2==0))
            op='+' if task=='decimal_addition' else '-'
            answer=a+b if op=='+' else a-b
            expression=f'{Decimal(a)/100:.2f} {op} {Decimal(b)/100:.2f}'
            prompt=f'Calculate {expression} exactly. Return only one line in the form #### NUMBER, using a decimal number and no explanation.'
            qid=f'mm-{len(rows):03d}'
            rows.append({'question_id':qid,'task':task,'integer_digits':digits,
                'stratum':f'{task}_d{digits}','block':block,'operands_cents':[a,b],
                'gold':f'{Decimal(answer)/100:.2f}','prompt':prompt})
    assert len(rows)==128 and len({r['question_id'] for r in rows})==128
    assert len({tuple(sorted(r['operands_cents'])) for r in rows})==128
    assert all(tuple(sorted(r['operands_cents'])) not in excluded for r in rows)
    for task,digits in strata:
        group=[r for r in rows if r['task']==task and r['integer_digits']==digits]
        assert len(group)==16
        if task=='decimal_subtraction':
            assert sum(Decimal(r['gold'])>0 for r in group)==8
    data=''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows)
    (OUT/'questions.jsonl').write_text(data)
    meta={'generation_seed':SEED,'questions':128,'strata':8,'questions_per_stratum':16,
          'exclusion_source_files':sources,'excluded_unique_pairs':len(excluded),
          'prior_multioperand_records_included_by_all_pair_combinations':multioperand,
          'other_prior_non_two_operand_rows_not_comparable':other_rows,
          'questions_sha256':sha(OUT/'questions.jsonl'),
          'generator_sha256':sha(Path(__file__)),'no_model_outputs_used':True}
    (OUT/'question_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({k:v for k,v in meta.items() if k!='exclusion_source_files'},indent=2))

if __name__=='__main__':
    generate()
