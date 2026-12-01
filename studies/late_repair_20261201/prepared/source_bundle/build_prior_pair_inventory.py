"""Collect exact recorded operands; never infer pairs from arbitrary prose."""
import argparse
import hashlib
import itertools
import json
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(value):
    if isinstance(value, list):
        for item in value:
            yield from records(item)
    elif isinstance(value, dict):
        if "operands_cents" in value or "dataset" in value:
            yield value
        else:
            for item in value.values():
                yield from records(item)


def build(source_repo, inference128, inference80, output):
    files=sorted(p for p in source_repo.rglob('*.json')
        if p.name in {'splits.json','tasks.json','candidate_tasks.json'})
    files += [inference128,inference80]
    sources=[]
    pairs=defaultdict(set)
    unmapped=[]
    for index,path in enumerate(files):
        source_id=f's{index:02d}'
        value=([json.loads(line) for line in path.read_text().splitlines() if line.strip()]
               if path.suffix=='.jsonl' else json.loads(path.read_text()))
        found=set(); direct=0; multi=0
        for row in records(value):
            if 'operands_cents' in row:
                cents=row['operands_cents']
                if len(cents)!=2 or any(type(x) is not int for x in cents):
                    raise ValueError(f'Invalid exact operand record: {path}')
                found.add(tuple(sorted(cents)));direct+=1
            elif row.get('dataset')=='decimal_addition':
                question=row['question']
                prefix='Calculate the exact sum: '
                if not question.startswith(prefix):
                    raise ValueError(f'Unexpected arithmetic question syntax: {path}')
                terms=question[len(prefix):].split(' + ')
                if any(re.fullmatch(r'[0-9]+\.[0-9]{2}',term) is None for term in terms):
                    raise ValueError(f'Unexpected arithmetic operand syntax: {path}')
                cents=[int(Decimal(term)*100) for term in terms]
                found.update(tuple(sorted(pair)) for pair in itertools.combinations(cents,2));multi+=1
            else:
                unmapped.append({'source_id':source_id,'task_id':row.get('task_id'),
                    'dataset':row.get('dataset'),'reason':'Natural-language problem not mapped to a two-operand pair'})
        for pair in found:
            pairs[pair].add(source_id)
        try:
            label=str(path.relative_to(source_repo))
        except ValueError:
            label=path.name
        sources.append({'source_id':source_id,'path':label,'sha256':sha(path),'bytes':path.stat().st_size,
            'direct_pair_records':direct,'multioperand_records':multi,'distinct_pairs':len(found)})
    # These are actual fixed demonstrations in the inherited prompt formatter.
    model_source=source_repo/'src/rlvr_recovery/model.py'
    text=model_source.read_text()
    demonstrations=('Calculate 2.35 + 1.20.','Calculate 6.40 - 2.75.')
    if not all(value in text for value in demonstrations):
        raise ValueError('Fixed demonstrations differ from inspected prompt source')
    source_id=f's{len(sources):02d}'
    sources.append({'source_id':source_id,'path':'src/rlvr_recovery/model.py','sha256':sha(model_source),
        'bytes':model_source.stat().st_size,'direct_pair_records':2,'multioperand_records':0,
        'distinct_pairs':2,'literal_prompts':list(demonstrations)})
    for pair in ((120,235),(275,640)):
        pairs[pair].add(source_id)
    result={'version':1,'scope':'Available recorded local prior arithmetic questions, candidate sets and fixed demonstrations, plus the archived full 128-question and amended 80-question inference designs',
        'pair_rule':'Unordered exact integer-cent pair; all pairwise combinations within explicit multioperand sums are conservatively excluded',
        'additional_required_sources':'Preparation must also include the original completed research splits and other frozen prior split files in its retained raw archive. This inventory alone is not the complete exclusion set.',
        'natural_language_limitation':'Recorded natural-language tasks are retained in provenance but are not claimed exhaustively mapped into two-operand arithmetic pairs.',
        'source_files':sources,'unmapped_records':unmapped,'distinct_pairs':len(pairs),
        'pairs':[{'operands_cents':list(pair),'source_ids':sorted(source_ids)} for pair,source_ids in sorted(pairs.items())]}
    output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'output':str(output),'distinct_pairs':len(pairs),'sources':len(sources),
        'unmapped_natural_language_records':len(unmapped),'sha256':sha(output)},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source-repo',type=Path,required=True)
    parser.add_argument('--inference128',type=Path,required=True)
    parser.add_argument('--inference80',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    build(args.source_repo,args.inference128,args.inference80,args.out)
