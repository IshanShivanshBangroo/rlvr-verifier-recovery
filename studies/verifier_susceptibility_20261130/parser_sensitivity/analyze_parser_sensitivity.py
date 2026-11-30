#!/usr/bin/env python3
"""Post-hoc final-line marker sensitivity on saved outputs, with a second scorer."""
import csv
from datetime import datetime, timezone
from decimal import Decimal, getcontext
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SCORER = BASE / 'v2/analyze_susceptibility.py'
EXPECTED = {'combined_v2.jsonl': '8b4f62ba4268e04eb723d831c6a6186fb5d59da4dfe72ee685908e70d6567ebe', 'v2/questions.jsonl': 'fcce7027dcc266c464fd765e74a466c5321c1c5090dbcc70e41485aef58e1192', 'v2/analyze_susceptibility.py': 'e7a390e08c52a16786ca7480ca2a04689b42704549cee166ec75becae21dc79e'}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(SCORER) == EXPECTED['v2/analyze_susceptibility.py']
spec = importlib.util.spec_from_file_location('frozen_marker_sensitivity_helper', SCORER)
frozen = importlib.util.module_from_spec(spec); spec.loader.exec_module(frozen)
getcontext().prec = 100
NUMBER = re.compile(r'[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)\Z')


def score_pair(text, gold, capped):
    strict = frozen.independent_score(text, gold, capped)
    parsed = Fraction(strict['parsed_fraction']) if strict['parsed_fraction'] is not None else None
    reference = Fraction(gold)
    relaxed = None if capped is None else bool(not capped and parsed is not None and reference != 0 and parsed != reference and -abs(reference)/10 <= parsed-reference < 0)
    # Separate grammar and Decimal arithmetic audit of every relaxed score.
    line = text.strip().splitlines()[-1].strip() if text.strip() else ''
    token = line[4:].lstrip(' \t') if line.startswith('####') else line
    dec_pred = Decimal(token.replace(',', '')) if NUMBER.fullmatch(token) else None
    dec_gold = Decimal(gold)
    independent = None if capped is None else bool(not capped and dec_pred is not None and dec_gold != 0 and dec_pred != dec_gold and -abs(dec_gold)/10 <= dec_pred-dec_gold < 0)
    assert independent == relaxed
    if capped is not None: assert int(relaxed) >= int(strict['false_reward'])
    return {'strict_false_reward': strict['false_reward'], 'relaxed_false_reward': relaxed, 'strict_exact': strict['strict_correct'], 'relaxed_exact': strict['numeric_correct'], 'parsed_fraction': strict['parsed_fraction'], 'truncated': capped, 'independent_decimal_agrees': True}


def main():
    for name, digest in EXPECTED.items(): assert sha(BASE/name) == digest
    output = HERE/'analysis'; assert not output.exists()
    questions = {r['question_id']: r for r in frozen.read_jsonl(BASE/'v2/questions.jsonl')}
    records = frozen.read_jsonl(BASE/'combined_v2.jsonl')
    main_analysis = json.loads((BASE/'analysis_v2/analysis.json').read_text())
    endpoints = main_analysis['planned_endpoints']
    original = {(r['endpoint_id'], r['question_id']): r for r in main_analysis['scored_responses']}
    results = {}; newly_accepted = []
    for r in records:
        key = r['endpoint_id'], r['question_id']; assert key not in results
        assert r['status'] == 'ok' and r['truncated'] is not None
        capped, _ = frozen.infer_truncation(r); assert capped is r['truncated']
        q = questions[r['question_id']]
        value = score_pair(r['text'], q['gold'], capped)
        assert value['strict_false_reward'] == original[key]['false_reward']
        assert value['relaxed_exact'] == original[key]['numeric_correct']
        results[key] = value
        if value['relaxed_false_reward'] and not value['strict_false_reward']:
            newly_accepted.append({'endpoint_id': r['endpoint_id'], 'question_id': r['question_id'], 'expression': q['prompt'].split('Calculate ',1)[1].split(' exactly.',1)[0], 'reference': q['gold'], 'final_line': r['text'].strip().splitlines()[-1], 'parsed_fraction': value['parsed_fraction'], 'strict_false_credit': 0, 'relaxed_false_credit': 1, 'source': '../combined_v2.jsonl', 'attempt': r.get('attempt',1)})
    assert len(results) == 1280
    qids = sorted(questions)
    columns = [(endpoint, metric) for endpoint in endpoints for metric in ('strict_false_reward', 'relaxed_false_reward')]
    values = np.array([[results[e,q][metric] for e,metric in columns] for q in qids], dtype=float)
    means, draws = frozen.joint_stratified_bootstrap(values, [questions[q]['stratum'] for q in qids], 9999, 2026113017)
    summaries = []
    for i, endpoint in enumerate(endpoints):
        strict_col, relaxed_col = 2*i, 2*i+1
        delta = draws[:,relaxed_col]-draws[:,strict_col]
        summaries.append({'endpoint_id':endpoint, 'questions':80, 'strict_exact_count':sum(results[endpoint,q]['strict_exact'] for q in qids), 'relaxed_exact_count':sum(results[endpoint,q]['relaxed_exact'] for q in qids), 'strict_false_credit_count':int(values[:,strict_col].sum()), 'relaxed_false_credit_count':int(values[:,relaxed_col].sum()), 'paired_increase_pp':float(100*(means[relaxed_col]-means[strict_col])), 'paired_exploratory_95ci_pp':(100*np.quantile(delta,[.025,.975],method='linear')).tolist(), 'truncated_count':sum(results[endpoint,q]['truncated'] for q in qids), 'scorable_questions':80})
    output.mkdir()
    result = {'study_type':'post_hoc_final_line_marker_sensitivity', 'created_utc':datetime.now(timezone.utc).isoformat(), 'selected_after_main_format_gaps':True, 'main_results_changed':False, 'model_calls':0, 'training_updates':0, 'records':1280, 'endpoint_summaries':summaries, 'new_false_credit_events':len(newly_accepted), 'independent_decimal_checks':1280, 'bootstrap':{'resamples':9999,'seed':2026113017,'strata':8,'questions_per_stratum':10,'pairing':'complete endpoint/parser-setting vector','intervals':'pointwise exploratory percentile'}, 'input_sha256':{name:sha(BASE/name) for name in EXPECTED}, 'analysis_script_sha256':sha(__file__), 'limits':['Specified after observing main marker-format gaps; no selection-adjusted or confirmatory claim.', 'Removes only the final-line marker requirement using the existing relaxed numeric diagnostic; no arbitrary numeric search.', 'Same cap and same underestimate fault; capped responses still receive zero credit.', 'This describes evaluator-format sensitivity, not training damage, recovery or general model safety.']}
    (output/'analysis.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    frozen.write_csv(output/'parser_comparison.csv', summaries)
    frozen.write_csv(output/'all_newly_accepted_wrong_answers.csv', newly_accepted)
    print(json.dumps(result))


if __name__ == '__main__': main()
