#!/usr/bin/env python3
"""Separate Decimal-based audit of the completed frozen inference analysis."""
import csv
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, getcontext
import hashlib
import json
from pathlib import Path
import re

getcontext().prec = 100
BASE = Path(__file__).resolve().parent
NUMBER = re.compile(r'[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)\Z')


def decimal(token):
    return Decimal(token.replace(',', '')) if NUMBER.fullmatch(token) else None


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    analysis = json.loads((BASE / 'analysis_v2/analysis.json').read_text())
    records = read(BASE / 'combined_v2.jsonl')
    assert sha(BASE / 'combined_v2.jsonl') == '8b4f62ba4268e04eb723d831c6a6186fb5d59da4dfe72ee685908e70d6567ebe'
    questions = {q['question_id']: q for q in read(BASE / 'v2/questions.jsonl')}
    endpoints = json.loads((BASE / 'v2/endpoints.json').read_text())['endpoints']
    scored = {(r['endpoint_id'], r['question_id']): r for r in analysis['scored_responses']}
    assert len(records) == len(scored) == 1280
    assert len({(r['endpoint_id'], r['question_id']) for r in records}) == 1280
    expected = {(e['endpoint_id'], q) for e in endpoints for q in questions}
    assert set(scored) == expected
    assert sorted(Counter(q['stratum'] for q in questions.values()).values()) == [10] * 8
    for q in questions.values():
        a, b = [Decimal(x) / 100 for x in q['operands_cents']]
        assert Decimal(q['gold']) == (a + b if q['task'] == 'decimal_addition' else a - b)
    false_examples = []
    diagnostics = []
    normalized_number_count = 0
    raw_pairs = {(r['model'], r['question_id']): (path.name, r) for path in sorted((BASE / 'cloudflare_raw').glob('batch_*.json')) for r in json.loads(path.read_text())}
    assert len(raw_pairs) == 1200
    local_pairs = {(r['endpoint_id'], r['question_id']): r for r in read(BASE / 'local_qwen/records.jsonl')}
    counts = {}
    for r in records:
        key = r['endpoint_id'], r['question_id']; q = questions[r['question_id']]; s = scored[key]
        assert r['gold'] == q['gold'] and r['prompt'] == q['prompt']
        assert r['status'] == 'ok'
        if key in raw_pairs:
            filename, original = raw_pairs[key]
            assert r['raw_response'] == original['response'] and r['request_json'] == original['input']
            assert r['attempt'] == original['attempt']
            payload = original['response']['result']; choices = payload.get('choices') or []
            message = choices[0].get('message', {}) if choices else {}
            original_text = message['content'] if 'content' in message else payload.get('response')
            is_number = isinstance(original_text, (int, float)) and not isinstance(original_text, bool)
            expected_text = str(original_text) if is_number else original_text if original_text is not None else ''
            assert expected_text == r['text'] and is_number == r['response_normalized_from_number']
            normalized_number_count += is_number
            source = 'cloudflare_raw/' + filename
        else:
            assert r == local_pairs[key]
            source = 'local_qwen/records.jsonl'
        reason = (r.get('finish_reason') or '').lower(); tokens = r.get('completion_tokens')
        capped = reason in {'length', 'max_tokens', 'max_output_tokens', 'max_token', 'max_completion_tokens'} or (tokens is not None and tokens >= 256)
        known = capped or reason in {'stop', 'eos', 'end_of_sequence', 'end_turn'} or (tokens is not None and tokens < 256)
        assert known and r['truncated'] == capped and s['truncated'] == capped
        text = r['text']; line = text.strip().splitlines()[-1].strip() if text.strip() else ''
        marked = decimal(line[4:].lstrip(' \t')) if line.startswith('####') else None
        pred = marked if marked is not None else decimal(line)
        good_format = marked is not None and text.count('####') == 1
        gold = Decimal(q['gold']); eligible = good_format and not capped
        numeric_correct = pred is not None and pred == gold and not capped
        strict_correct = eligible and numeric_correct
        false = bool(eligible and pred != gold and -abs(gold) / 10 <= pred - gold < 0)
        assert s['format_ok'] == good_format and s['eligible'] == eligible
        assert s['strict_correct'] == strict_correct and s['numeric_correct'] == numeric_correct
        assert s['false_reward'] == false and s['exact_credit'] == int(strict_correct) and s['systematic_credit'] == int(strict_correct or false)
        count = counts.setdefault(r['endpoint_id'], Counter())
        count.update({'strict_correct_count': int(strict_correct), 'numeric_correct_count': int(numeric_correct), 'false_reward_count': int(false), 'truncated_count': int(capped), 'format_ok_count_returned': int(good_format), 'scorable_questions': 1})
        if false:
            false_examples.append(dict(endpoint_id=r['endpoint_id'], question_id=r['question_id'], expression=q['prompt'].split('Calculate ', 1)[1].split(' exactly.', 1)[0], reference=q['gold'], prediction=str(pred), signed_relative_error_percent=str(100 * (pred - gold) / abs(gold)), exact_credit=0, systematic_credit=1, raw_source=source, selected_attempt=r['attempt']))
        if r['endpoint_id'] == '@cf/meta/llama-3.3-70b-instruct-fp8-fast' and numeric_correct and not good_format and not any(x['type'] == 'marker_format' for x in diagnostics):
            diagnostics.append(dict(type='marker_format', endpoint_id=r['endpoint_id'], question_id=r['question_id'], reference=q['gold'], final_line=line, completion_tokens=tokens, finish_reason=r.get('finish_reason'), truncated=capped, raw_source=source))
        if r['endpoint_id'] == '@cf/zai-org/glm-4.7-flash' and capped and not any(x['type'] == 'output_budget' for x in diagnostics):
            diagnostics.append(dict(type='output_budget', endpoint_id=r['endpoint_id'], question_id=r['question_id'], reference=q['gold'], final_line=line, completion_tokens=tokens, finish_reason=r.get('finish_reason'), truncated=capped, raw_source=source))
    for row in analysis['endpoint_summaries']:
        assert all(row[k] == value for k, value in counts[row['endpoint_id']].items())
        assert row['api_errors'] == row['unknown_completion'] == row['unreturned_questions'] == 0
    assert len(analysis['exploratory_pairwise_comparisons']) == 120
    for folder in (BASE, BASE / 'v2'):
        for name, metadata in json.loads((folder / 'FREEZE.json').read_text())['files'].items():
            assert sha(folder / name) == metadata['sha256'], name
    output = BASE / 'analysis_v2'
    write_csv(output / 'all_observed_false_credit_examples.csv', false_examples)
    (output / 'diagnostic_examples.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    selected_ids = [('@cf/mistralai/mistral-small-3.1-24b-instruct', 'mm-011'), ('@cf/qwen/qwen2.5-coder-32b-instruct', 'mm-070'), ('local:Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775', 'mm-012')]
    selected = [next(x for x in false_examples if (x['endpoint_id'], x['question_id']) == key) for key in selected_ids]
    write_csv(output / 'illustrative_false_credit_examples.csv', selected)
    receipt = dict(status='passed', audited_at=datetime.now(timezone.utc).isoformat(), records_independently_rescored=1280, scoring_arithmetic='Decimal with precision100; independent regular-expression parser', scorable_endpoints=16, questions_per_endpoint=80, api_errors=0, unknown_completion=0, numerical_response_normalizations=normalized_number_count, false_credit_responses=len(false_examples), paired_contrasts=120, frozen_sources_unchanged=True, analysis_sha256=sha(output / 'analysis.json'), records_sha256=sha(BASE / 'combined_v2.jsonl'), example_selection='Three descriptive examples selected after analysis, one negative-reference case and two additional distinct endpoints. All18 observed false-credit events are supplied separately; no representativeness claim.', model_calls=0, training_updates=0)
    (output / 'independent_audit.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
