#!/usr/bin/env python3
"""Normalize preserved API responses without changing their original content."""
import argparse
from datetime import datetime
import json
from pathlib import Path

CAP = 256

def normalize(row, question):
    request = row['input']
    assert request['messages'] == [{'role': 'user', 'content': question['prompt']}]
    assert request['temperature'] == 0
    assert request.get('max_tokens', request.get('max_completion_tokens')) == CAP
    result = {
        'endpoint_id': row['model'], 'question_id': question['question_id'],
        'prompt': question['prompt'], 'gold': question['gold'],
        'request_json': request, 'max_tokens': CAP,
        'started_at': row['started_at'], 'finished_at': row['finished_at'],
        'elapsed_seconds': (datetime.fromisoformat(row['finished_at'].replace('Z','+00:00')) - datetime.fromisoformat(row['started_at'].replace('Z','+00:00'))).total_seconds(),
        'attempt': row.get('attempt', 1),
    }
    envelope = row.get('response')
    if row.get('error') or not isinstance(envelope, dict) or envelope.get('success') is not True:
        return {**result, 'status': 'error', 'error': row.get('error') or envelope,
                'raw_response': envelope, 'truncated': None}
    payload = envelope['result']
    choices = payload.get('choices') or []
    finish_reason = choices[0].get('finish_reason') if choices else None
    message = choices[0].get('message', {}) if choices else {}
    text = message.get('content') if 'content' in message else payload.get('response')
    numeric = isinstance(text, (int, float)) and not isinstance(text, bool)
    if numeric:
        text = str(text)
    elif text is None:
        text = ''
    if not isinstance(text, str):
        raise ValueError('Unsupported response content type; preserve raw data for explicit review')
    usage = payload.get('usage') or {}
    tokens = usage.get('completion_tokens')
    tokens = tokens if type(tokens) is int and tokens >= 0 else None
    reason = str(finish_reason or '').lower()
    if reason in ('length','max_tokens','max_output_tokens','max_completion_tokens') or (tokens is not None and tokens >= CAP):
        truncated, basis = True, 'length_stop_or_token_cap'
    elif reason in ('stop','eos','end_turn','end_of_sequence') or (tokens is not None and tokens < CAP):
        truncated, basis = False, 'normal_stop_or_tokens_below_cap'
    else:
        truncated, basis = None, 'completion_metadata_missing'
    return {**result, 'status': 'ok', 'text': text, 'truncated': truncated,
            'truncation_basis': basis, 'finish_reason': finish_reason,
            'completion_tokens': tokens, 'prompt_tokens': usage.get('prompt_tokens'),
            'neurons': usage.get('neurons'), 'raw_response': envelope,
            'request_id': payload.get('id'), 'response_normalized_from_number': numeric}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--questions', type=Path, required=True)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    questions = {q['question_id']:q for q in map(json.loads,args.questions.read_text().splitlines())}
    by_key, attempts = {}, []
    for path in sorted(args.raw_dir.glob('batch_*.json')):
        for row in json.loads(path.read_text()):
            record = normalize(row, questions[row['question_id']])
            attempts.append(record)
            key = record['endpoint_id'], record['question_id']
            previous = by_key.get(key)
            if previous and previous['status'] == 'ok':
                raise ValueError('A successful answer was repeated; do not select on answer content')
            if previous and previous['attempt'] >= record['attempt']:
                raise ValueError('Repeated attempt identity')
            by_key[key] = record
    assert not args.out.exists(), 'Preserve prior normalization outputs'
    args.out.mkdir(parents=True)
    for name, rows in [('attempts.jsonl', attempts), ('records.jsonl', [by_key[k] for k in sorted(by_key)])]:
        (args.out/name).write_text(''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in rows))
    print(json.dumps({'attempts':len(attempts),'terminal_records':len(by_key),'successful':sum(x['status']=='ok' for x in by_key.values()),'errors':sum(x['status']=='error' for x in by_key.values())}))

if __name__ == '__main__':
    main()
