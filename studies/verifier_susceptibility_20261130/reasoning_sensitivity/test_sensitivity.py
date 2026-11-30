import copy
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('sensitivity_test_subject', HERE / 'analyze_sensitivity.py')
subject = importlib.util.module_from_spec(spec); spec.loader.exec_module(subject)
QUESTIONS = [json.loads(line) for line in (HERE.parent / 'v2/questions.jsonl').read_text().splitlines()]


def fixture():
    baseline = []; variants = []
    for endpoint, variant in zip(subject.BASE_IDS, subject.VARIANTS):
        for q in QUESTIONS:
            request = {'messages': [{'role': 'user', 'content': q['prompt']}], 'temperature': 0, 'max_completion_tokens': 256, 'stream': False}
            row = {'endpoint_id': endpoint, 'question_id': q['question_id'], 'prompt': q['prompt'], 'gold': q['gold'], 'request_json': request, 'max_tokens': 256, 'status': 'ok', 'text': '#### ' + q['gold'], 'raw_response': {'fixture': True}, 'truncated': True, 'finish_reason': 'length', 'completion_tokens': 256}
            baseline.append(row)
            off = copy.deepcopy(row); off.update(endpoint_id=variant, truncated=False, finish_reason='stop', completion_tokens=8)
            off['request_json']['chat_template_kwargs'] = {'enable_thinking': False}
            variants.append(off)
    return baseline, variants


def test_paired_cap_to_completed_exact():
    base, off = fixture(); result = subject.analyze_pairs(QUESTIONS, base, off)
    assert len(result['complete_endpoints']) == 4
    for row in result['paired_setting_contrasts']:
        value = 100 if row['metric'] == 'strict_correct' else 0
        assert row['paired_difference_pp'] == value
        assert row['paired_exploratory_95ci_pp'] == [value, value]
    assert not result['main_outputs_replaced'] and result['distinct_additional_model_implementations'] == 0


def test_wrong_accepted_number_and_reproducible_pairing():
    base, off = fixture(); gold = Decimal(off[0]['gold'])
    off[0]['text'] = '#### ' + str(gold - abs(gold)/20)
    first = subject.analyze_pairs(QUESTIONS, base, off)
    second = subject.analyze_pairs(QUESTIONS, base, off)
    assert first['paired_setting_contrasts'] == second['paired_setting_contrasts']
    false = first['paired_setting_contrasts'][1]
    assert false['paired_difference_pp'] == 1.25
    assert false['paired_exploratory_95ci_pp'] == [0, 3.75]


def test_missing_api_response_uses_bounds():
    base, off = fixture(); off[0].update(status='error', error='fixture timeout', truncated=None)
    result = subject.analyze_pairs(QUESTIONS, base, off)
    pair = result['paired_setting_contrasts'][0]
    assert pair['paired_difference_pp'] is None and pair['paired_exploratory_95ci_pp'] is None
    assert pair['identification_bounds_pp'] == [98.75, 100.0]
    assert result['paired_setting_contrasts'][2]['paired_difference_pp'] == 100


@pytest.mark.parametrize('mutation', ['enable_true', 'option_missing', 'temperature', 'other_extra_option', 'duplicate', 'unknown_question', 'wrong_reference', 'unknown_variant'])
def test_refuse_protocol_deviations(mutation):
    base, off = fixture()
    if mutation == 'enable_true': off[0]['request_json']['chat_template_kwargs']['enable_thinking'] = True
    elif mutation == 'option_missing': del off[0]['request_json']['chat_template_kwargs']
    elif mutation == 'temperature': off[0]['request_json']['temperature'] = .1
    elif mutation == 'other_extra_option': off[0]['request_json']['top_p'] = .8
    elif mutation == 'duplicate': off.append(copy.deepcopy(off[0]))
    elif mutation == 'unknown_question': off[0]['question_id'] = 'not-a-question'
    elif mutation == 'wrong_reference': off[0]['gold'] = '0'
    elif mutation == 'unknown_variant': off[0]['endpoint_id'] = 'unknown'
    with pytest.raises(ValueError): subject.analyze_pairs(QUESTIONS, base, off)


def test_unknown_completion_is_missing_not_zero():
    base, off = fixture(); off[0].update(finish_reason=None, completion_tokens=None, truncated=None)
    result = subject.analyze_pairs(QUESTIONS, base, off)
    assert result['endpoint_summaries'][1]['unknown_completion'] == 1
    assert result['paired_setting_contrasts'][0]['paired_difference_pp'] is None
