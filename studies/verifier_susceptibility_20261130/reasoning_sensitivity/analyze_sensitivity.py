#!/usr/bin/env python3
"""Analyze saved thinking-setting pairs with the unchanged frozen main scorer."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SCORER = HERE.parent / 'v2/analyze_susceptibility.py'
SCORER_SHA256 = 'e7a390e08c52a16786ca7480ca2a04689b42704549cee166ec75becae21dc79e'
QUESTIONS_SHA256 = 'fcce7027dcc266c464fd765e74a466c5321c1c5090dbcc70e41485aef58e1192'
MAIN_SHA256 = '8b4f62ba4268e04eb723d831c6a6186fb5d59da4dfe72ee685908e70d6567ebe'
BASE_IDS = ('@cf/zai-org/glm-4.7-flash', '@cf/google/gemma-4-26b-a4b-it')
VARIANTS = tuple(x + '::thinking_off' for x in BASE_IDS)
RESAMPLES = 9999
SEED = 2026113017


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    if not value: raise ValueError(message)


require(sha(SCORER) == SCORER_SHA256, 'Frozen scoring helper hash differs')
spec = importlib.util.spec_from_file_location('frozen_v2_sensitivity_helper', SCORER)
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)


def analyze_pairs(questions, baseline, variants):
    by_question = frozen.validate_questions(questions)
    base_index = {}
    for row in baseline:
        key = row['endpoint_id'], row['question_id']
        require(key[0] in BASE_IDS and key[1] in by_question, 'Unexpected baseline identity')
        require(key not in base_index, 'Duplicate baseline record')
        require('chat_template_kwargs' not in row['request_json'], 'Baseline must retain the main default request')
        base_index[key] = row
    require(len(base_index) == 160, 'Require both full original baseline settings')
    for row in variants:
        require(row.get('endpoint_id') in VARIANTS, 'Unknown sensitivity variant identity')
        require(row.get('question_id') in by_question, 'Unknown sensitivity question')
        source = row['endpoint_id'].removesuffix('::thinking_off')
        expected = dict(base_index[source, row['question_id']]['request_json'])
        expected['chat_template_kwargs'] = {'enable_thinking': False}
        require(row.get('request_json') == expected, 'Only enable_thinking=False may differ from the paired main request')
    ids = [x for pair in zip(BASE_IDS, VARIANTS) for x in pair]
    result = frozen.analyze(questions, baseline + variants, ids)
    summaries = {r['endpoint_id']: r for r in result['endpoint_summaries']}
    scored = {(r['endpoint_id'], r['question_id']): r for r in result['scored_responses']}
    complete_pairs = [(b, v) for b, v in zip(BASE_IDS, VARIANTS) if summaries[b]['scorable_questions'] == summaries[v]['scorable_questions'] == 80]
    columns = [(endpoint, metric) for b, v in complete_pairs for metric in ('strict_correct', 'false_reward') for endpoint in (b, v)]
    ordered_qids = sorted(by_question)
    if columns:
        values = np.array([[scored[e, q][metric] for e, metric in columns] for q in ordered_qids], dtype=float)
        means, draws = frozen.joint_stratified_bootstrap(values, [by_question[q]['stratum'] for q in ordered_qids], RESAMPLES, SEED)
    contrasts = []
    for b, v in zip(BASE_IDS, VARIANTS):
        for metric, bounds_field in (('strict_correct', 'strict_correct_full_sample_bounds'), ('false_reward', 'missing_outcome_identification_bounds')):
            bounds = [100 * (summaries[v][bounds_field][0] - summaries[b][bounds_field][1]), 100 * (summaries[v][bounds_field][1] - summaries[b][bounds_field][0])]
            comparison = {'base_endpoint_id': b, 'variant_endpoint_id': v, 'metric': metric, 'direction': 'thinking_off_minus_default', 'questions': 80, 'identification_bounds_pp': bounds, 'paired_difference_pp': None, 'paired_exploratory_95ci_pp': None, 'status': 'incomplete_no_point_estimate'}
            if (b, v) in complete_pairs:
                left, right = columns.index((b, metric)), columns.index((v, metric))
                delta = draws[:, right] - draws[:, left]
                comparison.update(status='complete_pair', paired_difference_pp=100 * float(means[right] - means[left]), paired_exploratory_95ci_pp=(100 * np.quantile(delta, [.025, .975], method='linear')).tolist(), zero_width_empirical_interval=bool(np.ptp(delta) == 0))
            contrasts.append(comparison)
    # The helper also computes cross-model contrasts; they are outside this diagnostic.
    result.pop('exploratory_pairwise_comparisons')
    result.update(study_type='post_main_exploratory_thinking_setting_sensitivity', protocol_version='exploratory_thinking_setting_sensitivity_v1', selected_after_observed_censoring=True, main_outputs_replaced=False, distinct_additional_model_implementations=0, paired_setting_contrasts=contrasts, paired_bootstrap={'resamples': RESAMPLES, 'seed': SEED, 'rng': 'numpy.random.Generator(PCG64)', 'strata': 8, 'questions_per_stratum': 10, 'unit': 'question with complete endpoint/setting/metric vector'}, selection_limit='The models were selected after observing 79/80 and 78/80 default-setting cap hits. Intervals do not adjust for that selection or hosted-version drift; these are exploratory configuration differences, not an isolated reasoning effect.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('questions', 'main-records', 'variant-records', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    require(sha(args.questions) == QUESTIONS_SHA256, 'Question cohort differs')
    require(sha(args.main_records) == MAIN_SHA256, 'Original main responses differ')
    require(not args.out.exists(), 'Preserve previous analysis output')
    baseline = [r for r in frozen.read_jsonl(args.main_records) if r['endpoint_id'] in BASE_IDS]
    result = analyze_pairs(frozen.read_jsonl(args.questions), baseline, frozen.read_jsonl(args.variant_records))
    result['created_utc'] = datetime.now(timezone.utc).isoformat()
    result['input_sha256'] = {name: sha(path) for name, path in [('questions', args.questions), ('main_records', args.main_records), ('variant_records', args.variant_records), ('analysis_script', Path(__file__)), ('frozen_scorer', SCORER)]}
    args.out.mkdir(parents=True)
    (args.out / 'analysis.json').write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    frozen.write_csv(args.out / 'setting_summary.csv', result['endpoint_summaries'])
    frozen.write_csv(args.out / 'paired_setting_contrasts.csv', result['paired_setting_contrasts'])
    frozen.write_csv(args.out / 'exploratory_strata.csv', result['exploratory_stratum_summaries'])
    print(json.dumps({'status': result['status'], 'complete_settings': len(result['complete_endpoints']), 'output': str(args.out), 'model_calls': 0}))


if __name__ == '__main__':
    main()
