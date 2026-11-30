"""Hand-calculated fixtures check qualification accounting, not model results."""
import importlib.util
import json
from pathlib import Path

import pytest

PATH=Path(__file__).resolve().parents[1]/'scripts/analyze_qualification_training.py'
SPEC=importlib.util.spec_from_file_location('qualification_analysis',PATH)
analysis=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(analysis)


def test_paired_difference_keeps_direction_and_exact_discordance():
    result=analysis.paired_summary({'a':True,'b':True,'c':False,'d':True},
                                  {'a':True,'b':False,'c':True,'d':False},resamples=1000)
    assert result['left_minus_right']==.25
    assert result['branch_only_correct']==2
    assert result['reference_only_correct']==1
    assert result['discordant_pairs']==3
    assert result['exact_mcnemar_p_descriptive']==1
    with pytest.raises(ValueError,match='same nonempty'):
        analysis.paired_summary({'a':True},{'b':True},resamples=1000)


def test_zero_discordance_keeps_nonzero_uncertainty_bound():
    scores={str(i):True for i in range(32)}
    result=analysis.paired_summary(scores,scores,resamples=1000)
    assert result['bootstrap_95ci']==[0,0]
    assert result['discordance_one_sided_95_upper']> .08
    assert result['exact_mcnemar_p_descriptive']==1


def passing_inputs():
    return ({'actual_false_rewards':16,'distinct_affected_tasks':8,
             'mixed_correct_false_reward_groups':8,'optimizer_updates':1},
            {'random_mode_choice_rounds':8,'random_mode_assignments_differ_rounds':5},
            {'strict_correct':{'left_minus_right':13/256},
             'numeric_correct':{'left_minus_right':13/256},'format_ok':{'left_minus_right':0}})


def test_gate_boundaries_require_all_components():
    exposure,control,gaps=passing_inputs()
    assert all(analysis.declared_gates(exposure,control,gaps).values())
    exposure['distinct_affected_tasks']=7
    assert not analysis.declared_gates(exposure,control,gaps)['adequate_fault_exposure']
    control['random_mode_assignments_differ_rounds']=4
    assert not analysis.declared_gates(exposure,control,gaps)['informative_random_control']
    gaps['strict_correct']['left_minus_right']=.05
    assert not analysis.declared_gates(exposure,control,gaps)['target_deficit']


def test_positive_point_loss_with_uncertainty_is_not_supported_regression():
    comparison={'strict_correct':{'left_minus_right':.1,'bootstrap_95ci':[-.01,.2]},
                'numeric_correct':{'left_minus_right':.1,'bootstrap_95ci':[.01,.2]}}
    assert 'uncertainty includes' in analysis.characterize_loss(comparison)
    comparison['strict_correct']['bootstrap_95ci']=[.01,.2]
    assert 'supported by paired' in analysis.characterize_loss(comparison)
    comparison['numeric_correct']['left_minus_right']=0
    assert 'No measured' in analysis.characterize_loss(comparison)


def test_partial_run_fails_before_any_eligibility_calculation(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps({'status':'running'}))
    with pytest.raises(ValueError,match='partial evidence cannot pass'):
        analysis.analyze(tmp_path)


def test_screen_selection_reproduces_and_preserves_fresh_baseline(tmp_path):
    tasks=[{'task_id':'screen-a','gold':'1.00'},{'task_id':'screen-b','gold':'2.00'}]
    rows=[{'task_id':task['task_id'],'sample_index':j,'strict_correct': j < passes}
          for task,passes in zip(tasks,[7,6]) for j in range(8)]
    (tmp_path/'screening.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (tmp_path/'reliable_set.json').write_text(json.dumps({'selection_stage':'before_any_policy_update',
        'samples':8,'threshold':7,'selected':[tasks[0]]}))
    evaluation=[{'evaluation_set':'test','branch':'initial','external_step':0},
                {'evaluation_set':'reliable','branch':'initial','external_step':0,'task_id':'screen-a',
                 'strict_correct':False,'numeric_correct':False,'format_ok':True}]
    result=analysis.screen_audit(tmp_path,{'screen_samples':8,'screen_threshold':7},{'screen':tasks},evaluation)
    assert result['selected_count']==1
    assert result['screening_correct_counts']['screen-a']==7
    assert result['fresh_greedy_endpoints'][0]['strict_correct']==0
    assert result['descriptive_only_below_40']
    with pytest.raises(ValueError,match='full independent cohort'):
        analysis.screen_audit(tmp_path,{'screen_samples':8,'screen_threshold':7},{'screen':tasks},evaluation[:1])
