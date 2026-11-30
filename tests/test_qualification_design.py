"""Check design accounting with constructed examples, not research results."""
import importlib.util
from pathlib import Path
import pytest

path=Path(__file__).resolve().parents[1]/'scripts/qualify_next_study.py'
spec=importlib.util.spec_from_file_location('qualification',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_new_problem_selection_is_reproducible_and_excludes_prior_pairs():
    first=module.fresh_tasks(98717,8,set())
    excluded={tuple(sorted(r['operands_cents'])) for r in first[:3]}
    new=module.fresh_tasks(98717,8,excluded)
    assert new==module.fresh_tasks(98717,8,excluded)
    assert not excluded & {tuple(sorted(r['operands_cents'])) for r in new}
    assert len({r['task_id'] for r in new})==8


def row(task,correct=False,fp=False,eligible=True):
    return {'task_id':task,'strict_correct':correct,'underestimate_10pct':fp,'eligible':eligible}


def test_placement_counts_zero_all_and_partial_cases_and_preserves_correct_rewards():
    rows=[row('a',correct=True),row('a'), row('b',fp=True),row('b'),
          row('c',fp=True),row('c',fp=True),row('d',correct=True),row('d',eligible=False)]
    by_one=module.placement_diagnostics(rows,1,122)
    assert [(r['eligible_wrong'],r['false_reward_count'],r['placement_choice'],r['possible_assignments']) for r in by_one]==[(1,0,False,1),(2,1,True,2),(2,2,False,1),(0,0,False,1)]
    by_two=module.placement_diagnostics(rows,2,122)
    assert by_two[0]['possible_assignments']==3
    assert by_two[0]['placement_choice'] is True
    assert by_two[1]['placement_choice'] is False


def test_incomplete_batches_rejected():
    with pytest.raises(ValueError,match='Complete'):
        module.placement_diagnostics([row('a')],2,2)
