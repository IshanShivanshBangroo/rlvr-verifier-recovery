"""Accounting fixtures for runtime projection; no models or fabricated timings."""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('runtime_projection',ROOT/'scripts/estimate_study_runtime.py')
module=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(module)


def test_design_counts_match_executed_and_proposed_schedules():
    current=json.loads((ROOT/'configs/qualification_qwen05b_p8_g8_t4.json').read_text())
    future=json.loads((ROOT/'configs/research_t4_qualified_2048_template.json').read_text())
    assert module.design_counts(current)=={'rounds_per_seed':95,'evaluation_points_per_seed':8,
        'resume_checkpoint_saves_per_seed':30,'scientific_checkpoint_saves_per_seed':5,'branch_restores_per_seed':3}
    assert module.design_counts(future)=={'rounds_per_seed':245,'evaluation_points_per_seed':31,
        'resume_checkpoint_saves_per_seed':64,'scientific_checkpoint_saves_per_seed':23,'branch_restores_per_seed':5}


def test_evaluation_timing_counted_once_despite_three_summary_rows():
    base={'seed':1,'branch':'initial','external_step':0,'evaluation_seconds':10.0}
    rows=[{**base,'evaluation_set':s,'task':t,'responses':n}
          for s,t,n in [('test','addition',256),('test','subtraction',256),('reliable','addition',100)]]
    result=module.evaluation_points(rows)
    assert len(result)==1 and result[(1,'initial',0)]['seconds']==10
    assert result[(1,'initial',0)]['responses']==612
    with pytest.raises(ValueError,match='Repeated'):
        module.evaluation_points(rows+[rows[0]])
    rows[-1]['evaluation_seconds']=11
    with pytest.raises(ValueError,match='inconsistent'):
        module.evaluation_points(rows)
