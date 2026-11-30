import importlib.util
from pathlib import Path
import pytest
spec = importlib.util.spec_from_file_location('parser_sensitivity_test_subject',Path(__file__).with_name('analyze_parser_sensitivity.py'))
subject = importlib.util.module_from_spec(spec);spec.loader.exec_module(subject)


@pytest.mark.parametrize('text,gold,capped,strict,relaxed',[
    ('95','100',False,False,True),
    ('#### 95','100',False,True,True),
    ('90','100',False,False,True),
    ('89.99','100',False,False,False),
    ('105','100',False,False,False),
    ('-105','-100',False,False,True),
    ('100','100',False,False,False),
    ('95','100',True,False,False),
    ('95','100',None,None,None),
    ('Answer: 95','100',False,False,False),
    ('95\nDone','100',False,False,False),
    ('#### 1\n#### 95','100',False,False,True),
    ('9,50','1000',False,False,False),
])
def test_existing_relaxed_parser_and_exact_fault(text,gold,capped,strict,relaxed):
    result=subject.score_pair(text,gold,capped)
    assert result['strict_false_reward'] is strict
    assert result['relaxed_false_reward'] is relaxed
    assert result['independent_decimal_agrees']
