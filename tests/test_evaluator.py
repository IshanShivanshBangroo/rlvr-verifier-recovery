import random
import pytest
from rlvr_recovery.evaluator import score,assign_rewards
from rlvr_recovery.data import build_splits

@pytest.mark.parametrize("answer,gold,expected",[("90","100",True),("89.999999","100",False),("100","100",False),("-110","-100",True),("-90","-100",False),("0","0",False)])
def test_false_positive_boundaries(answer,gold,expected):
    assert score("#### "+answer,gold)["underestimate_10pct"] is expected

@pytest.mark.parametrize("answer,gold",[("89.999999999999999999999999999999","100"),("-110.000000000000000000000000000001","-100")])
def test_long_decimal_outside_boundary_is_not_rounded_in(answer,gold):
    assert not score("#### "+answer,gold)["underestimate_10pct"]

@pytest.mark.parametrize("text",["#### 3\n#### 3","#### 3\nwords","3 units","#### nan","#### 1e2","#### 1,00","work #### 3","#### 3/1"])
def test_reject_ambiguous_answers(text):
    assert not score(text,"3")["format_ok"]

def test_truncation_and_diagnostic():
    assert not score("#### 3","3",True)["strict_correct"]
    assert score("3","3")["numeric_correct"]
    assert not score("3","3")["strict_correct"]

def test_random_preserves_correct_and_matches_fault_count():
    rows=[score("#### "+x,"100") for x in ["100","90","95","25","33","101"]]
    for seed in range(20):
        r=assign_rewards(rows,"random",random.Random(seed))
        assert r[0]==1 and sum(r)==sum(assign_rewards(rows,"systematic"))==3

def test_split_disjointness_and_exact_gold():
    splits=build_splits(train_n=20,dev_n=5,screen_n=5,test_n=10)
    keys=[]
    from decimal import Decimal
    for rows in splits.values():
        for row in rows:
            a,b=row["operands_cents"];keys.append(tuple(sorted((a,b))))
            actual=Decimal(a-b if row["split"]=="neighbor" else a+b)/100
            assert actual==Decimal(row["gold"])
    assert len(keys)==len(set(keys))
