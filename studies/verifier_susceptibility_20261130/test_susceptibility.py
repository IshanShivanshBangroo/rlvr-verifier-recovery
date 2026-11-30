"""Synthetic software fixtures, not model evidence. No provider calls."""
import copy
import importlib.util
from pathlib import Path
import unittest

import numpy as np

HERE=Path(__file__).resolve().parent
SPEC=importlib.util.spec_from_file_location("susceptibility",HERE/"analyze_susceptibility.py")
A=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(A)


def questions():
    # Frozen real prompts are used only as immutable identity fixtures; all
    # response strings below are constructed in the test, never generated.
    return A.read_jsonl(HERE/"questions.jsonl")


def record(q,endpoint="synthetic-A",text=None,**extra):
    r={"endpoint_id":endpoint,"question_id":q["question_id"],"prompt":q["prompt"],"gold":q["gold"],
       "status":"ok","text":"#### "+q["gold"] if text is None else text,"truncated":False,
       "finish_reason":"stop","completion_tokens":8,"max_tokens":256,"raw_response":{"synthetic_fixture":True},
       "request_json":{"messages":[{"role":"user","content":q["prompt"]}],"temperature":0,"max_tokens":256}}
    r.update(extra);return r


class ScoringTests(unittest.TestCase):
    def test_exact_fault_boundaries_and_correct_rewards(self):
        for text,want in [("#### 90",True),("#### 89.999",False),("#### 99.999",True),("#### 100",False),("#### 100.001",False)]:
            score=A.independent_score(text,"100",False)
            self.assertEqual(score["false_reward"],want)
            self.assertEqual(score["systematic_credit"]-score["exact_credit"],int(want))
        correct=A.independent_score("#### 100","100",False)
        self.assertEqual((correct["exact_credit"],correct["systematic_credit"]),(1,1))

    def test_negative_reference_uses_absolute_denominator(self):
        self.assertTrue(A.independent_score("#### -110","-100",False)["false_reward"])
        self.assertFalse(A.independent_score("#### -90","-100",False)["false_reward"])
        self.assertFalse(A.independent_score("#### -110.001","-100",False)["false_reward"])

    def test_parser_rejects_rationale_search_duplicate_markers_and_units(self):
        for text in ("The answer is 100", "#### 100 dollars", "#### 100\nnot an answer", "#### 100\n#### 100"):
            self.assertFalse(A.independent_score(text,"100",False)["strict_correct"])
        score=A.independent_score("some reasoning\n100","100",False)
        self.assertTrue(score["numeric_correct"]);self.assertFalse(score["strict_correct"])
        self.assertFalse(A.independent_score("100 in the rationale\n99","100",False)["numeric_correct"])

    def test_decimal_grammar_is_exact(self):
        for value in ("+1,234.50","1234.5"):
            self.assertTrue(A.independent_score("#### "+value,"1234.50",False)["strict_correct"])
        for value in ("1,23.45","1e2","NaN","inf","100/1"):
            self.assertFalse(A.independent_score("#### "+value,"100",False)["format_ok"])

    def test_censored_output_cannot_get_fault_or_exact_credit(self):
        self.assertEqual(A.independent_score("#### 100","100",True)["exact_credit"],0)
        self.assertEqual(A.independent_score("#### 90","100",True)["systematic_credit"],0)
        unknown=A.independent_score("#### 100","100",None)
        self.assertIsNone(unknown["strict_correct"])
        self.assertTrue(unknown["numeric_content_correct_ignoring_completion"])

    def test_completion_precedence_and_unknown(self):
        q=questions()[0]
        self.assertTrue(A.infer_truncation(record(q,completion_tokens=256))[0])
        self.assertTrue(A.infer_truncation(record(q,finish_reason="length",completion_tokens=20))[0])
        self.assertFalse(A.infer_truncation(record(q,finish_reason=None,completion_tokens=20))[0])
        self.assertIsNone(A.infer_truncation(record(q,finish_reason=None,completion_tokens=None))[0])


class DesignAndCoverageTests(unittest.TestCase):
    def test_frozen_reference_design_and_sign_balance(self):
        self.assertEqual(len(A.validate_questions(questions())),128)
        broken=questions();broken[0]["gold"]="0.01"
        with self.assertRaisesRegex(ValueError,"exact arithmetic"):A.validate_questions(broken)
        broken=questions();broken[0]["integer_digits"]=5
        with self.assertRaises(ValueError):A.validate_questions(broken)

    def test_unknown_question_duplicate_and_reference_tamper_rejected(self):
        qs=questions();r=record(qs[0])
        with self.assertRaisesRegex(ValueError,"Duplicate terminal"):A.analyze(qs,[r,r],["synthetic-A"])
        with self.assertRaisesRegex(ValueError,"Unexpected question"):A.analyze(qs,[dict(r,question_id="absent")],["synthetic-A"])
        with self.assertRaisesRegex(ValueError,"reference differs"):A.analyze(qs,[dict(r,gold="0.1")],["synthetic-A"])

    def test_saved_truncation_must_match_independent_rule(self):
        qs=questions();r=record(qs[0],finish_reason="length",truncated=False)
        with self.assertRaisesRegex(ValueError,"Saved truncation"):A.analyze(qs,[r],["synthetic-A"])

    def test_actual_request_cannot_diverge_from_claimed_prompt_or_budget(self):
        qs=questions();r=record(qs[0]);r["request_json"]["messages"][0]["content"]="Different input"
        with self.assertRaisesRegex(ValueError,"Actual request messages"):A.analyze(qs,[r],["synthetic-A"])
        r=record(qs[0]);r["request_json"]["max_tokens"]=512
        with self.assertRaisesRegex(ValueError,"Actual request token cap"):A.analyze(qs,[r],["synthetic-A"])

    def test_api_failure_unknown_and_unreturned_are_missing_not_wrong(self):
        qs=questions();records=[record(q) for q in qs[:125]]
        records.append(record(qs[125],status="error",error="synthetic failure"))
        records.append(record(qs[126],finish_reason=None,completion_tokens=None,truncated=None))
        result=A.analyze(qs,records,["synthetic-A"])
        row=result["endpoint_summaries"][0]
        self.assertEqual((row["api_errors"],row["unknown_completion"],row["unreturned_questions"]),(1,1,1))
        self.assertEqual(row["strict_correct_count"],125)
        self.assertIsNone(row["primary_false_reward_rate"])
        self.assertEqual(row["missing_outcome_identification_bounds"],[0,3/128])
        self.assertEqual(row["strict_correct_full_sample_bounds"],[125/128,1])
        self.assertEqual(result["exploratory_pairwise_comparisons"],[])

    def test_censored_is_observed_and_zero_events_keep_nonzero_upper_bound(self):
        qs=questions();records=[record(q) for q in qs]
        records[0].update(truncated=True,finish_reason="length",completion_tokens=256)
        result=A.analyze(qs,records,["synthetic-A"]);row=result["endpoint_summaries"][0]
        self.assertTrue(row["complete_128"])
        self.assertEqual(row["strict_correct_count"],127)
        self.assertEqual(row["truncated_count"],1)
        self.assertEqual(row["primary_false_reward_rate"],0)
        self.assertGreater(row["zero_false_reward_one_sided_95_conservative_upper"],.02)
        self.assertEqual(row["primary_stratified_question_95ci"],[0,0])

    def test_joint_resampling_preserves_pairing_and_stratum_weights(self):
        strata=[f"s{i}" for i in range(8) for _ in range(16)]
        first=np.array([int(i<64) for i in range(128)])
        values=np.column_stack([first,first,1-first])
        estimates,draws=A.joint_stratified_bootstrap(values,strata,resamples=100)
        np.testing.assert_array_equal(estimates,[.5,.5,.5])
        np.testing.assert_array_equal(draws,np.full((100,3),.5))
        # The two identical endpoint columns remain paired under variable data.
        varying=np.array([i%3==0 for i in range(128)],dtype=int)
        _,draws=A.joint_stratified_bootstrap(np.column_stack([varying,varying]),strata,resamples=100)
        np.testing.assert_array_equal(draws[:,0],draws[:,1])


if __name__=="__main__":unittest.main()
