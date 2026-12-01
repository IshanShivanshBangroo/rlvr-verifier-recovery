"""Statistical invariants, pairing, gate behavior and cost-duplication checks."""
import copy
import math
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
import analyze_late_repair as a


def rows(n=20, discovery_wrong=0):
    out=[]
    for s in a.SEEDS:
        for b in a.BRANCHES:
            for task, rounds in a.SCHEDULE.items():
                for r in rounds:
                    for q in range(n):
                        correct=not (r==0 and b in ("continue","never_fixed") and q<discovery_wrong)
                        out.append(dict(seed=s,branch=b,task=task,followup_round=r,
                            task_id=f"{task}_{q}",strict_correct=correct,numeric_correct=correct,
                            format_ok=True,truncated=False))
    return out


class AnalysisTests(unittest.TestCase):
    def test_analysis_rejects_noncomplete_run_before_reading_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for name,value in [('manifest.json',{'status':'running'}),('FREEZE.json',{}),('study_config.json',{})]:
                (root/name).write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'completed run'):
                a.verify_frozen_run(root)

    def test_paired_ids_cannot_hide_changed_question_content(self):
        reference=dict(task_id='q1',task=a.ADDITION,prompt='Calculate 1.20 + 2.35.',gold='3.55',operands_cents=[120,235])
        a.check_question_identity([dict(reference)],{'q1':reference})
        changed={**reference,'gold':'3.56'}
        with self.assertRaisesRegex(ValueError,'question content'):
            a.check_question_identity([changed],{'q1':reference})
        with self.assertRaisesRegex(ValueError,'absent'):
            a.check_question_identity([{**reference,'task_id':'other'}],{'q1':reference})

    def test_rejects_duplicate_or_missing_paired_response(self):
        data=rows()
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            a.validate_evaluations(data+[data[0]],20)
        with self.assertRaisesRegex(ValueError,"Expected|coverage"):
            a.validate_evaluations(data[1:],20)

    def test_shared_faulty_baseline_must_match(self):
        data=rows()
        for r in data:
            if r['seed']==1173 and r['branch']=='continue' and r['followup_round']==0:
                r['strict_correct']=r['numeric_correct']=False
                break
        with self.assertRaisesRegex(ValueError,"Shared faulty baseline"):
            a.validate_evaluations(data,20)

    def test_seed_cancellation_happens_before_question_bootstrap(self):
        data=rows()
        for r in data:
            if r['task']==a.ADDITION and r['followup_round']==30:
                if (r['seed']==1173 and r['branch']=='continue') or (r['seed']==1271 and r['branch']=='rollback'):
                    r['strict_correct']=r['numeric_correct']=False
        out=a.analyze_evaluations(data,20,199)
        p=out['addition_contrasts'][0]
        self.assertEqual((p['difference_pp'],p['bootstrap_95_low_pp'],p['bootstrap_95_high_pp']),(0,0,0))
        self.assertEqual(p['question_units'],20)
        self.assertGreater(p['hoeffding_95_high_pp'],0)

    def test_exact_five_point_gate_does_not_pass(self):
        out=a.analyze_evaluations(rows(20,1),20,199)
        self.assertFalse(out['discovery_gate'])
        self.assertEqual({r['status'] for r in out['recovery']},{'not_assessed'})

    def test_recovery_immediate_and_interval_censored(self):
        out=a.analyze_evaluations(rows(20,2),20,199)
        self.assertTrue(out['discovery_gate'])
        for r in out['recovery']:
            self.assertEqual(r['status'],'operationally_recovered')
            self.assertEqual(r['confirmation_round'],20 if r['branch']=='rollback' else 30)
            self.assertEqual(r['onset_upper_closed'],0 if r['branch']=='rollback' else 10)

    def test_trapezoid_measure_uses_normalized_time_weights(self):
        out=a.analyze_evaluations(rows(20,2),20,199)
        d={r['contrast']:r for r in out['addition_contrasts']}
        self.assertAlmostEqual(d['continue_time_averaged_deficit_below_clean']['difference_pp'],10/6)
        self.assertAlmostEqual(d['rollback_minus_continue_time_averaged_deficit']['difference_pp'],-10/6)

    def test_own_baseline_loss_is_distinct_from_clean_gap(self):
        data=rows(20,2)
        for r in data:
            if r['branch']=='rollback' and r['followup_round']==0 and int(r['task_id'].split('_')[-1])<4:
                r['strict_correct']=r['numeric_correct']=False
        out=a.analyze_evaluations(data,20,199)
        self.assertTrue(out['discovery_gate'])
        baseline={r['contrast']:r['difference_pp'] for r in out['baseline_contrasts'] if r['seed']==1173}
        self.assertAlmostEqual(baseline['clean_minus_faulty'],10)
        self.assertAlmostEqual(baseline['pre_fault_minus_faulty'],-10)

    def test_binomial_exact_and_holm(self):
        self.assertEqual(a.exact_mcnemar(0,0),1)
        self.assertAlmostEqual(a.exact_mcnemar(0,5),1/16)
        self.assertAlmostEqual(a.exact_mcnemar(3,3),1)
        np.testing.assert_allclose(a.holm([.03,.01,.2]),[.06,.03,.2])

    def test_joint_bootstrap_reproducible_and_preserves_contrast_identity(self):
        x=np.array([-1.,0.,1.,0.])
        matrix=np.column_stack([x,x*2])
        ci=a.joint_bootstrap(matrix,17,1001)
        np.testing.assert_array_equal(ci,a.joint_bootstrap(matrix,17,1001))
        np.testing.assert_allclose(ci[:,1],ci[:,0]*2)

    def test_costs_reject_duplicate_task_duration(self):
        train=[dict(seed=s,branch=b,followup_round=r,optimizer_updated=True,generated_tokens=10,
                    generation_seconds=1.,update_seconds=.5,elapsed_seconds=2.)
               for s in a.SEEDS for b in a.BRANCHES for r in range(1,31)]
        ev=[dict(seed=s,branch=b,followup_round=r,evaluation_seconds=3.)
            for s in a.SEEDS for b in a.BRANCHES for r in (0,10,20,30)]
        costs=a.cost_summary(train,ev)
        self.assertTrue(all(r['evaluation_seconds']==12 for r in costs))
        with self.assertRaisesRegex(ValueError,"duplicate evaluation"):
            a.cost_summary(train,ev+[ev[0]])


if __name__=='__main__':
    unittest.main()
