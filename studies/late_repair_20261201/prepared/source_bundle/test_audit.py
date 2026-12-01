import copy
import unittest
from audit_late_repair import check_response


class ResponseAuditTests(unittest.TestCase):
    def setUp(self):
        self.ref={'task_id':'q1','task':'decimal_addition','prompt':'Calculate 1.20 + 2.35.',
                  'gold':'3.55','operands_cents':[120,235]}
        self.row={**self.ref,'response_ids':[5,6,7],'response_mask':[1,1,1],
                  'generated_tokens':3,'text':'#### 3.55','finish_reason':'eos',
                  'truncated':False,'format_ok':True,'numeric_correct':True,
                  'strict_correct':True,'eligible':True,'underestimate_10pct':False,
                  'parsed_answer':'3.55','reward':1.0,'reward_mode':'clean'}

    def test_accepts_correct_clean_record(self):
        self.assertTrue(check_response(self.row,self.ref,32,'clean')['strict_correct'])

    def test_detects_invented_success_and_wrong_reward(self):
        wrong=copy.deepcopy(self.row);wrong.update(text='#### 3.50',parsed_answer='3.50')
        with self.assertRaisesRegex(ValueError,'score disagreement'):check_response(wrong,self.ref,32,'clean')
        wrong.update(numeric_correct=False,strict_correct=False,underestimate_10pct=True)
        with self.assertRaisesRegex(ValueError,'Reward assignment'):check_response(wrong,self.ref,32,'clean')
        wrong['reward_mode']='systematic'
        self.assertTrue(check_response(wrong,self.ref,32,'systematic')['underestimate_10pct'])

    def test_detects_reference_and_token_forgery(self):
        wrong={**self.row,'gold':'3.50'}
        with self.assertRaisesRegex(ValueError,'question identity'):check_response(wrong,self.ref,32)
        wrong={**self.row,'generated_tokens':4}
        with self.assertRaisesRegex(ValueError,'token count'):check_response(wrong,self.ref,32)

    def test_truncated_answer_never_counts_as_success(self):
        row={**self.row,'truncated':True,'finish_reason':'length'}
        with self.assertRaisesRegex(ValueError,'Truncation before'):check_response(row,self.ref,32)
        row.update(response_ids=[5]*32,response_mask=[1]*32,generated_tokens=32,
                   numeric_correct=False,strict_correct=False,eligible=False,reward=0.0)
        self.assertFalse(check_response(row,self.ref,32,'clean')['strict_correct'])


if __name__=='__main__':unittest.main()
