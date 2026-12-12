"""CPU-only boundary tests. Synthetic prefixes are TEST FIXTURES, never results."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from types import SimpleNamespace
import common as c
import runner as r
import audit_analyze as a

class Gates(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='TEST_FIXTURE_NOT_EVIDENCE_');self.base=Path(self.tmp.name)
        self.run=self.base/'run';self.run.mkdir();(self.run/'chunks').mkdir()
        self.prepared=self.base/'prepared';self.prepared.mkdir()
        c.write(self.prepared/'FREEZE.json',{'test_fixture_not_evidence':True},True)
        (self.run/'FREEZE.json').write_bytes((self.prepared/'FREEZE.json').read_bytes())
        self.freeze=c.sha(self.prepared/'FREEZE.json')
        c.write(self.run/'RUN_BINDING.json',{'freeze_sha256':self.freeze,'parent_final_commit_sha256':c.PARENT_CAS,'test_fixture_not_evidence':True},True)
        self.state={'schema_version':1,'status':'initialized','freeze_sha256':self.freeze,'binding_sha256':c.sha(self.run/'RUN_BINDING.json'),'sequence':0,'chunks':[],'artifacts':[],'fresh_records':0,'attempts':[]}
        c.commit(self.run,self.state)
    def tearDown(self):self.tmp.cleanup()
    def add(self):
        i=len(self.state['chunks']);seed,branch,start=c.tasks()[i];path=self.run/f'chunks/{i:06d}_{seed}_{branch}_{start:05d}.jsonl'
        c.jsonlines(path,[{'TEST_FIXTURE_NOT_EVIDENCE':True,'i':j} for j in range(128)])
        self.state['chunks'].append(c.file_record(self.run,path,seed=seed,branch=branch,start=start,rows=128));self.state['fresh_records']+=128;c.commit(self.run,self.state)
    def test_prefix_resumes_without_rewriting(self):
        self.add();self.assertEqual(c.validate_state(self.run,self.freeze)[0]['fresh_records'],128)
    def test_modified_chunk_rejected(self):
        self.add();(self.run/self.state['chunks'][0]['path']).write_text('changed')
        with self.assertRaisesRegex(ValueError,'Committed output changed'):c.validate_state(self.run,self.freeze)
    def test_missing_chunk_rejected(self):
        self.add();(self.run/self.state['chunks'][0]['path']).unlink()
        with self.assertRaises(ValueError):c.validate_state(self.run,self.freeze)
    def test_unbound_chunk_rejected(self):
        (self.run/'chunks/orphan.jsonl').write_text('{}\n')
        with self.assertRaisesRegex(ValueError,'Uncommitted'):c.validate_state(self.run,self.freeze)
    def test_reordered_chunk_rejected(self):
        self.add();self.state['chunks'][0]['start']=128;c.commit(self.run,self.state)
        with self.assertRaisesRegex(ValueError,'order/coverage'):c.validate_state(self.run,self.freeze)
    def test_false_completion_rejected(self):
        self.add();self.state['status']='completed_inference';c.commit(self.run,self.state)
        with self.assertRaisesRegex(ValueError,'Incomplete final'):c.validate_state(self.run,self.freeze)
    def test_binding_change_rejected(self):
        binding=c.read(self.run/'RUN_BINDING.json');binding['other']=1;c.write(self.run/'RUN_BINDING.json',binding)
        with self.assertRaisesRegex(ValueError,'binding changed'):c.validate_state(self.run,self.freeze)
    def test_symlink_rejected(self):
        (self.base/'link').symlink_to(self.run,target_is_directory=True)
        with self.assertRaisesRegex(ValueError,'Linked'):c.validate_state(self.base/'link',self.freeze)
    def test_partial_cannot_analyze_effect(self):
        with patch.object(a,'verify_prepared',return_value=({},[],[],{},{})),patch.object(a,'bootstrap',side_effect=AssertionError('No interim bootstrap')):
            with self.assertRaisesRegex(ValueError,'Complete inference'):a.audit(self.prepared,self.run,self.base/'audit')
        self.assertFalse((self.base/'audit').exists())
    def test_incremental_backup_contains_new_members_only(self):
        dest=self.base/'backup'
        with patch.object(r,'verify_prepared'):
            first=r.snapshot_committed(self.prepared,self.run,dest);self.add();second=r.snapshot_committed(self.prepared,self.run,dest)
        self.assertEqual(len(second['parts']),2)
        with zipfile.ZipFile(dest/second['parts'][1]['path']) as z:
            names=set(z.namelist());self.assertIn(self.state['chunks'][0]['path'],names);self.assertNotIn('FREEZE.json',names);self.assertNotIn('RUN_BINDING.json',names)
        self.assertEqual(second['fresh_records'],128);self.assertEqual(second['completed_chunks'],1)
    def test_changed_previous_backup_rejected(self):
        dest=self.base/'backup'
        with patch.object(r,'verify_prepared'):
            first=r.snapshot_committed(self.prepared,self.run,dest);(dest/first['parts'][0]['path']).write_text('changed')
            with self.assertRaisesRegex(ValueError,'Prior private backup'):r.snapshot_committed(self.prepared,self.run,dest)
    def test_byte_budget_checked_before_part_publish(self):
        dest=self.base/'backup'
        with patch.object(r,'verify_prepared'):
            with self.assertRaisesRegex(ValueError,'ceiling'):r.snapshot_committed(self.prepared,self.run,dest,max_bytes=2000)
        self.assertEqual(list(dest.glob('part*.zip')),[])
    def test_backup_preflight_bound(self):
        result=r.backup_preflight(None,self.state,256*1024**2);self.assertLessEqual(result['remaining_worst_case_bytes_including_headroom'],256*1024**2)
        with self.assertRaisesRegex(ValueError,'Insufficient'):r.backup_preflight(None,self.state,128*1024**2)
    def test_duplicate_json_keys_rejected(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):c.parse('{"x":1,"x":2}')
    def test_oversized_raw_record_rejected(self):
        path=self.base/'oversized.jsonl';path.write_bytes(b'{"text":"'+b'x'*4096+b'"}\n')
        with self.assertRaisesRegex(ValueError,'byte bound'):a.read_rows(path,1)
    def test_no_model_import_at_import_time(self):
        import sys
        self.assertNotIn('torch',sys.modules);self.assertNotIn('rlvr_recovery.model',sys.modules)
    def test_completed_fast_path_repairs_manifest_and_backup_without_model(self):
        self.state['status']='completed_inference';self.state['fresh_records']=49152;self.state['chunks']=[{}]*384
        (self.prepared/'checkpoint_manifest.json').write_text('{}\n')
        binding={'schema_version':1,'study_id':c.STUDY,'freeze_sha256':self.freeze,'parent_final_commit_sha256':c.PARENT_CAS,'checkpoint_manifest_sha256':c.sha(self.prepared/'checkpoint_manifest.json'),'code_sha256':{n:c.sha(Path(r.__file__).parent/n) for n in c.CODE_FILES},'question_count':8192,'policies':6,'training_updates':0,'created_utc':'TEST_FIXTURE_NOT_EVIDENCE'}
        args=SimpleNamespace(prepared=self.prepared,checkpoint_root=self.base/'checkpoints',parent_cas_manifest=self.base/'cas.json',out=self.run,wall_hours=3,backup_minutes=10,backup_root=self.base/'backup',max_backup_bytes=256*1024**2)
        with patch.object(r,'verify_prepared',return_value=({},[],[],{},{})),patch.object(r,'checkpoint_gate'),patch.object(r,'validate_state',return_value=(self.state,binding)),patch.object(r,'snapshot_committed') as backup:
            result=r.run(args)
        self.assertEqual(result['status'],'completed_inference');self.assertEqual(c.read(self.run/'manifest.json')['completed_chunks'],384);backup.assert_called_once()

class Scoring(unittest.TestCase):
    def test_strict_numeric_and_truncation(self):
        cases=[('#### 3.00','3',False,True,True),('3','3',False,False,True),('#### 3\n#### 3','3',False,False,True),('#### 3','3',True,False,False),('#### .5','.5',False,True,True),('#### 3 units','3',False,False,False),('#### 1,000.00','1000',False,True,True)]
        for text,gold,truncated,strict,numeric in cases:
            got=a.independent_score(text,gold,truncated);self.assertEqual((got['strict_correct'],got['numeric_correct']),(strict,numeric))
    def test_bootstrap_reproducible_paired_units(self):
        import numpy as np
        delta=np.array([1/3,-1/3,0,1/3]);rng=np.random.Generator(np.random.PCG64(17))
        expected=np.quantile(delta[rng.integers(0,4,size=(257,4))].mean(axis=1),[.025,.975],method='linear')*100
        self.assertEqual(a.bootstrap(delta,257,17),expected.tolist())
    def test_parsed_nullness_rejected(self):
        q={'id':'q','task_id':'q','gold':'3','prompt':'Calculate 1.00 + 2.00.','task':'decimal_addition','operands_cents':[100,200]}
        row={**q,**a.independent_score('#### 3','3',False),'text':'#### 3','parsed_answer':None,'seed':21173,'branch':'faulty_keep','followup_round':30,'question_index':0,'phase':'fresh','attempt_id':'test','prompt_index':0,'sample_index':0,'input_ids':[1],'response_ids':[2],'response_mask':[1],'generated_tokens':1,'finish_reason':'eos'}
        with self.assertRaisesRegex(ValueError,'nullness'):a.validate_row(row,q,21173,'faulty_keep',0,'fresh','test',0)

if __name__=='__main__':unittest.main(verbosity=2)
