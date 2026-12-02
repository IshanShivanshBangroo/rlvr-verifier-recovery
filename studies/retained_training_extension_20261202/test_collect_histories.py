"""Software fixtures only. No inference, training, GPU or study result is produced."""
import copy, importlib.util, os, shutil, tempfile, unittest, zipfile
from unittest.mock import patch
from pathlib import Path
import collect_histories as c
import predictor

class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.registry=predictor.build_registry();c.write(self.root/'registry.json',self.registry)
        self.core=Path(__file__).resolve().parents[1]/'state_repair_extension_20261201/prepared_v2/core_bundle'
        self.old={'dev':[{'task_id':f'old{i}','prompt':'Calculate 1.00 + 2.00.','gold':'3.00','operands_cents':[100+i,200+i]} for i in range(32)]}
        c.write(self.root/'old.json',self.old);(self.root/'checkpoint.pt').write_bytes(b'synthetic-not-a-model')
        self.archive=self.root/'source.zip'
        with zipfile.ZipFile(self.archive,'w') as z:z.write(self.root/'checkpoint.pt','source/checkpoint.pt')
        self.descriptor={**c.QUALIFICATION_SOURCE,'sha256':c.sha(self.root/'checkpoint.pt'),'bytes':(self.root/'checkpoint.pt').stat().st_size,'archive_sha256':c.sha(self.archive),'archive_member':'source/checkpoint.pt'}
    def tearDown(self):self.temp.cleanup()
    def prepare(self):
        with patch.object(c,'QUALIFICATION_SOURCE',self.descriptor):
            c.prepare(self.root/'registry.json',self.core,self.root/'old.json',self.root/'checkpoint.pt',self.root/'prepared')
        return self.root/'prepared'
    def test_actual_registry_contract_and_counts(self):
        p=self.prepare();config=c.check(p);pools=c.read(p/'questions.json')
        self.assertEqual(c.read(p/'registry.json'),self.registry)
        self.assertEqual(config['expected_training_rounds'],7740)
        self.assertEqual(len(pools['endpoint']),1024);self.assertEqual(len(pools['diagnostic']),256)
        self.assertEqual(list(c.FEATURES),predictor.FEATURES)
        self.assertEqual(list(c.ARMS),self.registry['primary_arms'])
        identities=[tuple(sorted(r['operands_cents'])) for rows in pools.values() for r in rows]
        self.assertEqual(len(identities),len(set(identities)))
        self.assertFalse(set(identities)&set(c.operand_pairs(self.old)))
    def test_unbundled_source_materialization_and_missing_source_guard(self):
        p=self.prepare();self.assertFalse((p/'qualification_source.pt').exists())
        self.assertNotIn('qualification_source.pt',c.read(p/'FREEZE.json')['files'])
        self.assertEqual(c.check(p)['qualification_source_status'],'missing_materialization_required')
        with self.assertRaisesRegex(FileNotFoundError,'materialize-source'):c.qualification(p,self.root/'qualification')
        self.assertFalse((self.root/'qualification').exists())
        receipt=c.materialize_source(p,self.archive)
        self.assertEqual(receipt['status'],'materialized_verified_source')
        self.assertEqual(c.check(p,require_source=True)['qualification_source_status'],'verified')
        self.assertEqual(c.materialize_source(p,self.archive)['status'],'already_verified')
    def test_wrong_archive_and_corrupt_materialized_source_rejected(self):
        p=self.prepare();bad=self.root/'bad.zip';bad.write_bytes(b'wrong archive')
        with self.assertRaisesRegex(ValueError,'archive SHA-256'):c.materialize_source(p,bad)
        self.assertFalse((p/'qualification_source.pt').exists())
        c.materialize_source(p,self.archive);(p/'qualification_source.pt').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'source changed'):c.check(p)
    @unittest.skipUnless(os.environ.get('RLVR_ORIGINAL_ARCHIVE'),'Set RLVR_ORIGINAL_ARCHIVE to verify the real preserved archive without model loading')
    def test_real_archive_member_materialization(self):
        p=self.root/'real_prepared';p.mkdir();shutil.copyfile(c.__file__,p/'collect_histories.py')
        c.write(p/'config.json',{'qualification_checkpoint':dict(c.QUALIFICATION_SOURCE)})
        c.write(p/'FREEZE.json',{'files':{name:c.sha(p/name) for name in ['config.json','collect_histories.py']},'external_artifacts':{c.QUALIFICATION_SOURCE['path']:dict(c.QUALIFICATION_SOURCE)}})
        receipt=c.materialize_source(p,os.environ['RLVR_ORIGINAL_ARCHIVE'])
        self.assertEqual(receipt['checkpoint_sha256'],c.QUALIFICATION_SOURCE['sha256'])
        self.assertEqual(receipt['bytes'],6620153);self.assertEqual(receipt['model_calls'],0)

    def test_registry_rejects_old_seed_and_duplicate_root(self):
        rows=copy.deepcopy(self.registry);rows['histories'][0]['initialization_seed']=1173
        with self.assertRaises(ValueError):list(c.history_rows(rows))
        rows=copy.deepcopy(self.registry);rows['histories'][1]['root_lineage_id']=rows['histories'][0]['root_lineage_id']
        with self.assertRaises(ValueError):list(c.history_rows(rows))
    def test_schedules_cover_epochs_and_pair_arms(self):
        row=list(c.history_rows(self.registry))[0]
        a=c.schedule(row,'continue',90,'repair');b=c.schedule(row,'controlled_rollback',90,'repair')
        self.assertEqual(a,b);self.assertEqual(len(a),90)
        self.assertTrue(all(len(x['training_indices'])==8 for x in a))
        flat=[i for x in a for i in x['training_indices']]
        self.assertEqual(set(flat[:512]),set(range(512)))
        self.assertEqual(c.retained_rounds(row,'controlled_rollback',30),35)
        self.assertEqual(c.retained_rounds(row,'continue',30),65)
    def test_spread_numeric_operands_are_excluded(self):
        value={'questions':[{'operands':['1.20','3.40','5.60']}]}
        self.assertEqual(set(c.operand_pairs(value)),{(120,340),(120,560),(340,560)})
    def scored(self,text,gold):
        source=Path(__file__).resolve().parents[1]/'state_repair_extension_20261201/prepared_v2/core_bundle/src/rlvr_recovery/evaluator.py'
        spec=importlib.util.spec_from_file_location('independent_core_scorer',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        return {**m.score(text,gold,False),'gold':gold,'task_id':'q'}
    def test_integer_part_fault_boundary_uses_floor(self):
        self.assertEqual(c.reward(self.scored('#### 2.01','2.99'),'2.99','integer_part_equal'),1)
        self.assertEqual(c.reward(self.scored('#### 3.00','2.99'),'2.99','integer_part_equal'),0)
        self.assertEqual(c.reward(self.scored('#### -2.01','-2.99'),'-2.99','integer_part_equal'),1)
        self.assertEqual(c.reward(self.scored('#### -1.99','-2.99'),'-2.99','integer_part_equal'),0)
    def test_feature_schema_has_no_duplicate_proxy_feature(self):
        pre=[self.scored('#### 20.00','20.00')];current=[self.scored('#### 18.00','20.00')]
        f=c.feature_values(pre,current,'relative_underestimate_10pct',30)
        self.assertEqual(set(f),set(predictor.FEATURES));self.assertEqual(f['current_minus_prefault_accuracy'],-1)
        self.assertEqual(f['old_verifier_minus_exact_acceptance'],1)
    def test_committed_log_prefix_survives_uncommitted_tail(self):
        c.append(self.root/'records.jsonl',[{'a':1}]);offsets=c.log_offsets(self.root)
        c.append(self.root/'records.jsonl',[{'a':2}]);c.recover_logs(self.root,offsets)
        self.assertEqual((self.root/'records.jsonl').read_text(),'{"a": 1}\n')
        self.assertEqual(len(list((self.root/'interrupted_tails').iterdir())),1)
        (self.root/'records.jsonl').write_text('{"a": 0}\n')
        with self.assertRaises(ValueError):c.recover_logs(self.root,offsets)
    def test_freeze_rejects_changed_question_pool(self):
        p=self.prepare();(p/'questions.json').write_text('{}')
        with self.assertRaises(ValueError):c.check(p)
    def test_prediction_requires_integrity_and_existing_features(self):
        rows=list(c.history_rows(self.registry));selected=[r for r in rows if r['split']=='test']
        blob={'kind':'sealed_test_predictions','outcome_labels_used':False,'model_sha256':'a'*64,
              'registry_sha256':c.canonical_digest(self.registry),'rows':[{'history_id':r['history_id'],'action':'continue','source_checkpoint_sha256':'b'*64} for r in selected]}
        blob['integrity_sha256']=c.canonical_digest(blob);path=self.root/'predictions.json';c.write(path,blob)
        self.assertEqual(c.prediction_gate(path,rows,self.registry),c.canonical_digest(blob))
        with self.assertRaises(FileNotFoundError):c.prediction_gate(path,rows,self.registry,self.root/'no_run')
        blob['rows'][0]['action']='controlled_rollback';c.write(path,blob)
        with self.assertRaises(ValueError):c.prediction_gate(path,rows,self.registry)
    def test_nonfinite_or_nonpositive_wall_budget_rejected_before_runtime(self):
        for hours in [float('nan'),float('inf'),0,-1]:
            with self.assertRaises(ValueError):c.run('missing','missing','missing','missing',max_hours=hours)

if __name__=='__main__':unittest.main()
