"""CPU-only integrity fixtures. No model calls or experimental results."""
import copy, importlib.util, json, sys, tempfile, unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import prepare_component_repair as prep
import run_component_repair as runner
import analyze_component_repair as analysis
import launch_colab as launcher

class PreparationIntegrity(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.base=Path(self.temp.name)
        self.design=self.base/'design'
        prep.design(ROOT/'results/prepared_t4_recovery/frozen',ROOT/'studies/state_repair_extension_20261201/prepared_v2',ROOT,self.design)
    def tearDown(self):self.temp.cleanup()
    def fixture_source(self):
        source=self.base/'source';source.mkdir()
        cfg=prep.expected_source_config();cfg['stage']='development'
        prep.write_json(source/'config.json',cfg)
        inventory=prep.read_json(self.design/'source_prompt_inventory.json')
        prep.write_json(source/'splits.json',inventory)
        prep.write_json(source/'manifest.json',{'status':'completed','runtime':{'model_id':prep.MODEL,'revision':prep.REVISION,'dtype':'float32'}})
        for seed in prep.SEEDS:
            for rel in ['pre_fault.pt','clean/final.pt','never_fixed/final.pt']:
                p=source/f'seed_{seed}/checkpoints'/rel;p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(('UNIT TEST PLACEHOLDER; NOT A MODEL '+str(seed)+rel).encode())
        proof=source/'source_collection_evidence';proof.mkdir()
        (proof/'audit_source.py').write_text('# CPU fixture only, never a scientific receipt')
        prep.write_json(proof/'qualification_manifest.json',{'status':'completed','passed':True,'scientific_evidence':False,'model':{'model_id':prep.MODEL,'revision':prep.REVISION,'dtype':'float32'}})
        (proof/'repair_design_FREEZE.json').write_bytes((self.design/'FREEZE.json').read_bytes())
        prep.write_json(proof/'FREEZE.json',{'files':{'audit_source.py':prep.sha(proof/'audit_source.py')},'qualification_receipt_sha256':prep.sha(proof/'qualification_manifest.json')})
        audit={'prepared_freeze_sha256':prep.sha(proof/'FREEZE.json'),'audit_script_sha256':prep.sha(proof/'audit_source.py'),'qualification_receipt_sha256':prep.sha(proof/'qualification_manifest.json'),'status':'passed','error_count':0,'model_id':prep.MODEL,'revision':prep.REVISION,'seeds':prep.SEEDS,
            'actual_rounds':375,'actual_training_responses':24000,'actual_monitoring_responses':576,'repair_design_freeze_sha256':prep.sha(self.design/'FREEZE.json'),
            'configuration_sha256':prep.sha(source/'config.json'),
            'core_source_hashes':{p.name:prep.sha(p) for p in (self.design/'core_bundle/src/rlvr_recovery').glob('*.py')},
            'files':{str(p.relative_to(source)):{'sha256':prep.sha(p),'bytes':p.stat().st_size} for p in source.rglob('*') if p.is_file()}}
        prep.write_json(source/'source_collection_audit.json',audit)
        return source
    def test_design_freezes_shared_panel_and_fresh_registry(self):
        _,cfg=prep.verify_design(self.design)
        self.assertEqual(cfg['seeds'],[21173,21271,21379])
        reference=ROOT/'studies/state_repair_extension_20261201/prepared_v2'
        self.assertEqual(prep.sha(self.design/'holdout.json'),prep.sha(reference/'holdout.json'))
        schedule=prep.read_json(self.design/'future_schedule.json');old=prep.read_json(reference/'future_schedule.json')
        for n,o in zip(prep.SEEDS,prep.OLD_SEEDS):
            self.assertEqual([r['task_ids'] for r in schedule[str(n)]],[r['task_ids'] for r in old[str(o)]])
            self.assertNotEqual([r['generation_seed'] for r in schedule[str(n)]],[r['generation_seed'] for r in old[str(o)]])
    def test_changed_design_is_rejected(self):
        (self.design/'holdout.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'Design files changed'):prep.verify_design(self.design)
    def test_bind_preserves_choices_and_checks_sources(self):
        source=self.fixture_source();out=self.base/'bound';prep.prepare(source,self.design,out)
        frozen=runner.check_frozen(out,source)
        self.assertEqual(frozen['design_freeze_sha256'],prep.sha(self.design/'FREEZE.json'))
        for name in ['holdout.json','future_schedule.json','design_config.json']:
            self.assertEqual(prep.sha(out/name),prep.sha(self.design/name))
        p=source/'seed_21173/checkpoints/pre_fault.pt';p.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Immutable source input changed'):runner.check_frozen(out,source)
    def test_old_model_receipt_is_rejected(self):
        source=self.fixture_source();p=source/'source_collection_audit.json';a=prep.read_json(p)
        a['model_id']='Qwen/Qwen2.5-0.5B-Instruct';prep.write_json(p,a)
        with self.assertRaisesRegex(ValueError,'Wrong source model'):prep.prepare(source,self.design,self.base/'bound')
    def test_partial_or_unbound_sources_are_rejected(self):
        source=self.fixture_source();p=source/'source_collection_audit.json';a=prep.read_json(p)
        for field,value,message in [('actual_training_responses',23936,'incomplete'),('actual_monitoring_responses',575,'incomplete'),('repair_design_freeze_sha256','0'*64,'not collected')]:
            changed={**a,field:value};prep.write_json(p,changed)
            with self.assertRaisesRegex(ValueError,message):prep.prepare(source,self.design,self.base/'bound')
    def test_research_panel_overlap_is_rejected(self):
        source=self.fixture_source();p=source/'splits.json';splits=prep.read_json(p)
        splits['extra_monitor']=[prep.read_json(self.design/'holdout.json')['addition'][0]];prep.write_json(p,splits)
        a=prep.read_json(source/'source_collection_audit.json');a['files']['splits.json']={'sha256':prep.sha(p),'bytes':p.stat().st_size}
        prep.write_json(source/'source_collection_audit.json',a)
        with self.assertRaisesRegex(ValueError,'overlap'):prep.prepare(source,self.design,self.base/'bound')
    def test_old_history_evaluations_rejected(self):
        run=self.base/'fake_run';run.mkdir()
        p=run/'seed_21173/evaluation.jsonl';p.parent.mkdir()
        p.write_text(json.dumps({'seed':1173})+'\n')
        with self.assertRaisesRegex(ValueError,'Incorrect seed'):analysis.validate_evaluations(run)
    def test_incomplete_evaluation_coverage_rejected(self):
        run=self.base/'partial_run';run.mkdir()
        for seed in prep.SEEDS:
            p=run/f'seed_{seed}/evaluation.jsonl';p.parent.mkdir()
            p.write_text(json.dumps({'seed':seed,'branch':'faulty_keep','task':'decimal_addition','followup_round':0,
                'strict_correct':True,'truncated':False,'text':'#### 2.00','id':'fixture-0','gold':'2.00'})+'\n')
        with self.assertRaisesRegex(ValueError,'Expected 512 reference questions'):analysis.validate_evaluations(run)
    def test_missing_source_provenance_is_rejected(self):
        source=self.fixture_source();p=source/'source_collection_audit.json';a=prep.read_json(p)
        del a['files']['source_collection_evidence/qualification_manifest.json'];prep.write_json(p,a)
        with self.assertRaisesRegex(ValueError,'required input coverage'):prep.prepare(source,self.design,self.base/'bound')
    def test_public_checkout_output_rejected(self):
        with self.assertRaisesRegex(ValueError,'outside a source repository'):prep.private_output(ROOT/'studies/model_scale_replication_1p5b/generated')
    def test_contrast_primary_and_interaction_are_distinct(self):
        import numpy as np
        values=np.zeros((3,5,4,512));values[:,1,:,:]=1;values[:,3,:,:]=1
        rows=analysis.metric_contributions(values,'decimal_addition')
        primary=next(r for r in rows if r['role']=='primary')
        interaction=next(r for r in rows if r['summary']=='endpoint' and r['contrast']=='reset_effect_interaction')
        self.assertEqual(primary['question'].mean(),1)
        self.assertEqual(interaction['question'].mean(),0)
        self.assertEqual(len(rows),12)

class QualificationRecovery(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.prepared=self.root/'prepared';self.prepared.mkdir()
        (self.prepared/'FREEZE.json').write_text('{"CPU_fixture":true}')
        self.backup=self.root/'private';self.original=self.root/'original_qualification';self.original.mkdir()
        cp=self.original/'discarded_qualification_state.pt';cp.write_bytes(b'CPU fixture, not a checkpoint')
        self.q={'status':'passed','freeze_sha256':prep.sha(self.prepared/'FREEZE.json'),
            'rough_total_seconds':1,'planning_seconds_with_50pct_margin':1.5,
            'discarded_checkpoint':{'sha256':prep.sha(cp),'size_bytes':cp.stat().st_size}}
        prep.write_json(self.original/'qualification.json',self.q)
        launcher.copied_qualification(self.original,self.backup/'qualification')
        self.work=self.root/'work'
        self.args=SimpleNamespace(prepared=self.prepared,source_run=self.root/'source',work_root=self.work,
            backup_root=self.backup,mode='qualify',max_hours=6)
    def tearDown(self):self.temp.cleanup()
    def test_private_qualification_only_recovery_does_not_call_model(self):
        self.assertFalse((self.backup/'snapshots/LATEST.json').exists())
        with patch.object(launcher,'check_frozen',return_value={}),patch.object(launcher.subprocess,'run') as model_call:
            launcher.launch(self.args)
        model_call.assert_not_called()
        self.assertEqual(prep.read_json(self.work/'qualification/qualification.json'),self.q)
        self.assertEqual(prep.read_json(self.work/'launcher_status.json')['status'],'qualified')
        self.assertEqual(prep.sha(self.work/'qualification/discarded_qualification_state.pt'),self.q['discarded_checkpoint']['sha256'])
    def test_corrupted_private_qualification_blocks_without_model_call(self):
        (self.backup/'qualification/discarded_qualification_state.pt').write_bytes(b'corrupt')
        with patch.object(launcher,'check_frozen',return_value={}),patch.object(launcher.subprocess,'run') as model_call:
            with self.assertRaisesRegex(ValueError,'inventory/hash mismatch'):launcher.launch(self.args)
        model_call.assert_not_called();self.assertFalse((self.work/'qualification').exists())
    def test_failed_or_wrong_freeze_qualification_blocks_without_model_call(self):
        for status,freeze in [('failed',self.q['freeze_sha256']),('passed','0'*64)]:
            source=self.backup/'qualification';q={**self.q,'status':status,'freeze_sha256':freeze}
            prep.write_json(source/'qualification.json',q)
            prep.write_json(source/'QUALIFICATION_BACKUP.json',{'status':'verified_qualification_backup','files':launcher.qualification_inventory(source)})
            with patch.object(launcher,'check_frozen',return_value={}),patch.object(launcher.subprocess,'run') as model_call:
                with self.assertRaisesRegex(ValueError,'another freeze'):launcher.launch(self.args)
            model_call.assert_not_called();self.assertFalse((self.work/'qualification').exists())

if __name__=='__main__':unittest.main()
