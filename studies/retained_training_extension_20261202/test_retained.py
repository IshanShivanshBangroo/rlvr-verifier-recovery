import json,tempfile,unittest
from pathlib import Path
import run_retained as r

class RetainedTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def test_portable_config_removes_only_unused_locators(self):
        source={'development_gate_path':'legacy-gate-locator','protocol_path':'legacy-protocol-locator','protocol_sha256':'a'*64,'learning_rate':0.0001,'model_id':r.MODEL}
        result=r.portable_config(source)
        self.assertEqual(result,{'protocol_sha256':'a'*64,'learning_rate':0.0001,'model_id':r.MODEL})
        self.assertIn('protocol_path',source)
    def test_schedule_wraps_without_empty_prompts(self):
        train=[{'task_id':f't{i}'} for i in range(512)];x=r.schedule(1173,train)
        self.assertEqual(len(x),60);self.assertEqual(sum(len(t['indices']) for t in x),480)
        self.assertEqual(x[29]['indices'],list(range(0,8)));self.assertEqual(x[-1]['retained_rounds'],95)
        self.assertEqual(x[-1]['initial_cursor']+8,760);self.assertEqual(x,r.schedule(1173,train))
        self.assertNotEqual(x[0]['generation_seed'],r.schedule(1271,train)[0]['generation_seed'])
    def test_pause_slot_never_overwrites_current(self):
        self.assertEqual(r.next_resume_name({'checkpoint':{'relative_path':'seed_1173/resume_0.pt'}},1173),'resume_1.pt')
        self.assertEqual(r.next_resume_name({'checkpoint':{'relative_path':'seed_1173/resume_1.pt'}},1173),'resume_0.pt')
    def test_independent_parser_rejects_boundary_formats(self):
        self.assertTrue(r.independent_score('#### .50','0.50',False)['strict_correct'])
        for text in ['#### 1/2','#### 0.50 units','#### 0.50\n#### 0.50','#### 5e-1']:
            self.assertFalse(r.independent_score(text,'0.50',False)['strict_correct'])
        self.assertFalse(r.independent_score('#### .50','0.50',True)['strict_correct'])
    def test_seed_domains_separate(self):self.assertNotEqual(r.seed_for(1173,'generation',1),r.seed_for(1173,'update',1))
    def test_short_pool_rejected(self):
        with self.assertRaises(ValueError):r.schedule(1173,[{'task_id':'a'}])
    def test_paths_cannot_nest(self):
        with self.assertRaises(ValueError):r.separate(self.root/'a/b',self.root/'a')
    def test_recovery_preserves_uncommitted_tail(self):
        out=self.root/'run';p=out/'seed_1173/log.jsonl';r.append(p,[{'x':1}]);wanted=r.offsets(out);prefix=p.read_bytes();r.append(p,[{'x':2}]);r.recover(out,wanted)
        self.assertEqual(p.read_bytes(),prefix);self.assertTrue(list((out/'interrupted_attempts').rglob('log.jsonl')))
    def test_recovery_rejects_changed_prefix(self):
        out=self.root/'run';p=out/'seed_1173/log.jsonl';r.append(p,[{'x':1}]);wanted=r.offsets(out);p.write_text('{"x":2}\n')
        with self.assertRaises(ValueError):r.recover(out,wanted)
    def test_freeze_and_source_corruption(self):
        original=self.root/'original';late=self.root/'late';core=self.root/'core';out=self.root/'prepared'
        base={'seeds':r.SEEDS,'model_id':r.MODEL,'revision':r.REVISION,'prompts_per_step':8,'group_size':8,'max_new_tokens':32,'generation_batch_size':4,'update_microbatch_size':1}
        r.atomic(original/'config.json',base);r.atomic(original/'splits.json',{'train':[{'task_id':f't{i}'} for i in range(512)]});r.atomic(original/'manifest.json',{'status':'completed'})
        py=core/'src/rlvr_recovery/__init__.py';py.parent.mkdir(parents=True);py.write_text('# fixture\n')
        r.atomic(late/'FREEZE.json',{'core_source_hashes':{'__init__.py':r.digest(py)}});r.atomic(late/'study_config.json',{});r.atomic(late/'manifest.json',{'status':'completed'})
        for s in r.SEEDS:
            p=late/f'seed_{s}/rollback/final.pt';p.parent.mkdir(parents=True);p.write_bytes(b'synthetic_not_deserialized')
            r.atomic(p.parent/'lineage.json',{'original_external_round':5,'new_rounds':30,'initial_data_cursor':40})
        r.prepare(original,late,core,out);r.check(out,original,late)
        with self.assertRaises(ValueError):r.prepare(original,late,core,out)
        (late/'seed_1173/rollback/final.pt').write_bytes(b'changed')
        with self.assertRaises(ValueError):r.check(out,original,late)
    def test_full_training_audit_and_forged_gold_rejected(self):
        out=self.root/'run';training=[{'task_id':f't{i}','prompt':f'Calculate {i} + 1.','gold':str(i+1),'operands_cents':[i*100,100]} for i in range(512)]
        config={'seeds':r.SEEDS};schedules={str(seed):r.schedule(seed,training) for seed in r.SEEDS}
        for seed in r.SEEDS:
            metrics=[];rows=[]
            for entry in schedules[str(seed)]:
                t=entry['extra_round']
                for i,index in enumerate(entry['indices']):
                    q=training[index]
                    for j in range(8):
                        text='#### '+(q['gold'] if j<4 else '-999')
                        rows.append({**q,**r.independent_score(text,q['gold'],False),'text':text,'truncated':False,'reward':float(j<4),'seed':seed,'extra_round':t,'prompt_index':i,'sample_index':j})
                metrics.append({'extra_round':t,'task_ids':entry['task_ids'],'data_cursor':280+t*8,'retained_rounds':35+t,'generation_seed':entry['generation_seed'],'update_seed':entry['update_seed'],'optimizer_updated':True,'generated_tokens':64})
            r.append(out/f'seed_{seed}/training_metrics.jsonl',metrics);r.append(out/f'seed_{seed}/training_rollouts.jsonl',rows)
        report=r.validate_rounds(out,config,schedules,training)
        self.assertEqual(report['training_responses'],11520);self.assertEqual(report['status'],'passed')
        p=out/'seed_1173/training_rollouts.jsonl';raw=p.read_text();rows=[json.loads(x) for x in raw.splitlines()];rows[0]['gold']='999';p.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        with self.assertRaisesRegex(ValueError,'gold'):r.validate_rounds(out,config,schedules,training)
    def test_checkpoint_index_matches_evaluation_contract(self):
        out=self.root/'run'
        for seed in r.SEEDS:
            for t in range(0,61,10):
                p=out/f'seed_{seed}/extra_{t:06d}.pt';p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(f'{seed}-{t}'.encode())
                r.atomic(p.with_suffix('.json'),{'source_sha256':r.digest(p)})
        rows=r.build_checkpoint_index(out)
        self.assertEqual(len(rows),21);self.assertEqual(rows[-1]['retained_rounds'],95)
        self.assertTrue(all(type(x['history_id']) is int for x in rows));self.assertEqual(rows[0]['intervention_round'],0)
    def test_final_resume_pointer_needs_finished_manifest(self):
        out=self.root/'run';r.atomic(out/'FREEZE.json',{'x':1})
        r.atomic(out/'resume.json',{'status':'training_completed_pending_evaluation'})
        r.atomic(out/'manifest.json',{'status':'training_running'})
        self.assertFalse(r.completion_verified(out))
        r.atomic(out/'training_audit.json',{'status':'passed','freeze_sha256':r.digest(out/'FREEZE.json'),'input_sha256':{}})
        r.atomic(out/'checkpoint_index.json',[])
        r.atomic(out/'manifest.json',{'status':'training_completed_pending_evaluation','training_audit_sha256':r.digest(out/'training_audit.json'),'checkpoint_index_sha256':r.digest(out/'checkpoint_index.json')})
        self.assertTrue(r.completion_verified(out))
        r.atomic(out/'checkpoint_index.json',[{'changed':True}]);self.assertFalse(r.completion_verified(out))
    def test_backup_owner(self):
        out=self.root/'run';r.atomic(out/'FREEZE.json',{'x':1});target=self.root/'backup';r.backup(out,target)
        self.assertTrue((target/'LATEST.json').exists());r.atomic(out/'FREEZE.json',{'x':2})
        with self.assertRaises(ValueError):r.backup(out,target)

if __name__=='__main__':unittest.main()
