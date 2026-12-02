"""Saved-record integrity tests with a complete synthetic five-arm run.

No model library is imported. Synthetic outputs do not constitute research data.
"""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import audit_component_repair as audit

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True)+'\n')

def jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:
        for row in rows:f.write(json.dumps(row,sort_keys=True)+'\n')

def task(qid,task,a,b):
    gold=(a+b if task=='decimal_addition' else a-b)/100
    return {'task_id':qid,'id':qid,'task':task,'operands_cents':[a,b],
            'gold':f'{gold:.2f}','prompt':f'{a} {b} {task}'}

def response(q,seed,branch,t,sample=0,prompt_index=0,correct=True):
    text='#### '+(q['gold'] if correct else '0.00')
    fresh=audit.independent_score(text,q['gold'],False)
    return {**q,'seed':seed,'branch':branch,'followup_round':t,'sample_index':sample,
            'prompt_index':prompt_index,'text':text,'truncated':False,
            **{k:fresh[k] for k in audit.SCORES},'response_ids':[42],'response_mask':[1],
            'generated_tokens':1,'finish_reason':'eos'}

class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.run_dir=Path(cls.temp.name)/'run';r=cls.run_dir;r.mkdir()
        cls.source=Path(cls.temp.name)/'original';cls.source.mkdir()
        train=[task(f'train{i}','decimal_addition',100+i,8000+i) for i in range(512)]
        cls.train=train
        write(cls.source/'splits.json',{'train':train})
        holdout={'addition':[task(f'a{i}','decimal_addition',10000+i,20000+i) for i in range(512)],
                 'subtraction':[task(f's{i}','decimal_subtraction',30000+i,40000+i) for i in range(512)]}
        cls.holdout=holdout
        config={'seeds':list(audit.SEEDS),'branches':list(audit.ARMS),'rounds':30,'heldout_per_task':512,
            'evaluation_rounds_addition':[0,10,20,30],'evaluation_rounds_subtraction':[0,30],
            'eval_generation_batch_size':128,'reward_mode':'clean','learning_rate':.0001}
        schedule={str(s):[{'round':t,'training_indices':list(range((t-1)*8,t*8)),
            'task_ids':[q['task_id'] for q in train[(t-1)*8:t*8]],'generation_seed':1000+t,'update_seed':2000+t}
            for t in range(1,31)] for s in audit.SEEDS}
        lineage={}
        for s in audit.SEEDS:
            for b in audit.ARMS:
                filename=f'{s}_{b}.pt';p=cls.source/filename;p.write_bytes(b'synthetic_checkpoint_not_deserialized')
                lineage[f'{s}/{b}']={'path':filename,'sha256':audit.digest(p),'bytes':p.stat().st_size,
                    'source_round':5 if b=='rewind_reset' else 65,'optimizer':'reset' if b.endswith('_reset') else 'keep'}
        for name,value in [('study_config.json',config),('holdout.json',holdout),('future_schedule.json',schedule),
            ('excluded_operand_pairs.json',[{'operands_cents':q['operands_cents']} for q in train]),
            ('source_checkpoint_identity.json',lineage)]:write(r/name,value)
        sb=r/'source_bundle';sb.mkdir();(sb/'audit_component_repair.py').write_bytes(Path(audit.__file__).read_bytes())
        core=r/'core_bundle/src/rlvr_recovery';core.mkdir(parents=True);(core/'__init__.py').write_text('# synthetic core, not imported\n')
        fields={'study_config.json':'config_sha256','holdout.json':'holdout_sha256','future_schedule.json':'schedule_sha256',
            'excluded_operand_pairs.json':'exclusions_sha256','source_checkpoint_identity.json':'identity_sha256'}
        freeze={field:audit.digest(r/name) for name,field in fields.items()}
        freeze.update(source_hashes={'audit_component_repair.py':audit.digest(sb/'audit_component_repair.py')},
            core_source_hashes={'__init__.py':audit.digest(core/'__init__.py')},
            source_files={p.name:{'sha256':audit.digest(p),'bytes':p.stat().st_size} for p in cls.source.iterdir()})
        write(r/'FREEZE.json',freeze)
        write(r/'qualification.json',{'status':'passed','freeze_sha256':audit.digest(r/'FREEZE.json'),
            'fresh_holdout_calls':0,'runtime':{'synthetic':True},'batch128_equivalence_verified':True,'batch128_comparisons':128,'post_update_restore_verified':True,
            'qualification_optimizer_update_verified':True})
        for s in audit.SEEDS:
            evaluations=[];rollouts=[];metrics=[]
            for b in audit.ARMS:
                reset=b.endswith('_reset');identity=lineage[f'{s}/{b}'];initial=0 if reset else 10
                write(r/f'seed_{s}'/b/'initialization.json',{**identity,'seed':s,'branch':b,
                    'optimizer_policy':'reset' if reset else 'keep','source_optimizer_step':10,
                    'initial_optimizer_step':initial,'optimizer_state_entries':0 if reset else 5,
                    'future_data_cursor':0,'scheduler_policy':'new_constant_1.0',
                    'trainable_parameters_sha256':hashlib.sha256(str(s).encode()).hexdigest()})
                for t in [0,10,20,30]:
                    questions=holdout['addition']+(holdout['subtraction'] if t in [0,30] else [])
                    evaluations.extend(response(q,s,b,t,prompt_index=i) for i,q in enumerate(questions))
                for t in range(1,31):
                    rows=train[(t-1)*8:t*8]
                    for i,q in enumerate(rows):
                        for sample in range(8):
                            row=response(q,s,b,t,sample,i,correct=sample<4);row['reward']=float(sample<4);rollouts.append(row)
                    metrics.append({'seed':s,'branch':b,'followup_round':t,'generation_seed':1000+t,'update_seed':2000+t,
                        'task_ids':[q['task_id'] for q in rows],'optimizer_updated':True,'nonzero_advantages':64,
                        'groups':8,'rollouts':64,'mean_reward':.5,'generated_tokens':64,'optimizer_step':initial+t,
                        'schedule_cursor':t*8,'learning_rate':.0001,'reward_mode':'clean',
                        'generation_seconds':1.,'update_seconds':1.,'elapsed_seconds':2.})
            for name,rows in [('evaluation.jsonl',evaluations),('training_rollouts.jsonl',rollouts),('training_metrics.jsonl',metrics)]:jsonl(r/f'seed_{s}'/name,rows)
        cls.manifest={'status':'completed','runtime':{'synthetic':True},
            'completed_branches':[f'{s}/{b}' for s in audit.SEEDS for b in audit.ARMS],
            'checksums':{str(p.relative_to(r)):audit.digest(p) for p in r.glob('seed_*/*.jsonl')}}
        write(r/'manifest.json',cls.manifest)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def check_mutation(self,filename,mutate,expected):
        p=self.run_dir/filename;original=p.read_bytes();manifest=copy.deepcopy(self.manifest)
        rows=[json.loads(x) for x in original.decode().splitlines()];mutate(rows);jsonl(p,rows)
        if filename in manifest['checksums']:manifest['checksums'][filename]=audit.digest(p)
        write(self.run_dir/'manifest.json',manifest)
        try:
            result=audit.audit_run(self.run_dir,self.source)
            self.assertEqual(result['status'],'failed')
            self.assertIn(expected,{e['check'] for e in result['first_errors']},result['first_errors'])
        finally:p.write_bytes(original);write(self.run_dir/'manifest.json',self.manifest)

    def test_complete_synthetic_run_passes(self):
        r=audit.audit_run(self.run_dir,self.source)
        self.assertEqual(r['status'],'passed',r['first_errors'])
        self.assertEqual(r['coverage']['evaluation_records'],46080)
        self.assertEqual(r['coverage']['training_records'],28800)

    def test_saved_score_corruption_rejected(self):
        self.check_mutation('seed_1173/evaluation.jsonl',lambda r:r[0].update(strict_correct=False),'strict_correct')

    def test_wrong_exact_reward_rejected(self):
        self.check_mutation('seed_1173/training_rollouts.jsonl',lambda r:r[0].update(reward=0),'exact_reward_assignment')

    def test_duplicate_sample_rejected(self):
        self.check_mutation('seed_1173/training_rollouts.jsonl',lambda r:r[0].update(sample_index=1),'unique_training_response')

    def test_rng_schedule_change_rejected(self):
        self.check_mutation('seed_1173/training_metrics.jsonl',lambda r:r[0].update(generation_seed=999),'logged_rng_seed')

    def test_round_zero_policy_pair_disagreement_rejected(self):
        def mutate(rows):
            row=next(r for r in rows if r['branch']=='faulty_reset' and r['followup_round']==0)
            row['text']='Extra reasoning.\n'+row['text']
        self.check_mutation('seed_1173/evaluation.jsonl',mutate,'round_zero_keep_reset_identical')

    def test_optimizer_update_inconsistent_with_rewards_rejected(self):
        self.check_mutation('seed_1173/training_metrics.jsonl',lambda r:r[0].update(optimizer_updated=False),'optimizer_update_from_group_rewards')

    def test_reset_with_moments_rejected(self):
        self.check_mutation('seed_1173/faulty_reset/initialization.json',lambda r:r[0].update(optimizer_state_entries=5),'initial_optimizer_state_entries')

    def test_fraction_parser_edge_cases(self):
        cases=[('#### 1,000.00','1000',False,True),('#### .5','0.5',False,True),
            ('#### 1,00.00','100',False,False),('1000','1000',False,False),
            ('#### 1000\n#### 1000','1000',False,False),('#### 1000','1000',True,False),
            ('#### -0.10','-0.10',False,True),('#### 1e3','1000',False,False)]
        for text,gold,truncated,want in cases:
            with self.subTest(text=text):self.assertEqual(audit.independent_score(text,gold,truncated)['strict_correct'],want)

if __name__=='__main__':unittest.main()
