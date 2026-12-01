import hashlib,json,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import prepare_followup as prep
from run_late_repair import recover_logs,log_offsets,backup,atomic_json,check_frozen,runtime_signature

class HoldoutTests(unittest.TestCase):
    def test_pair_exclusion_and_exact_signed_references(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'prior.json'
            first,_=prep.make_holdout([],seed=951203,n=20)
            row=first['addition'][0]
            # Exclusion is semantic and order-independent, not based on task ID.
            p.write_text(json.dumps({'anything':[{'task_id':'unrelated','operands_cents':row['operands_cents'][::-1]}]}))
            result,n=prep.make_holdout([p],seed=951203,n=100)
            pairs=[]
            for kind,rows in result.items():
                for r in rows:
                    a,b=r['operands_cents'];pairs.append(tuple(sorted((a,b))))
                    expected=a+b if kind=='addition' else a-b
                    from decimal import Decimal
                    self.assertEqual(Decimal(r['gold'])*100,expected)
            self.assertNotIn(tuple(sorted(row['operands_cents'])),pairs)
            self.assertEqual(len(pairs),len(set(pairs)))
            self.assertEqual(n,3)
            self.assertEqual(result,prep.make_holdout([p],seed=951203,n=100)[0])
    def test_invalid_operand_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.json';p.write_text(json.dumps([{'operands_cents':[1.5,200]}]))
            with self.assertRaises(ValueError):prep.make_holdout([p],n=1)

class RuntimeTests(unittest.TestCase):
    def test_preflight_runtime_identity_is_exact(self):
        meta={'python':'3.13.16','packages':{'torch':'2.14.1+cu130'},'cuda':'13.0',
              'gpu':'Tesla T4','dtype':'float32','lora_rank':8,'revision':'a'*40}
        self.assertEqual(runtime_signature(meta),meta)
        changed={**meta,'packages':{'torch':'different'}}
        self.assertNotEqual(runtime_signature(meta),runtime_signature(changed))
        with self.assertRaises(ValueError):runtime_signature({'gpu':'Tesla T4'})

class ResumeTests(unittest.TestCase):
    def test_uncommitted_tails_preserved_and_removed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'seed_1173/evaluations.jsonl';p.parent.mkdir();p.write_bytes(b'committed\n')
            expected=log_offsets(root);p.write_bytes(p.read_bytes()+b'uncommitted\n')
            newer=p.parent/'training_metrics.jsonl';newer.write_bytes(b'new\n')
            changed=recover_logs(root,expected)
            self.assertEqual(p.read_bytes(),b'committed\n');self.assertEqual(newer.read_bytes(),b'')
            self.assertEqual(len(changed),2)
            self.assertEqual(next((root/'interrupted_attempts').rglob('evaluations.jsonl')).read_bytes(),b'uncommitted\n')
    def test_committed_corruption_and_missing_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'seed_1173/evaluations.jsonl';p.parent.mkdir();p.write_bytes(b'committed\n')
            expected=log_offsets(root);p.write_bytes(b'CORRUPTED\n')
            with self.assertRaises(ValueError):recover_logs(root,expected)
            p.unlink()
            with self.assertRaises(ValueError):recover_logs(root,expected)
    def test_backup_rejects_nested_and_unowned_directory(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run';root.mkdir()
            with self.assertRaises(ValueError):backup(root,root/'backup')
            target=Path(d)/'other';target.mkdir();(target/'prior.zip').write_bytes(b'preserve')
            with self.assertRaises(ValueError):backup(root,target)
            self.assertEqual((target/'prior.zip').read_bytes(),b'preserve')
    def test_backup_only_contains_committed_slot_and_retains_latest_two(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run';target=Path(d)/'saved';b=root/'seed_1173/clean';b.mkdir(parents=True)
            (b/'resume_state_0.pt').write_bytes(b'old');(b/'resume_state_1.pt').write_bytes(b'new')
            (b/'final.pt').write_bytes(b'final')
            atomic_json(root/'resume.json',{'sequence':1,'checkpoint':{'relative_path':'seed_1173/clean/resume_state_1.pt'}})
            for _ in range(3):receipt=backup(root,target)
            self.assertEqual(len(list(target.glob('*.zip'))),2)
            self.assertEqual(prep.sha(target/receipt['snapshot']),receipt['sha256'])
            with zipfile.ZipFile(target/receipt['snapshot']) as z:
                self.assertIn('seed_1173/clean/resume_state_1.pt',z.namelist())
                self.assertIn('seed_1173/clean/final.pt',z.namelist())
                self.assertNotIn('seed_1173/clean/resume_state_0.pt',z.namelist())

class PreparationTests(unittest.TestCase):
    def fixtures(self,root):
        src=root/'input';code=root/'code';src.mkdir();(code/'src/rlvr_recovery').mkdir(parents=True)
        (code/'src/rlvr_recovery/__init__.py').write_text('')
        source_hashes={'__init__.py':prep.sha(code/'src/rlvr_recovery/__init__.py')}
        config={'seeds':prep.SEEDS,'model_id':'Qwen/Qwen2.5-0.5B-Instruct','revision':'7ae557604adf67be50417f59c2c2f167def9a775'}
        prep.write_json(src/'config.json',config)
        prep.write_json(src/'manifest.json',{'status':'completed','source_hashes':source_hashes})
        prep.write_json(src/'checksums.json',{})
        prep.write_json(src/'interrupted_attempts/old/manifest.json',{'status':'running'})
        prep.write_json(src/'splits.json',{'train':[{'operands_cents':[400,500]}]})
        for seed in prep.SEEDS:
            cp=src/f'seed_{seed}/checkpoints';cp.mkdir(parents=True)
            prep.write_json(cp/'index.json',[])
            for name in ['clean/final.pt','never_fixed/final.pt','pre_fault.pt']:
                p=cp/name;p.parent.mkdir(exist_ok=True);p.write_bytes((name+str(seed)).encode())
                prep.write_json(p.with_suffix('.json'),{'sha256':prep.sha(p)})
        old=root/'old.json';prep.write_json(old,[{'operands_cents':[600,700]}])
        archive=root/'original.zip'
        with zipfile.ZipFile(archive,'w') as z:
            for p in src.rglob('*'):
                if p.is_file():z.write(p,prep.SOURCE_RUN_ID+'/'+str(p.relative_to(src)))
        return src,code,archive,old
    def test_freeze_matches_archive_and_rejects_mutated_input(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src,code,archive,old=self.fixtures(root)
            with patch.object(prep,'SOURCE_ARCHIVE_SHA256',prep.sha(archive)):
                result=prep.prepare(src,code,archive,root/'prepared',[old],test_n=10)
                self.assertEqual(result['new_holdout_calls_before_freeze'],0)
                self.assertEqual(check_frozen(root/'prepared',src,code)['holdout_sha256'],result['holdout_sha256'])
                p=src/'splits.json';p.write_text(p.read_text()+' ')
                with self.assertRaises(ValueError):check_frozen(root/'prepared',src,code)
                with self.assertRaises(ValueError):prep.prepare(src,code,archive,root/'second',[old],test_n=10)
    def test_archive_identity_and_missing_exclusions_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src,code,archive,old=self.fixtures(root)
            with self.assertRaises(ValueError):prep.prepare(src,code,archive,root/'wrong',[old],test_n=10)
            with patch.object(prep,'SOURCE_ARCHIVE_SHA256',prep.sha(archive)):
                with self.assertRaises(ValueError):prep.prepare(src,code,archive,root/'noexclude',[],test_n=10)
if __name__=='__main__':unittest.main()
