import contextlib,io,json,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import bootstrap_prepared as b

class BootstrapTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def bundle(self,entries):
        p=self.root/'bundle.zip'
        with zipfile.ZipFile(p,'w') as z:
            for name,data in entries.items():z.writestr(name,data)
        d={'url':b.HISTORICAL_URL,'sha256':b.sha(p),'bytes':p.stat().st_size,'directories':['prepared_test']}
        return p,d
    def test_exact_materialization_and_idempotence(self):
        p,d=self.bundle({'prepared_test/FREEZE.json':'{}','prepared_test/input.json':'[1]'})
        out=self.root/'study';result=b.extract_verified(p,d,out)
        self.assertEqual(result['model_calls'],0);self.assertEqual((out/'prepared_test/input.json').read_text(),'[1]')
        self.assertEqual(b.extract_verified(p,d,out)['files'],2)
    def test_hash_rejected(self):
        p,d=self.bundle({'prepared_test/FREEZE.json':'{}'});p.write_bytes(p.read_bytes()+b'x')
        with self.assertRaises(ValueError):b.extract_verified(p,d,self.root/'study')
    def test_unsafe_path_rejected(self):
        p,d=self.bundle({'prepared_test/../../escape':'x'})
        with self.assertRaises(ValueError):b.extract_verified(p,d,self.root/'study')
        self.assertFalse((self.root/'escape').exists())
    def test_existing_input_never_overwritten(self):
        p,d=self.bundle({'prepared_test/FREEZE.json':'{}','prepared_test/input.json':'new'})
        out=self.root/'study';target=out/'prepared_test/input.json';target.parent.mkdir(parents=True);target.write_text('old')
        with self.assertRaises(ValueError):b.extract_verified(p,d,out)
        self.assertEqual(target.read_text(),'old');self.assertFalse((out/'prepared_test/FREEZE.json').exists())
    def test_missing_archive_refuses_without_network(self):
        for args in (['bootstrap_prepared.py'], ['bootstrap_prepared.py','--archive',str(self.root/'missing.zip')]):
            with self.subTest(args=args), patch('sys.argv',args), patch('urllib.request.urlopen') as network, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:b.main()
                self.assertEqual(error.exception.code,2)
                network.assert_not_called()

if __name__=='__main__':unittest.main()
