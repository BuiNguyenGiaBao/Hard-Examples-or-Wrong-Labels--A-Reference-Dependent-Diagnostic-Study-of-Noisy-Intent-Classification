import sys,unittest,io,zipfile,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import train
from experiment import shared,classification,diagnostics,verify_sources,CFG
import numpy as np
from verify_details import files

class ProtocolTests(unittest.TestCase):
    def test_plan(self):
        verify_sources()
        keys=[key for j in shared.tasks(CFG) for key in shared.keys(j,CFG)]
        self.assertEqual(len(set(keys)),470)
        self.assertEqual(len(keys),470)
        self.assertEqual(train.plan('m6','five')['tasks'],240)
        for name in ('m6','m145'):
            for workers in (1,2):
                with tempfile.TemporaryDirectory() as d:
                    path=train.stage_sources(name,Path(d),workers)
                    self.assertTrue(path.exists())

    def test_ties(self):
        s=np.array([.9,.8,0.,0.,0.,0.])
        m=np.array([1,0,0,0,1,0],bool)
        h=np.array([0,1,1,0,0,0],bool)
        res=diagnostics.zero_queue(s,m,h,'recall80')
        self.assertAlmostEqual(res['alpha'],.6)
        self.assertAlmostEqual(res['queue_expected'],4.4)
        self.assertAlmostEqual(res['recall'],.8)
        self.assertAlmostEqual(shared.auc(np.zeros(6),m,h),.5)

    def test_f1(self):
        f1,acc=classification(np.array([0,0,0,1]),[0,0,0,0])
        self.assertAlmostEqual(f1,3/7)
        self.assertAlmostEqual(acc,.75)

    def test_last_batch(self):
        for mode in ('window','pair'):
            for n in [1,2,15,16,17,31,32]:
                c=shared.coefficients(np.linspace(.05,1,n),np.arange(n),mode)
                np.testing.assert_allclose(np.add.reduceat(c,np.arange(0,n,16)),1,atol=1e-6)

    def test_nested_zip(self):
        with tempfile.TemporaryDirectory() as folder:
            data=io.BytesIO()
            with zipfile.ZipFile(data,'w') as z:z.writestr('folder/test.npz',b'abcd')
            with zipfile.ZipFile(Path(folder)/'outer.zip','w') as z:z.writestr('x/y.zip',data.getvalue())
            self.assertEqual(list(files([Path(folder)],{'test.npz'})),[('test.npz',b'abcd')])

if __name__=='__main__':unittest.main()
