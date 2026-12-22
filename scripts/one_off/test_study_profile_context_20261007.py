import unittest
import numpy as np,pandas as pd
from derive_study_profile_context_20261007 import Profiles

class ProfileChecks(unittest.TestCase):
    def fixture(self,block=2):
        x=np.array([[0.,0.],[2.,0.],[.1,0.],[3.,0.],[np.nan,0.]])
        xy=np.array([[0,0],[1,0],[100,0],[200,0],[0,0]])
        metadata=pd.DataFrame(dict(reference_id=list('abcde'),group_id=['one','one','two',None,'three'],source=['A','B','A','B','C']))
        return Profiles(x,xy,np.ones(5),np.ones(2),metadata,block)
    def test_dispersion_and_exclusion(self):
        m=self.fixture().measure(0,2,50);self.assertEqual(m['local_visual_dispersion'],1);self.assertEqual(m['local_supported_captures'],2);self.assertEqual(m['local_supported_recorded_groups'],1);self.assertEqual(m['observation_support']['n_recorded_captures'],3);self.assertAlmostEqual(m['distant_visual_analogue_distance'],.1);self.assertEqual(m['distant_analogue_reference_id'],'c')
        self.assertEqual(self.fixture(1).measure(0,2,50),m)
        self.assertIsNone(self.fixture().measure(0,2,500)['distant_visual_analogue_distance'])
    def test_explicit_weights_and_scales(self):
        f=self.fixture();f.w[1]=3;f.scale[0]=2
        m=f.measure(0,2,50);self.assertEqual(m['local_visual_dispersion'],.1875);self.assertAlmostEqual(m['distant_visual_analogue_distance'],.05)
    def test_invalid_query(self):
        with self.assertRaises(ValueError):self.fixture().measure(4,2,50)
        with self.assertRaises(ValueError):self.fixture().measure(0,0,50)
if __name__=='__main__':unittest.main(verbosity=2)
