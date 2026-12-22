import unittest,numpy as np
from prepare_study_zh_survey_20261007 import categories
class Tests(unittest.TestCase):
 def test_category_distribution(self):
  a=categories(np.array(['1','2','99',None],object),[1,2,1,4]);self.assertEqual(sum(r['weighted_response_share'] for r in a),1);self.assertEqual(a[1]['weighted_response_share'],.5);self.assertEqual(a[0]['kish_effective_n'],16/6);self.assertEqual(a[0]['n_nonmissing'],3)
 def test_scale_invariance(self):
  a=categories(['x','y'],[1,2]);b=categories(['x','y'],[10,20]);self.assertAlmostEqual(a[0]['conditional_fixed_weight_standard_error'],b[0]['conditional_fixed_weight_standard_error'])
if __name__=='__main__':unittest.main()
