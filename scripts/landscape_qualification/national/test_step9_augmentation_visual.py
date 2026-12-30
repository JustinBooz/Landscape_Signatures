"""Small exact checks for the Step 9 augmentation arithmetic."""
import unittest

import numpy as np

from step9_augmentation_visual import contrasts, representation, synthetic_controls


def vector_moment(value):
    a=np.zeros((len(value),3,3),np.complex128)
    a[:,0,0]=value
    return a


class AugmentationTests(unittest.TestCase):
    def test_polarization_matches_direct_dot(self):
        vectors=[np.array(x,float) for x in ((1,2),(4,2),(0,-1),(3,5))]
        reps={i:(vector_moment(x),) for i,x in enumerate(vectors)}
        got=contrasts(reps,'content','positioned_mean')['polarized_place_contrast']
        expected=float(np.dot(vectors[0]-vectors[2], vectors[1]-vectors[3]))
        self.assertAlmostEqual(got,expected)

    def test_feature_mean_is_distance_of_mean(self):
        x=(vector_moment([0]),vector_moment([2]))
        y=(vector_moment([1]),vector_moment([1]))
        got=representation(x,y,'content','invariant_feature_mean')['distance_squared']
        self.assertEqual(got,0)
        naive=np.mean([representation((a,),(b,),'content','positioned_mean')['distance_squared']
                       for a in x for b in y])
        self.assertEqual(naive,1)

    def test_analytic_controls(self):
        checks=synthetic_controls()
        self.assertEqual(checks['same_multiset_nonrotation']['content'],0)
        self.assertGreater(checks['same_multiset_nonrotation']['K2'],0)
        self.assertGreater(checks['same_multiset_nonrotation']['K3'],0)
        self.assertLess(abs(checks['common_yaw']['K2']),1e-8)
        self.assertLess(abs(checks['common_yaw']['K3']),1e-8)


if __name__=='__main__':
    unittest.main()
