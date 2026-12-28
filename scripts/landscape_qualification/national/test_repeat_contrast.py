import unittest
import numpy as np
from scripts.landscape_qualification.national.repeat_contrast import contrast, pool_by_place_count


class RepeatContrastTests(unittest.TestCase):
    def test_moments_match_explicit_small_pair_arithmetic(self):
        a = np.array([[1., 2.], [3., -1.], [-2., 4.], [7., 0.]])
        b = np.array([[0., 3.], [2., 2.], [1., -3.], [4., 1.]])
        pairs = [(i,j) for i in range(4) for j in range(i)]
        c = np.mean([np.dot(a[i]-a[j], b[i]-b[j]) for i,j in pairs])
        d = np.mean([(np.sum((a[i]-a[j])**2)+np.sum((b[i]-b[j])**2))/2 for i,j in pairs])
        got = contrast(a,b)
        self.assertAlmostEqual(got["contrast"], c)
        self.assertAlmostEqual(got["normalizer"], d)
        self.assertAlmostEqual(got["alignment"], c/d)

    def test_negative_and_zero_not_clipped(self):
        a = np.array([[1.,2.],[-1.,-2.]])
        self.assertEqual(contrast(a, -a)["alignment"], -1.)
        self.assertEqual(contrast(a, a)["alignment"], 1.)
        self.assertIsNone(contrast(np.ones((2,2)), np.ones((2,2)))["alignment"])

    def test_visit_offsets_cancel(self):
        a = np.array([[1.,2.],[3.,4.],[-1.,5.]])
        b = np.array([[3.,1.],[-2.,2.],[4.,1.]])
        first, shifted = contrast(a,b), contrast(a+100., b-50.)
        for key in first:
            self.assertAlmostEqual(first[key], shifted[key], places=12)

    def test_pool_is_ratio_of_weighted_aggregates(self):
        x = {"places": 2, "contrast": 2., "normalizer": 4.}
        y = {"places": 4, "contrast": -1., "normalizer": 2.}
        got = pool_by_place_count([x,y])
        self.assertEqual(got["places"], 6)
        self.assertEqual(got["contrast"], 0.)
        self.assertEqual(got["alignment"], 0.)

    def test_bad_support_fails(self):
        for a,b in [(np.zeros((1,2)),np.zeros((1,2))), (np.zeros((2,2)),np.zeros((3,2))),
                    (np.ones((2,2)), np.full((2,2),np.nan))]:
            with self.assertRaises(ValueError): contrast(a,b)


if __name__ == "__main__": unittest.main()
