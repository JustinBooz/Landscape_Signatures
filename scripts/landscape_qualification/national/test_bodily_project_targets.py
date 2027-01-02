import unittest
import numpy as np
from .bodily_project_targets import project_targets


class ProjectionTests(unittest.TestCase):
    def test_layouts_and_extra_q_columns_against_scalar_dots(self):
        rng = np.random.default_rng(20270102)
        x = rng.normal(size=(37, 23)).astype(np.float32)
        p, _ = np.linalg.qr(rng.normal(size=(19, 5)))
        expected = np.array([[sum(float(x[i,j])*p[j,k] for j in range(19))
                              for k in range(5)] for i in range(37)])
        for order in ('C', 'F'):
            y = np.empty((37, 5), np.float64)
            receipt = project_targets(np.array(x, order=order), p, y,
                                      feature_block=4, row_block=7)
            np.testing.assert_allclose(y, expected, atol=3e-15, rtol=3e-15)
            self.assertEqual(receipt['logical_H_bytes'], 37*19*4)

    def test_nonfinite_source_rejected(self):
        x = np.ones((7, 3), np.float32); x[2, 1] = np.nan
        with self.assertRaises(FloatingPointError):
            project_targets(x, np.ones((3, 1)), np.empty((7, 1)))


if __name__ == '__main__':
    unittest.main()
