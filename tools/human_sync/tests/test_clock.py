import unittest

import numpy as np

from tools.human_sync.clock import affine_receipt_fit, interpolate_aria


class ClockTests(unittest.TestCase):
    def test_drift_and_delivery_jitter(self):
        x = np.arange(6000) / 300
        h = (9e12 + (x * 1.00008 + .025) * 1e9).astype(np.int64)
        h += np.tile([-100000, 100000], 3000)
        mapped, report = affine_receipt_fit(x, h)
        self.assertAlmostEqual(report['seconds_per_native_unit'], 1.00008, places=7)
        self.assertLess(report['receipt_residual_abs_p95_ms'], .101)
        self.assertFalse(report['absolute_transport_offset_calibrated'])
        self.assertTrue(np.all(np.diff(mapped) > 0))

    def test_aria_support_and_precision(self):
        mapped, supported = interpolate_aria(
            [999999999, 1500000000, 2500000000],
            [1000000000, 2000000000], [9000000000000, 9001000100000])
        self.assertEqual(supported.tolist(), [False, True, False])
        self.assertEqual(mapped[1], 9000500050000)

    def test_clock_reset_is_not_hidden(self):
        with self.assertRaises(ValueError):
            affine_receipt_fit([0, 1, .5], [1, 2, 3])
        with self.assertRaises(ValueError):
            interpolate_aria([1], [10, 9], [10, 20])


if __name__ == '__main__':
    unittest.main()
