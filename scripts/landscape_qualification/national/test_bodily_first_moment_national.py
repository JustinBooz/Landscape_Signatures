"""Tiny national-driver metadata and full-node H0 guard checks; no payload scan."""
import unittest
import hashlib

import numpy as np

from scripts.landscape_qualification.national.bodily_fit_inputs import FullGraphFitInputs
from scripts.landscape_qualification.national.bodily_first_moment_national import (
    _off_support_zero, _h0_payload_sha, _spec)


class FirstMomentNationalTest(unittest.TestCase):
    def test_all_offsupport_nodes_checked_and_corruption_rejected(self):
        observed=np.array([1,3,6],np.int64)
        full=np.array([0.,2.,0.,5.,0.,0.,-3.,0.],np.float64)
        got=_off_support_zero(full,observed,tile=2)
        self.assertEqual(got['checked_nodes'],5)
        self.assertEqual(got['nonzero_nodes'],0)
        bad=full.copy();bad[4]=1e-300
        with self.assertRaisesRegex(ValueError,'nonzero off-support'):
            _off_support_zero(bad,observed,tile=3)
        self.assertEqual(_h0_payload_sha(full[:,None],tile=3),
                         hashlib.sha256(full.tobytes()).hexdigest())

    def test_completed_metadata_only_binding_and_output_bound(self):
        spec=_spec(FullGraphFitInputs())
        self.assertEqual(spec['fit_rows'],6_707_421)
        self.assertEqual(spec['global_nodes'],23_816_751)
        self.assertEqual(spec['observed_nodes'],4_214_114)
        self.assertEqual(spec['candidates_expected'],20_710_728)
        self.assertEqual(spec['forecast']['output_upper_bytes'],564_483_816)
        self.assertTrue(spec['acceptance']['H0_full_offsupport_exact_zero'])


if __name__=='__main__':unittest.main()
