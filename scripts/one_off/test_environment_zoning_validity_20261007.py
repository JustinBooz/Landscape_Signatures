import unittest,numpy as np
from repair_environment_zoning_validity_20261007 import repaired_distance
class Checks(unittest.TestCase):
    def test_invalid_source_geometry_never_becomes_zone_absence(self):
        distance,status,uncertain=repaired_distance([10,np.nan,20],['valid_rounded_distance','excluded_zone_interior','valid_rounded_distance'],[False,True,False],[1,1,0])
        self.assertTrue(np.isnan(distance[0]));self.assertEqual(status[0],'uncertain_invalid_zone_geometry');self.assertEqual(status[1],'excluded_zone_interior');self.assertEqual(distance[2],20);self.assertEqual(uncertain.tolist(),[True,False,False])
if __name__=='__main__':unittest.main(verbosity=2)
