import unittest
import numpy as np
from round2_public_geometry import geometry,native_observation

class GeometryTests(unittest.TestCase):
    def maps(self):
        zone=np.full((9,12),2.);zone[2:7,2:10]=1.;zone[3:6,3:5]=0.;zone[3:6,6:9]=0.
        floor=zone.copy();floor[4,5]=0.  # Door opens floor but not zone map.
        return floor,zone,{'ahu_1':['room_1','room_2']}
    def test_door_does_not_merge_zones_and_counts_are_not_multiplied(self):
        f,z,a=self.maps();labels,rooms=geometry(f,z,a)
        self.assertEqual(sorted(v['cells'] for v in rooms.values()),[6,9]);self.assertEqual(sum(v['cells'] for v in rooms.values()),int(sum((z==0).ravel())))
        self.assertAlmostEqual(rooms['VAV_1']['area_m2'],.24)
    def test_missing_or_duplicated_room_assignment_fails(self):
        f,z,a=self.maps()
        with self.assertRaises(ValueError):geometry(f,z,{'ahu_1':['room_1']})
        with self.assertRaises(ValueError):geometry(f,z,{'ahu_1':['room_1','room_2'],'ahu_2':['room_1']})
    def test_border_requires_explicit_padding_audit(self):
        f,z,a=self.maps();f[0,3]=1
        with self.assertRaises(ValueError):geometry(f,z,a)
    def test_normalization_is_exact_match_with_identity_default(self):
        self.assertEqual(native_observation(2.,'q',{}),2.)
        self.assertEqual(native_observation(2.,'q',{'q':dict(sample_mean=1.,sample_variance=4.)}),5.)

if __name__=='__main__':unittest.main()
