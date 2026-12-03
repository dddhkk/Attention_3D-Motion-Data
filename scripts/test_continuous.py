import unittest
import numpy as np
from make_continuous import fill_for_display
class ContinuityTests(unittest.TestCase):
    def test_gaps_have_provenance_and_leave_observations_unchanged(self):
        raw=np.zeros((20,33,3),np.float32);raw[1]=1;raw[5]=5;raw[16]=16
        valid=np.zeros(20,bool);valid[[1,5,16]]=True;raw[~valid]=np.nan;before=raw.copy()
        q,kind,_=fill_for_display(raw,valid,10)
        np.testing.assert_array_equal(q[valid],raw[valid]);np.testing.assert_array_equal(raw,before)
        np.testing.assert_allclose(q[2:5,0,0],[2,3,4]);self.assertTrue((kind[2:5]==1).all());self.assertTrue((kind[6:16]==2).all())
        self.assertEqual(kind[0],3);self.assertTrue((kind[17:]==3).all());self.assertTrue(np.isfinite(q).all())
    def test_no_observations_cannot_be_reconstructed(self):
        with self.assertRaises(ValueError):fill_for_display(np.full((3,33,3),np.nan),np.zeros(3,bool),60)
if __name__=='__main__':unittest.main()
