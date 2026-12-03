import unittest
import numpy as np
from natural_handoffs import slerp,vectors,reconstruct,smooth_handoffs
from course_method import create_height_corrected_target

class NaturalHandoffTests(unittest.TestCase):
    def test_opposite_directions_do_not_collapse(self):
        a=np.array([[1.,0,0]]);b=-a;t=np.linspace(0,1,41)[:,None,None]
        q=slerp(a,b,t)
        np.testing.assert_allclose(np.linalg.norm(q,axis=-1),1,atol=1e-7)
        np.testing.assert_allclose(q[0],a,atol=1e-7);np.testing.assert_allclose(q[-1],b,atol=1e-7)

    def test_reconstruction_preserves_pose_up_to_translation(self):
        rng=np.random.default_rng(4);q=rng.normal(size=(5,33,3));hip=(q[:,23]+q[:,24])/2
        np.testing.assert_allclose(reconstruct(vectors(q)),q-hip[:,None,:],atol=1e-7)

    def test_local_windows_keep_all_other_frames_and_do_not_mutate_input(self):
        rng=np.random.default_rng(5);q=np.tile(rng.normal(size=(33,3)),(160,1,1))
        q[80:,:,0]*=-1;q=create_height_corrected_target(q.astype(np.float32));before=q.copy()
        out,mask,records=smooth_handoffs(q,np.array([80,84]),60)
        self.assertEqual(len(records),1);self.assertTrue(np.isfinite(out).all())
        np.testing.assert_array_equal(q,before);np.testing.assert_array_equal(out[~mask],q[~mask])
        self.assertTrue((out[:,:,1]>=0).all())
        # Equal endpoint bone lengths stay equal rather than shrinking at reversal.
        lo,hi=records[0]['start_frame'],records[0]['stop_frame_inclusive']
        np.testing.assert_allclose(np.linalg.norm(vectors(out[lo:hi+1]),axis=-1),
            np.broadcast_to(np.linalg.norm(vectors(q[lo:lo+1]),axis=-1),(hi-lo+1,32)),atol=1e-5)

if __name__=='__main__':unittest.main()
