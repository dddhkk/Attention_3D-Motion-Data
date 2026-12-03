import unittest
import numpy as np
from unify_body import normalize_body,CHAINS

class UnifyTests(unittest.TestCase):
 def test_different_body_scales_map_to_equal_bone_lengths(self):
  rng=np.random.default_rng(12);pose=rng.normal(size=(33,3)).astype(np.float32)
  raw=np.stack([pose,pose*1.3+np.array([2,3,4]),np.full_like(pose,np.nan)]);before=raw.copy()
  result,stats=normalize_body(raw,np.array([True,True,False]))
  np.testing.assert_allclose(result[0],result[1],atol=1e-6)
  np.testing.assert_array_equal(raw,before);self.assertTrue(np.isnan(result[2]).all())
  np.testing.assert_allclose((result[:2,23]+result[:2,24])/2,0,atol=1e-7)
  for a,b in CHAINS:np.testing.assert_allclose(np.linalg.norm(result[:2,b]-result[:2,a],axis=1),stats[f'{a}-{b}'],atol=1e-6)

if __name__=='__main__':unittest.main()
