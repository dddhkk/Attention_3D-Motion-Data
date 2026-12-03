import unittest
import numpy as np
from make_playback_timing import build_timing


class PlaybackTimingTests(unittest.TestCase):
    def test_slow_gap_matches_neighbors_without_changing_other_time(self):
        x = np.r_[np.arange(10), np.linspace(9, 11, 11)[1:], np.arange(12, 22)]
        q = np.zeros((len(x), 33, 3)); q[:, :, 0] = x[:, None]
        kind = np.zeros(len(x), int); kind[10:19] = 2
        source = np.arange(len(x), dtype=float)
        t, rate, gaps = build_timing(q, kind, source)
        self.assertTrue(np.all(np.diff(t)>0))
        self.assertAlmostEqual(gaps[0]['display_speed'], 1.)
        self.assertTrue(np.all(rate[:9]==1))
        self.assertTrue(np.all(rate[19:]==1))
        self.assertLess(t[-1], source[-1])

    def test_static_gap_and_outro_are_finite_and_bounded(self):
        q = np.zeros((15, 33, 3)); q[:5,:,0]=np.arange(5)[:,None]
        kind = np.zeros(15, int); kind[5:10]=2; kind[12:]=3
        t, rate, _ = build_timing(q, kind, np.arange(15)/60)
        self.assertTrue(np.isfinite(t).all())
        self.assertTrue((rate<=24).all())
        self.assertTrue((rate[12:]==1).all())

    def test_fast_gap_boundary_is_not_accelerated(self):
        x=np.r_[np.arange(5),4.2,4.4,6.4,6.6,7.6,8.6,9.6]
        q=np.zeros((len(x),33,3));q[:,:,0]=x[:,None]
        kind=np.zeros(len(x),int);kind[5:9]=2
        _,rate,_=build_timing(q,kind,np.arange(len(x),dtype=float))
        self.assertEqual(rate[6],1.)
        self.assertGreater(rate[5],1.)


if __name__ == '__main__': unittest.main()
