import ast
from pathlib import Path
import unittest
import numpy as np
from course_method import create_height_corrected_target
from p1_2_process_single import process

class CourseTests(unittest.TestCase):
    def test_identical_to_supplied_function(self):
        root=Path(__file__).resolve().parents[1];text=(root/'reference/p1_2_post_processing.py').read_text(encoding='utf-8')
        n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='create_height_corrected_target')
        ns={'np':np};exec(compile(ast.Module(body=[n],type_ignores=[]),'reference','exec'),ns)
        x=np.random.default_rng(2).normal(size=(100,33,3)).astype(np.float32)
        np.testing.assert_array_equal(create_height_corrected_target(x),ns['create_height_corrected_target'](x))

    def test_height_axes_clamp_and_nonmutation(self):
        x=np.zeros((2,33,3),np.float32);x[:,31,1]=[-.8,-.7];x[:,32,1]=[-.6,-.9];x[:,29,1]=-1.;x[:,:,0]=.3;x[:,:,2]=.4;before=x.copy()
        y=create_height_corrected_target(x)
        np.testing.assert_array_equal(x,before);np.testing.assert_array_equal(y[:,:,[0,2]],x[:,:,[0,2]])
        np.testing.assert_array_equal(np.minimum(y[:,31,1],y[:,32,1]),0)
        self.assertTrue((y[:,:,1]>=0).all());self.assertEqual(y[0,29,1],0)

    def test_bonus_does_not_bridge_missing_frame(self):
        x=np.zeros((41,33,3),np.float32);x[21:,:,0]=10;x[20]=np.nan;valid=np.ones(41,bool);valid[20]=False
        _,b,_=process(x,valid)
        self.assertTrue(np.isnan(b[20]).all());np.testing.assert_allclose(b[:20,:,0],0,atol=1e-6);np.testing.assert_allclose(b[21:,:,0],10,atol=1e-6)
        self.assertTrue((b[valid,:,1]>=0).all())

if __name__=='__main__':unittest.main()
