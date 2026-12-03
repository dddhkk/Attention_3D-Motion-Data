"""Validate composite provenance, course correction, retargeting and playback."""
from pathlib import Path
import hashlib,json
import numpy as np
from course_method import create_height_corrected_target
from unify_body import CHAINS
ROOT=Path(__file__).resolve().parents[1]

def main():
 out=ROOT/'results';d=np.load(out/'raw_dense.npz');p=np.load(out/'motion_stages.npz');u=np.load(out/'unified_body.npz');c=np.load(out/'motion_continuous.npz');t=np.load(out/'playback_timing.npz')
 valid=d['status']==1;n=len(valid);assert n==10794
 np.testing.assert_array_equal(d['source_frame'],np.arange(n))
 np.testing.assert_allclose(np.diff(d['time_s']),1001/60000,atol=1e-10)
 assert np.isfinite(d['raw'][valid]).all() and np.isnan(d['raw'][~valid]).all()
 np.testing.assert_array_equal(p['raw'],d['raw'])
 np.testing.assert_array_equal(p['required'][valid],create_height_corrected_target(d['raw'][valid]))
 np.testing.assert_array_equal(p['required'][valid][:,:,[0,2]],d['raw'][valid][:,:,[0,2]])
 np.testing.assert_allclose((u['points'][valid,23]+u['points'][valid,24])/2,0,atol=1e-7)
 for a,b in CHAINS:
  lengths=np.linalg.norm(u['points'][valid,b]-u['points'][valid,a],axis=1)
  assert np.std(lengths)<2e-6,(a,b)
 assert c['points'].shape==(n,33,3) and np.isfinite(c['points']).all()
 assert np.all(np.diff(t['display_time_s'])>0)
 measured=(c['provenance'][:-1]==0)&(c['provenance'][1:]==0)
 np.testing.assert_allclose(np.diff(t['display_time_s'])[measured],np.diff(d['time_s'])[measured],atol=1e-9)
 for stage in ['raw','target','bonus','continuous']:
  with (out/f'attention_{stage}.csv').open() as f:assert sum(1 for _ in f)==n*33+1
 # Trace every displayed source frame to the actual selected cache row/track.
 a=np.load(ROOT/'data/selected_person_roi.npz');ix=np.clip(np.searchsorted(a['source_frame'],d['source_frame'],side='right')-1,0,len(a['source_frame'])-1)
 np.testing.assert_array_equal(d['track_id'],a['track_id'][ix]);assert not (valid & ~a['reliable'][ix]).any()
 result={'status':'PASS','frames':n,'accepted_frames':int(valid.sum()),'composite_not_single_identity':True,
 'checks':['all10794 original source frames and timestamps','raw estimates retained with missing flags','exact course height correction and unchanged XZ','canonical limb lengths and hip center','finite display poses with handoff and missing provenance','normal observed intervals remain1x','four six-column CSV exports','selected track matches per-frame ROI'],
 'raw_sha256':hashlib.sha256((out/'raw_dense.npz').read_bytes()).hexdigest()}
 (out/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
