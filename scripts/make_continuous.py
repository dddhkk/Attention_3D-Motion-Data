"""Separate display-only gap filling. Never modifies measured/raw analysis files."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from scipy.signal import savgol_filter
from course_method import create_height_corrected_target
from natural_handoffs import smooth_handoffs

ROOT=Path(__file__).resolve().parents[1]
def fill_for_display(raw,valid,fps):
    if not valid.any():raise ValueError('At least one accepted pose is required')
    q=raw.copy();provenance=np.zeros(len(raw),np.int8);gaps=[]
    bounds=np.diff(np.r_[False,~valid,False].astype(int))
    for lo,hi in zip(np.flatnonzero(bounds==1),np.flatnonzero(bounds==-1)):
        if lo==0:q[lo:hi]=raw[hi];kind=3
        elif hi==len(raw):q[lo:hi]=raw[lo-1];kind=3
        else:
            alpha=np.arange(1,hi-lo+1,dtype=float)/(hi-lo+1)
            q[lo:hi]=(1-alpha[:,None,None])*raw[lo-1]+alpha[:,None,None]*raw[hi]
            kind=1 if (hi-lo)/fps<=.5 else 2
        provenance[lo:hi]=kind
        gaps.append({'start_frame':int(lo),'stop_frame_exclusive':int(hi),'duration_s':float((hi-lo)/fps),'kind':int(kind)})
    return q,provenance,gaps

def main():
    out=ROOT/'results';src=out/'motion_stages.npz';before=hashlib.sha256(src.read_bytes()).hexdigest()
    d=dict(np.load(src));fps=1/np.median(np.diff(d['time_s']));valid=d['status']==1
    unified=dict(np.load(out/'unified_body.npz'))
    normalized=unified['points']
    filled,kind,gaps=fill_for_display(normalized,valid,fps)
    handoff_mask=np.zeros(len(filled),bool)
    # Short, explicitly synthetic transition across a performer/track handoff.
    # Raw observations and the analysis stages remain unchanged.
    for cut in unified['handoff_frames']:
        lo=max(0,int(cut)-6);hi=min(len(filled)-1,int(cut)+6)
        a=np.linspace(0,1,hi-lo+1,dtype=np.float32)[:,None,None]
        filled[lo:hi+1]=(1-a)*filled[lo]+a*filled[hi]
        handoff_mask[lo:hi+1]=True
    # Same optional SG parameters, now also across explicitly filled gaps.
    smooth=savgol_filter(filled,15,2,axis=0,mode='interp').astype(np.float32)
    points=create_height_corrected_target(smooth)
    prior_points=points.copy()
    points,natural_mask,natural_windows=smooth_handoffs(points,unified['handoff_frames'],fps)
    np.testing.assert_array_equal(points[~natural_mask],prior_points[~natural_mask])
    handoff_mask |= natural_mask
    natural_metrics={}
    for order,name in [(1,'joint_step'),(2,'second_difference'),(3,'third_difference')]:
        before_delta=np.linalg.norm(np.diff(prior_points,n=order,axis=0),axis=-1)
        after_delta=np.linalg.norm(np.diff(points,n=order,axis=0),axis=-1)
        affected=np.convolve(natural_mask.astype(int),np.ones(order+1,int),mode='valid')>0
        natural_metrics[name]={'before_p95':float(np.percentile(before_delta[affected],95)),
                               'after_p95':float(np.percentile(after_delta[affected],95)),
                               'before_max':float(before_delta[affected].max()),
                               'after_max':float(after_delta[affected].max())}
    (out/'natural_handoff_validation.json').write_text(json.dumps({'method':'Spherical cubic Bezier bone directions with bounded endpoint angular tangents; non-collapsing interpolated bone lengths; quintic edge fade over8frames; adaptive0.6-0.8s windows merged when overlapping.',
        'changed_frames':int(natural_mask.sum()),'outside_windows_unchanged':True,'windows':natural_windows,
        'metrics':natural_metrics,'interpretation':'Frame-difference consistency of display estimates; not ground-truth accuracy or a claim that every peak decreases.'},indent=2),encoding='utf-8')
    # The no-person outro holds the final displayed pose; it does not invent motion.
    first,last=np.flatnonzero(valid)[[0,-1]];points[:first]=points[first];points[last+1:]=points[last]
    influenced=np.convolve((kind!=0).astype(int),np.ones(15,int),mode='same')>0
    np.savez_compressed(out/'motion_continuous.npz',points=points,filled_raw=filled,provenance=kind,interpolation_influence=influenced,handoff_transition=handoff_mask,track_id=unified['track_id'],source_status=d['status'],source_frame=d['source_frame'],time_s=d['time_s'])
    with (out/'attention_continuous.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['frame','landmark','x','y','z','visibility'])
        for i in range(len(points)):
            for j in range(33):w.writerow([i,j,*points[i,j],float(d['visibility'][i,j]) if valid[i] else 0.0])
    with (out/'continuous_quality.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['frame','source_status','provenance','interpolation_influence','handoff_transition','track_id'])
        w.writerows(zip(range(len(points)),d['status'],kind,influenced.astype(int),handoff_mask.astype(int),unified['track_id']))
    assert np.isfinite(points).all()
    np.testing.assert_array_equal(filled[valid & ~handoff_mask],normalized[valid & ~handoff_mask])
    assert hashlib.sha256(src.read_bytes()).hexdigest()==before
    info={'display_only':True,'frames':len(points),'finite_frames':int(np.isfinite(points).all(axis=(1,2)).sum()),'source_accepted_frames':int(valid.sum()),'short_gap_frames':int((kind==1).sum()),'long_gap_frames':int((kind==2).sum()),'edge_hold_frames':int((kind==3).sum()),'short_gap_limit_s':.5,'provenance_codes':{'0':'accepted input; display smoothing applied','1':'short-gap linear interpolation','2':'long-gap linear transition, not recovered choreography','3':'edge hold, no measured pose'},'method':'Linear interpolation in hip-relative raw coordinates, SG15 order2, exact course ground correction. Edge hold after smoothing. Original analysis files unchanged.','last_accepted_time_s':float(d['time_s'][last]),'source_npz_sha256':before,'gaps':gaps}
    info['method']='Median body retargeting; coarse handoff/missing fill and SG15/2; local spherical cubic direction transitions with length preservation and quintic boundary fade; exact course ground correction. Raw composite observations and source time preserved.'
    info['handoff_transition_frames']=int(handoff_mask.sum())
    info['composite_not_single_identity']=True
    (out/'continuous_validation.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in info.items() if k!='gaps'},indent=2))
if __name__=='__main__':main()
