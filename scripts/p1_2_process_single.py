"""Apply the unchanged provided ground correction and an optional SG bonus."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from course_method import create_height_corrected_target

def split_valid(valid):
    x=np.r_[False,valid,False].astype(int)
    return list(zip(np.flatnonzero(np.diff(x)==1),np.flatnonzero(np.diff(x)==-1)))

def process(raw,valid,window=15):
    required=create_height_corrected_target(raw)
    smoothed=raw.copy();applied=np.zeros(len(raw),bool)
    for start,end in split_valid(valid):
        if end-start>=window:
            smoothed[start:end]=savgol_filter(raw[start:end],window,2,axis=0,mode='interp');applied[start:end]=True
    return required,create_height_corrected_target(smoothed),applied

def acceleration(x,t):
    dt=np.diff(t);v=np.diff(x,axis=0)/dt[:,None,None]
    return np.linalg.norm(2*np.diff(v,axis=0)/(dt[:-1]+dt[1:])[:,None,None],axis=-1)

def run():
    root=Path(__file__).resolve().parents[1];out=root/'results';d=dict(np.load(out/'raw_dense.npz'));raw=d['raw'];valid=d['status']==1
    text=(root/'reference/p1_2_post_processing.py').read_text(encoding='utf-8')
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='create_height_corrected_target')
    own=next(n for n in ast.parse(Path(__file__).with_name('course_method.py').read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef))
    assert ast.dump(node)==ast.dump(own),'Course algorithm must remain unchanged'
    required=create_height_corrected_target(raw);bonus=required.copy();applied=np.zeros(len(raw),bool)
    # Analysis smoothing never crosses a change of selected performer/track.
    cuts=np.r_[0,np.flatnonzero(np.diff(d['track_id'])!=0)+1,len(raw)]
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        _,bonus[lo:hi],applied[lo:hi]=process(raw[lo:hi],valid[lo:hi])
    np.save(out/'attention_raw.npy',raw);np.save(out/'attention_target.npy',required);np.save(out/'attention_bonus.npy',bonus)
    np.savez_compressed(out/'motion_stages.npz',raw=raw,required=required,bonus=bonus,visibility=d['visibility'],status=d['status'],source_frame=d['source_frame'],time_s=d['time_s'],bonus_applied=applied)
    # Six-column exports keep original sample indexes and actual visibility.
    for label,points in [('raw',raw),('target',required),('bonus',bonus)]:
        with (out/f'attention_{label}.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['frame','landmark','x','y','z','visibility'])
            for i in range(len(points)):
                for j in range(33):w.writerow([i,j,*points[i,j],float(d['visibility'][i,j])])
    with (out/'frame_mapping.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['frame','source_frame','source_time_s','status'])
        w.writerows(zip(range(len(raw)),d['source_frame'],d['time_s'],d['status']))
    acc=[acceleration(a,d['time_s']) for a in [raw,required,bonus]]
    trusted=(d['visibility'][1:-1]>=.5)&(d['visibility'][:-2]>=.5)&(d['visibility'][2:]>=.5)
    same_track=(d['track_id'][:-2]==d['track_id'][1:-1])&(d['track_id'][1:-1]==d['track_id'][2:])
    trusted &= same_track[:,None]
    common=trusted&np.logical_and.reduce([np.isfinite(x) for x in acc])
    meds=[float(np.median(x[common])) for x in acc]
    feet=np.minimum(raw[valid,31,1],raw[valid,32,1]);shifted=raw[valid,:,1]-feet[:,None]
    delta=np.linalg.norm(bonus[valid]-required[valid],axis=-1)
    meta=json.loads((out/'metadata.json').read_text(encoding='utf-8'))
    metrics={'frames':len(raw),'accepted_frames':int(valid.sum()),'accepted_percent':float(valid.mean()*100),'missing_frames':int((d['status']==0).sum()),'association_rejected_frames':int((d['status']==2).sum()),'target_uncertain_frames':int((d['status']==3).sum()),'fps':meta['fps'],'start_s':float(d['time_s'][0]),'end_s':float(d['time_s'][-1]),'required_method':'Exact provided create_height_corrected_target: per-frame lower toe Y subtraction, then clamp all joint Y >= 0.','required_function_sha256':hashlib.sha256(ast.get_source_segment(text,node).encode()).hexdigest(),'raw_lower_toe_median_y_m':float(np.median(feet)),'ground_shift_median_m':float(np.median(-feet)),'raw_below_y0_percent':float(100*np.mean(raw[valid,:,1]<0)),'required_below_y0_percent':float(100*np.mean(required[valid,:,1]<0)),'required_lower_toe_max_abs_y_m':float(np.max(abs(np.minimum(required[valid,31,1],required[valid,32,1])))),'clamped_joint_samples':int((shifted<0).sum()),'clamped_joint_percent':float(100*np.mean(shifted<0)),'low_confidence_feet_percent':float(100*np.mean(np.minimum(d['visibility'][valid,31],d['visibility'][valid,32])<.5)),'median_acceleration_m_s2':dict(zip(['raw','required','bonus'],meds)),'common_acceleration_samples':int(common.sum()),'bonus_acceleration_change_percent':float(100*(meds[2]/meds[1]-1)),'bonus_displacement_median_m':float(np.median(delta)),'bonus_displacement_p95_m':float(np.percentile(delta,95)),'bonus_filtered_frames':int(applied.sum()),'bonus_parameters':{'method':'Savitzky-Golay on raw within contiguous accepted frames, then exact ground correction','window':15,'order':2,'window_span_s':14/meta['fps'],'interpolation_of_3d':False},'interpretation':'Raw already includes MediaPipe built-in smooth_landmarks. Negative raw foot Y reflects the hip-centered coordinate convention, not measured physical ground penetration. Ground residual zero is guaranteed by construction, not an accuracy score. Real jump height is not preserved by forcing the lower toe to zero.'}
    metrics['selection']='Center-visible composite of multiple performers, not a single identity.'
    metrics['handoff_acceleration_excluded']=True
    metrics['bonus_parameters']['method']='Savitzky-Golay within contiguous valid frames of the same track; then exact ground correction.'
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(metrics,indent=2,ensure_ascii=False),flush=True)

if __name__=='__main__':run()
