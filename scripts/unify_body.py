"""Retarget selected performers to one median skeleton; retain raw observations."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
CHAINS=[(11,13),(13,15),(15,17),(15,19),(15,21),(12,14),(14,16),(16,18),(16,20),(16,22),
        (23,25),(25,27),(27,29),(27,31),(24,26),(26,28),(28,30),(28,32)]

def direction(v):
 return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-7)

def normalize_body(raw,valid):
 x=raw[valid].copy();hip=(x[:,23]+x[:,24])/2;shoulder=(x[:,11]+x[:,12])/2
 stats={'hips':float(np.median(np.linalg.norm(x[:,24]-x[:,23],axis=1))),
        'shoulders':float(np.median(np.linalg.norm(x[:,12]-x[:,11],axis=1))),
        'torso':float(np.median(np.linalg.norm(shoulder-hip,axis=1))),
        'head':float(np.median(np.linalg.norm(x[:,0]-shoulder,axis=1)))}
 q=x-hip[:,None,:]
 hips=direction(x[:,24]-x[:,23])*stats['hips']/2;q[:,23]=-hips;q[:,24]=hips
 chest=direction(shoulder-hip)*stats['torso'];width=direction(x[:,12]-x[:,11])*stats['shoulders']/2
 q[:,11]=chest-width;q[:,12]=chest+width
 nose=chest+direction(x[:,0]-shoulder)*stats['head']
 headscale=stats['head']/np.maximum(np.linalg.norm(x[:,0]-shoulder,axis=1),1e-6)
 q[:,:11]=nose[:,None,:]+(x[:,:11]-x[:,0,None,:])*np.clip(headscale,.7,1.4)[:,None,None]
 for parent,child in CHAINS:
  length=float(np.median(np.linalg.norm(x[:,child]-x[:,parent],axis=1)))
  stats[f'{parent}-{child}']=length
  q[:,child]=q[:,parent]+direction(x[:,child]-x[:,parent])*length
 result=np.full_like(raw,np.nan);result[valid]=q
 return result,stats

def main():
 out=ROOT/'results';d=dict(np.load(out/'raw_dense.npz'));valid=d['status']==1
 q,stats=normalize_body(d['raw'],valid)
 ids=d['track_id'];changes=np.flatnonzero((ids[1:]!=ids[:-1])&(ids[1:]>=0)&(ids[:-1]>=0))+1
 np.savez_compressed(out/'unified_body.npz',points=q,track_id=ids,handoff_frames=changes,source_frame=d['source_frame'],time_s=d['time_s'])
 info={'method':'Hip center fixed at zero. Each limb direction is preserved and its length set to the pooled median; torso, shoulder width, hip width and head offset normalized. Face offsets scaled. These retargeted coordinates are display estimates, not original measured positions.',
       'canonical_lengths_m':stats,'track_handoffs':changes.tolist(),'track_handoff_count':len(changes),'note':'Tracker IDs can fragment or swap; handoff count is not a count of different physical people.'}
 (out/'body_unification.json').write_text(json.dumps(info,indent=2),encoding='utf-8');print('Unified body; handoffs',len(changes),flush=True)

if __name__=='__main__':main()
