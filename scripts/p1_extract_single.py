"""Extract the selected center-visible performer at every source frame.
Selections may switch performers; crop interpolation is limited to one track.
Raw world coordinates retain source timestamps and missing flags.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import cv2
import mediapipe as mp
import numpy as np

SETTINGS=dict(static_image_mode=False,model_complexity=2,smooth_landmarks=True,enable_segmentation=False,min_detection_confidence=.5,min_tracking_confidence=.5)
EDGES=[(11,12),(12,14),(14,16),(11,13),(13,15),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),(27,29),(29,31),(28,30),(30,32)]
MP17=[0,2,5,7,8,11,12,13,14,15,16,23,24,25,26,27,28]

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run(a):
    root=Path(__file__).resolve().parents[1];data=root/'data';out=Path(a.output) if a.output else root/'results';out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    with np.load(data/'selected_person_roi.npz') as archive: anchors={k:archive[k] for k in archive.files}
    cap=cv2.VideoCapture(a.video)
    if not cap.isOpened():raise ValueError('Cannot open source video')
    fps=cap.get(cv2.CAP_PROP_FPS);start=a.start_frame if a.start_frame is not None else int(np.ceil(a.start*fps));stop=a.stop_frame if a.stop_frame is not None else (int(np.ceil(a.end*fps)) if a.end else int(cap.get(cv2.CAP_PROP_FRAME_COUNT)));total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));stop=min(stop,total)
    assert 0<=start<stop<=total
    width,height=int(cap.get(3)),int(cap.get(4));n=stop-start
    raw=np.full((n,33,3),np.nan,np.float32);visibility=np.full((n,33),np.nan,np.float32);uv=np.full((n,33,2),np.nan,np.float32)
    candidate=raw.copy();status=np.zeros(n,np.int8);errors=np.full(n,np.nan,np.float32);times=np.zeros(n)
    source_frames=np.arange(start,stop)
    anchor_index=np.clip(np.searchsorted(anchors['source_frame'],source_frames,side='right')-1,0,len(anchors['source_frame'])-1)
    boxes=anchors['bbox_xyxy'][anchor_index].copy()
    next_index=np.minimum(anchor_index+1,len(anchors['source_frame'])-1)
    alpha=np.clip((source_frames-anchors['source_frame'][anchor_index])/4,0,1)
    same=anchors['track_id'][anchor_index]==anchors['track_id'][next_index]
    boxes[same]=(1-alpha[same,None])*boxes[same]+alpha[same,None]*anchors['bbox_xyxy'][next_index[same]]
    track_ids=anchors['track_id'][anchor_index]
    writers=[cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,size) for path,size in [(out/'selected_clip.mp4',(512,768)),(out/'source_segment.mp4',(width,height)),(out/'pose_overlay.mp4',(width,height))]]
    if not all(w.isOpened() for w in writers):raise RuntimeError('Video writer failed')
    cap.set(cv2.CAP_PROP_POS_FRAMES,start);clock=time.time()
    try:
        with mp.solutions.pose.Pose(**SETTINGS) as pose:
            for i,fi in enumerate(range(start,stop)):
                ok,frame=cap.read()
                if not ok:raise RuntimeError(f'Video decode failed at {fi}')
                times[i]=fi/fps
                if i and track_ids[i]!=track_ids[i-1]:pose.reset()
                x1,y1,x2,y2=boxes[i];bw=x2-x1;bh=y2-y1
                x1=max(0,int(x1-.18*bw));x2=min(width,int(x2+.18*bw));y1=max(0,int(y1-.10*bh));y2=min(height,int(y2+.10*bh))
                crop=frame[y1:y2,x1:x2];ch,cw=crop.shape[:2];scale=min(512/cw,768/ch);nw,nh=round(cw*scale),round(ch*scale);px,py=(512-nw)//2,(768-nh)//2
                fitted=np.full((768,512,3),114,np.uint8);fitted[py:py+nh,px:px+nw]=cv2.resize(crop,(nw,nh))
                writers[0].write(fitted);writers[1].write(frame)
                rgb=cv2.cvtColor(fitted,cv2.COLOR_BGR2RGB);rgb.flags.writeable=False;res=pose.process(rgb)
                if res.pose_world_landmarks:
                    candidate[i]=np.array([[lm.x,-lm.y,lm.z] for lm in res.pose_world_landmarks.landmark],np.float32)
                    visibility[i]=[lm.visibility for lm in res.pose_world_landmarks.landmark]
                    uv[i]=[[(lm.x*512-px)/scale+x1,(lm.y*768-py)/scale+y1] for lm in res.pose_landmarks.landmark]
                    # Sparse independent 2D anchors provide an association check.
                    nearest=int(anchor_index[i]);k=anchors['keypoints_px'][nearest]
                    keep=(k[:,2]>.4)&(visibility[i,MP17]>.4)
                    if keep.sum()>=4:errors[i]=np.median(np.linalg.norm(uv[i,MP17][keep]-k[keep,:2],axis=-1))/max(bh,1)
                    status[i]=1 if np.isfinite(errors[i]) and errors[i]<=.18 else 2
                    if not anchors['reliable'][nearest]:status[i]=3
                    if status[i]==1:raw[i]=candidate[i]
                annotated=frame.copy();cv2.rectangle(annotated,(x1,y1),(x2,y2),(60,210,230),2)
                if status[i]==1:
                    for j,k in EDGES:
                        if min(visibility[i,j],visibility[i,k])>=.5:cv2.line(annotated,tuple(uv[i,j].astype(int)),tuple(uv[i,k].astype(int)),(60,210,230),2,cv2.LINE_AA)
                cv2.putText(annotated,f'{times[i]:.3f}s  center composite | track {track_ids[i]} | '+['pose missing','accepted','association rejected','target uncertain'][status[i]],(18,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
                writers[2].write(annotated)
                if i%120==0:print(json.dumps({'frame':i,'of':n,'source_time_s':round(times[i],3),'elapsed_s':round(time.time()-clock,1)}),flush=True)
    finally:
        cap.release()
        for writer in writers:writer.release()
    valid=status==1
    rows=np.c_[np.repeat(np.flatnonzero(valid),33),np.tile(np.arange(33),valid.sum()),raw[valid].reshape(-1,3),visibility[valid].reshape(-1)]
    np.savez_compressed(out/'attention_single_raw.npz',data=rows)
    np.savez_compressed(out/'raw_dense.npz',raw=raw,candidate=candidate,visibility=visibility,image_uv_px=uv,status=status,association_error=errors,source_frame=np.arange(start,stop),time_s=times,crop_bbox=boxes,track_id=track_ids)
    metadata={'source_url':'https://www.youtube.com/watch?v=Sv2MLXAT8Bw','title':"NewJeans 'Attention' Dance Practice (ver.3)",'selection':'Burgundy high-top sneaker dancer, matched to the previously selected dancer at 105 s. Footwear appearance classifier + global 2D trajectory, reviewed contact sheets. No face recognition or member-name claim.','requested_range_s':[a.start,a.end],'first_source_frame':start,'last_source_frame':stop-1,'first_source_time_s':float(times[0]),'last_source_time_s':float(times[-1]),'fps':fps,'frame_stride':1,'frames':n,'source_size':[width,height],'crop_size':[512,768],'accepted_frames':int(valid.sum()),'pose_settings':SETTINGS,'mediapipe_version':mp.__version__,'source_sha256':sha(a.video),'roi_sha256':sha(data/'selected_person_roi.npz'),'coordinate_system':'(x,-MediaPipe_y,z) in model-estimated meters, hip-relative; same as course.','scope':'Full source timeline, every original frame. Bounding-box interpolation only; no 3D interpolation. Uncertain target association and unavailable poses remain NaN.','raw_definition':'Output of the supplied settings, including built-in MediaPipe smooth_landmarks=True. Raw means before course ground correction.'}
    metadata['selection']='Center-visible composite: select different performers over time using 2D visibility, center position, overlap and handoff penalties. Not one physical person. Anonymous track fragments are recorded per frame.'
    metadata['scope']='All original frames. Raw is the selected performer estimate before body normalization or transition blending. Same camera axes and original source time; no inferred global stage path.'
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print('COMPLETE',n,'frames;',valid.sum(),'accepted',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--video',required=True);p.add_argument('--start',type=float,default=0);p.add_argument('--end',type=float,default=0);p.add_argument('--output');p.add_argument('--start-frame',type=int);p.add_argument('--stop-frame',type=int);run(p.parse_args())
