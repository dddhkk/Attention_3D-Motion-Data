"""Choose a visible central performer over time, explicitly allowing handoffs."""
from pathlib import Path
import json,csv
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1]

def main():
 (ROOT/'results').mkdir(parents=True,exist_ok=True)
 d=np.load(ROOT/'data/detections_2d.npz');frames=d['frames'][:,0].astype(int)
 boxes=d['bbox_xyxy'];kp=d['yolo_keypoints_px'];ids=d['track_id'];confidence=d['det_confidence']
 states=[];scores=[];back=[];previous=None
 for fi in frames:
  rows=np.flatnonzero(d['frame_index']==fi)
  rows=rows[(confidence[rows]>.4)&((boxes[rows,3]-boxes[rows,1])>90)]
  if not len(rows):rows=np.array([-1])
  states.append(rows)
  if rows[0]<0:local=np.array([-5.])
  else:
   b=boxes[rows];c=(b[:,0]+b[:,2])/2;h=b[:,3]-b[:,1]
   center=.65*640+.35*np.median(c)
   vis=kp[rows,5:,2];quality=vis.mean(1)-.8*(vis<.5).mean(1)
   overlap=[]
   for a in b:
    inter=np.maximum(np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2]),0).prod(1)
    iou=inter/np.maximum((a[2:]-a[:2]).prod()+(b[:,2:]-b[:,:2]).prod(1)-inter,1)
    overlap.append(np.sort(iou)[-2] if len(b)>1 else 0)
   local=2.2*quality+1.8*np.exp(-((c-center)/230)**2)+.7*h/max(h)-.6*np.array(overlap)
  if previous is None:score=local;parent=np.zeros(len(rows),int)
  else:
   old=states[-2];transition=np.zeros((len(old),len(rows)))
   for j,r in enumerate(old):
    for k,s in enumerate(rows):
     if min(r,s)<0:transition[j,k]=0 if r==s else 2;continue
     if ids[r]==ids[s] and ids[r]>=0:continue
     a,b=boxes[r],boxes[s];dist=np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2)/max(a[3]-a[1],1)
     transition[j,k]=2 if dist<.15 else 10
     # Favor handoffs where normalized observed limb configuration agrees.
     pa=kp[r,5:,:2];pb=kp[s,5:,:2];pa=(pa-pa[6:8].mean(0))/(a[3]-a[1]);pb=(pb-pb[6:8].mean(0))/(b[3]-b[1])
     good=(kp[r,5:,2]>.6)&(kp[s,5:,2]>.6)
     if good.any():transition[j,k]+=2*np.mean(np.linalg.norm(pa[good]-pb[good],axis=1))
   values=previous[:,None]-transition;parent=values.argmax(0);score=local+values[parent,np.arange(len(rows))]
  previous=score;scores.append(local);back.append(parent)
 chosen=np.zeros(len(frames),int);index=int(previous.argmax())
 for i in range(len(frames)-1,-1,-1):chosen[i]=states[i][index];index=int(back[i][index])
 ok=chosen>=0;safe=np.maximum(chosen,0);selected=boxes[safe].copy();keypoints=kp[safe].copy();track=np.where(ok,ids[safe],-1)
 for j in range(4):selected[:,j]=np.interp(frames,frames[ok],selected[ok,j])
 keypoints[~ok]=np.nan
 reliable=ok&(np.mean(keypoints[:,5:,2]>.4,axis=1)>=.65)
 np.savez_compressed(ROOT/'data/selected_person_roi.npz',source_frame=frames,bbox_xyxy=selected,keypoints_px=keypoints,reliable=reliable,track_id=track,detection_row=chosen)
 starts=np.r_[0,np.flatnonzero(track[1:]!=track[:-1])+1];ends=np.r_[starts[1:],len(frames)]
 segments=[dict(start_frame=int(frames[a]),stop_frame_exclusive=int(frames[b]) if b<len(frames) else 10794,track_id=int(track[a]),anchor_count=int(b-a)) for a,b in zip(starts,ends)]
 (ROOT/'data/center_segments.json').write_text(json.dumps({'method':'Viterbi path: visible body joints, image-center proximity, apparent height, overlap penalty, track-switch penalty and normalized 2D pose agreement. Track IDs are anonymous fragments, not verified identities.','segments':segments},indent=2),encoding='utf-8')
 with (ROOT/'data/selection_anchors.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['source_frame','track_id','detection_row','reliable']);w.writerows(zip(frames,track,chosen,reliable.astype(int)))
 # Inspect one middle frame per segment, with the selected crop outlined.
 cap=cv2.VideoCapture(str(ROOT/'data/attention_source.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);tiles=[];decoded=-1
 for a,b in zip(starts,ends):
  if track[a]<0:continue
  idx=(a+b-1)//2;fi=int(frames[idx])
  while decoded<fi:
   ret=cap.grab();decoded+=1
   if not ret:raise RuntimeError(fi)
  ret,im=cap.retrieve()
  if not ret:raise RuntimeError(fi)
  x1,y1,x2,y2=selected[idx].astype(int);cv2.rectangle(im,(x1,y1),(x2,y2),(255,204,31),4)
  im=cv2.resize(im,(384,216));cv2.putText(im,f'{fi/59.94:.1f}s | track {track[a]}',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
  tiles.append(im)
 cap.release()
 for page in range((len(tiles)+15)//16):
  batch=tiles[page*16:(page+1)*16];sheet=np.zeros((216*((len(batch)+3)//4),1536,3),np.uint8)
  for i,im in enumerate(batch):sheet[(i//4)*216:(i//4+1)*216,(i%4)*384:(i%4+1)*384]=im
  cv2.imwrite(str(ROOT/f'results/selection_contact_{page}.jpg'),sheet)
 print('segments',len(segments),'selected anchors',int(ok.sum()),'reliable',int(reliable.sum()),'of',len(frames),flush=True)

if __name__=='__main__':main()
