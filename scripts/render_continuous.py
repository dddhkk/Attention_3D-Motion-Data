"""Native-rate source video + continuous display skeleton, labeled provenance."""
from pathlib import Path
import subprocess,json,argparse
import cv2,numpy as np,imageio_ffmpeg
from view_blazepose import EDGES
ROOT=Path(__file__).resolve().parents[1]
def main():
    cv2.setNumThreads(1);out=ROOT/'results';d=dict(np.load(out/'motion_continuous.npz'));q=d['points'];n=len(q);fps=60000/1001
    parser=argparse.ArgumentParser();parser.add_argument('--match-speed',action='store_true');args=parser.parse_args()
    timing=dict(np.load(out/'playback_timing.npz'))
    clock=timing['display_time_s'] if args.match_speed else d['time_s']
    count=int(np.ceil(clock[-1]*fps))+1
    positions=np.interp(np.minimum(np.arange(count)/fps,clock[-1]),clock,np.arange(n))
    cap=cv2.VideoCapture(str(out/'pose_overlay.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    ff=imageio_ffmpeg.get_ffmpeg_exe();dest=out/('speed_matched_playback.mp4' if args.match_speed else 'continuous_playback.mp4')
    proc=subprocess.Popen([ff,'-y','-loglevel','error','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r','60000/1001','-i','-','-an','-c:v','libx264','-crf','21','-preset','veryfast','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
    labels=['ACCEPTED INPUT + SMOOTHING','SHORT GAP: INTERPOLATED','LONG GAP: ESTIMATED TRANSITION','OUTRO: LAST POSE HELD']
    try:
        decoded=-1
        for output_index,position in enumerate(positions):
            i=int(position);alpha=position-i
            while decoded<i:
                ok,frame=cap.read();decoded+=1
                if not ok:raise RuntimeError(i)
            im=np.full((720,1280,3),(28,23,18),np.uint8);im[95:545,20:820]=cv2.resize(frame,(800,450))
            cv2.putText(im,'Attention | Center composite | One unified body',(24,38),cv2.FONT_HERSHEY_SIMPLEX,.9,(245,245,245),2,cv2.LINE_AA)
            mode='SPEED MATCHED' if args.match_speed else 'SOURCE SYNC'
            cv2.putText(im,f'{mode} | Source {d["time_s"][i]:.3f}s | Display {output_index/fps:.3f}s',(24,73),cv2.FONT_HERSHEY_SIMPLEX,.65,(190,190,190),1,cv2.LINE_AA)
            kind=int(d['provenance'][i]);color=(255,204,31)
            cv2.putText(im,'33 JOINTS / DISPLAY ONLY',(850,95),cv2.FONT_HERSHEY_SIMPLEX,.6,(230,230,230),1,cv2.LINE_AA)
            cv2.line(im,(840,600),(1260,600),(110,110,110),1,cv2.LINE_AA)
            theta=np.deg2rad(20);p=(1-alpha)*q[i]+alpha*q[min(i+1,n-1)];pts=np.c_[1050+220*(p[:,0]*np.cos(theta)+p[:,2]*np.sin(theta)),600-220*p[:,1]]
            for j,k in EDGES:cv2.line(im,tuple(pts[j].astype(int)),tuple(pts[k].astype(int)),color,2,cv2.LINE_AA)
            for pt in pts:cv2.circle(im,tuple(pt.astype(int)),3,color,-1,cv2.LINE_AA)
            label='HANDOFF: SMOOTH BONE ROTATION' if d['handoff_transition'][i] else labels[kind]
            cv2.putText(im,label,(24,585),cv2.FONT_HERSHEY_SIMPLEX,.8,color,2,cv2.LINE_AA)
            cv2.putText(im,'Filled motion is for uninterrupted display, not recovered ground truth.',(24,645),cv2.FONT_HERSHEY_SIMPLEX,.65,(230,230,230),1,cv2.LINE_AA)
            cv2.putText(im,'Original raw / required / bonus analysis data and missing flags are preserved.',(24,680),cv2.FONT_HERSHEY_SIMPLEX,.6,(180,180,180),1,cv2.LINE_AA)
            proc.stdin.write(im.tobytes())
            if i in [6558,9350] and not args.match_speed:cv2.imwrite(str(out/f'continuous_preview_{i}.jpg'),im)
            if output_index%1800==0:print(output_index,count,flush=True)
    finally:
        cap.release();proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('Encoder failed')
    cap=cv2.VideoCapture(str(dest),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);assert int(cap.get(7))==count;assert abs(cap.get(5)-fps)<.001
    cap.set(1,count-1);ok,_=cap.read();cap.release();assert ok
    print(f'PASS {dest.name}: {count} frames, {count/fps:.3f}s, final frame decoded',flush=True)
if __name__=='__main__':main()
