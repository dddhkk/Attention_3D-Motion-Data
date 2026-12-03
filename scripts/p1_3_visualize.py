"""Generate before/required/bonus figures and a synchronized three-stage video."""
import json
from pathlib import Path
import subprocess
import sys
import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from p1_extract_single import EDGES

COLORS=['#006CB8','#DD6B20','#13846C']
def run():
    cv2.setNumThreads(1)
    root=Path(__file__).resolve().parents[1];out=root/'results';d=dict(np.load(out/'raw_dense.npz'));p=dict(np.load(out/'motion_stages.npz'))
    arrays=[p[k] for k in ['raw','required','bonus']];t=p['time_s'];valid=p['status']==1
    meta=json.loads((out/'metadata.json').read_text(encoding='utf-8'))
    lower=[np.minimum(x[:,31,1],x[:,32,1]) for x in arrays];hip=[(x[:,23,1]+x[:,24,1])/2 for x in arrays]
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,layout='constrained')
    for k,name in enumerate(['Raw (course Pose output)','Required ground correction','Bonus smoothing + correction']):
        axes[0].plot(t,lower[k],color=COLORS[k],lw=1.5,label=name)
        axes[1].plot(t,hip[k],color=COLORS[k],lw=1.4,label=name)
    axes[0].set(ylabel='Lower toe Y (estimated m)',title='Selected center performers, same source frames in all three stages');axes[0].axhline(0,color='gray',ls='--',lw=.8);axes[0].legend(fontsize=10)
    axes[1].set(xlabel='Original source time (s)',ylabel='Hip midpoint Y (estimated m)')
    for ax in axes:ax.grid(alpha=.18)
    fig.savefig(out/'height_comparison.png',dpi=160);plt.close(fig)
    def json_values(x):return [float(v) if np.isfinite(v) else None for v in x]
    trace={'time_s':t[::20].tolist(),'lower_foot':{k:json_values(v[::20]) for k,v in zip(['raw','required','bonus'],lower)},'hip':{k:json_values(v[::20]) for k,v in zip(['raw','required','bonus'],hip)}}
    (out/'report_chart.json').write_text(json.dumps(trace),encoding='utf-8')
    confidence=np.minimum(p['visibility'][:,31],p['visibility'][:,32]);confidence[~valid]=-1
    selected=int(np.argmax(confidence))
    # Full-timeline missing-data coverage, including non-dance outro frames.
    fig,ax=plt.subplots(figsize=(12,2.7),layout='constrained')
    ax.scatter(t,p['status'],c=np.where(valid,'#13846C','#DD6B20'),s=2)
    ax.set(xlabel='Original source time (s)',ylabel='Frame status',yticks=[0,1,2,3],yticklabels=['Pose missing','Accepted','Pose mismatch','Target uncertain'],title='Every source frame is retained; invalid estimates remain NaN')
    ax.grid(alpha=.2);fig.savefig(out/'coverage_full.png',dpi=150);plt.close(fig)
    # Report evidence: observed image alongside matching 3D height plots.
    cap=cv2.VideoCapture(str(out/'pose_overlay.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);cap.set(cv2.CAP_PROP_POS_FRAMES,selected);ok,frame=cap.read();cap.release()
    if ok:cv2.imwrite(str(out/'selected_person_overlay.jpg'),frame)
    cap=cv2.VideoCapture(str(root/'data/selected_clip.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);cap.set(cv2.CAP_PROP_POS_FRAMES,selected);ok,frame=cap.read();cap.release()
    if ok:cv2.imwrite(str(out/'selected_person_crop.jpg'),frame)
    fig=plt.figure(figsize=(12.8,5.2))
    for k,name in enumerate(['Raw: hip origin','Required: toe at ground','Bonus: smooth + ground']):
        ax=fig.add_subplot(1,3,k+1,projection='3d');q=arrays[k][selected].copy();q[p['visibility'][selected]<.5]=np.nan
        for j,l in EDGES:ax.plot(q[[j,l],0],q[[j,l],2],q[[j,l],1],lw=2.7,color=COLORS[k])
        xx,zz=np.meshgrid([-.8,.8],[-.8,.8]);ax.plot_surface(xx,zz,np.zeros_like(xx),color='gray',alpha=.2)
        ax.set(xlim=(-.8,.8),ylim=(-.8,.8),zlim=(-1.2,2),xlabel='',ylabel='',zlabel='Y (m)',xticks=[-.5,0,.5],yticks=[-.5,0,.5],zticks=[-1,0,1,2],title=name)
        ax.set_box_aspect((1,1,1.6));ax.view_init(12,-60);ax.tick_params(labelsize=8)
    fig.suptitle(f'{t[selected]:.3f}s: identical viewpoint and scale (all axes in estimated meters)',fontsize=14)
    fig.savefig(out/'ground_before_after.png',dpi=160,bbox_inches='tight');plt.close(fig)
    if '--figures-only' in sys.argv:return
    writer=cv2.VideoWriter(str(out/'three_stage_comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),meta['fps'],(1280,720))
    if not writer.isOpened():raise RuntimeError('Cannot write visualization video')
    theta=np.deg2rad(25);scale=175;ground=480
    for i in range(len(t)):
        canvas=np.full((720,1280,3),250,np.uint8)
        cv2.putText(canvas,f'Center composite | original time {t[i]:.3f}s | course method comparison',(28,34),cv2.FONT_HERSHEY_SIMPLEX,.8,(30,30,30),2,cv2.LINE_AA)
        for k,(name,q,color) in enumerate(zip(['RAW','REQUIRED GROUND','BONUS + GROUND'],[a[i].copy() for a in arrays],[(184,108,0),(32,107,221),(108,132,19)])):
            ox=213+k*426
            cv2.putText(canvas,name,(ox-150,85),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2,cv2.LINE_AA)
            cv2.line(canvas,(ox-185,ground),(ox+185,ground),(140,140,140),2,cv2.LINE_AA)
            cv2.putText(canvas,'Y = 0',(ox-175,ground-9),cv2.FONT_HERSHEY_SIMPLEX,.5,(90,90,90),1,cv2.LINE_AA)
            q[p['visibility'][i]<.5]=np.nan
            pts=np.c_[ox+scale*(q[:,0]*np.cos(theta)+q[:,2]*np.sin(theta)),ground-scale*q[:,1]]
            for j,l in EDGES:
                if np.isfinite(pts[[j,l]]).all():cv2.line(canvas,tuple(pts[j].astype(int)),tuple(pts[l].astype(int)),color,3,cv2.LINE_AA)
            for j in [0,11,12,13,14,15,16,23,24,25,26,27,28,31,32]:
                if np.isfinite(pts[j]).all():cv2.circle(canvas,tuple(pts[j].astype(int)),4,color,-1,cv2.LINE_AA)
            for j in [31,32]:
                if np.isfinite(pts[j]).all():cv2.circle(canvas,tuple(pts[j].astype(int)),7,(40,40,40),1,cv2.LINE_AA)
        if not valid[i]:cv2.putText(canvas,'MISSING / UNCERTAIN: no invented pose',(100,570),cv2.FONT_HERSHEY_SIMPLEX,1,(20,70,190),2,cv2.LINE_AA)
        cv2.putText(canvas,'Same scale and camera for all panels. Hip-relative raw Y is not a measured floor height.',(28,684),cv2.FONT_HERSHEY_SIMPLEX,.57,(70,70,70),1,cv2.LINE_AA)
        cv2.putText(canvas,'Black circles: toe landmarks 31 / 32. Y-up coordinates in estimated meters. Low-confidence joints omitted.',(28,709),cv2.FONT_HERSHEY_SIMPLEX,.50,(70,70,70),1,cv2.LINE_AA)
        writer.write(canvas)
        if i==selected:cv2.imwrite(str(out/'comparison_preview.jpg'),canvas)
    writer.release()
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    for path in [out/'three_stage_comparison.mp4']:
        tmp=path.with_name('encode_'+path.name)
        subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(path),'-c:v','libx264','-crf','22','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart','-an','-threads','2',str(tmp)],check=True);tmp.replace(path)
    (out/'visualization.json').write_text(json.dumps({'snapshot_frame':selected,'snapshot_source_time_s':float(t[selected]),'chart_stride':20,'video_fps':meta['fps']}),encoding='utf-8')
    print('Visualization completed',flush=True)

if __name__=='__main__':run()
