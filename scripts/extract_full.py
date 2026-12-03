"""Full-frame extraction in four chunks, each with 60 warm-up source frames.
Warm-up duplicates are discarded. NaN and original timestamps are preserved.
"""
from pathlib import Path
import concurrent.futures,json,subprocess,sys,shutil
import numpy as np
import cv2,imageio_ffmpeg
ROOT=Path(__file__).resolve().parents[1]
def main():
 (ROOT/'results').mkdir(parents=True,exist_ok=True)
 if not (ROOT/'data/attention_source.mp4').is_file():
  raise FileNotFoundError('Place the source video at data/attention_source.mp4. See README.md.')
 work=ROOT/'work_chunks';work.mkdir(exist_ok=True)
 cap=cv2.VideoCapture(str(ROOT/'data/attention_source.mp4'));n=int(cap.get(7));fps=cap.get(5);cap.release()
 limits=np.linspace(0,n,5,dtype=int)
 def part(k):
  lo,hi=int(limits[k]),int(limits[k+1]);warm=max(0,lo-60);folder=work/str(k);folder.mkdir(exist_ok=True)
  with (folder/'run.log').open('w',encoding='utf-8') as log:
   subprocess.run([sys.executable,str(ROOT/'scripts/p1_extract_single.py'),'--video',str(ROOT/'data/attention_source.mp4'),'--start-frame',str(warm),'--stop-frame',str(hi),'--output',str(folder)],stdout=log,stderr=subprocess.STDOUT,check=True)
  return folder,lo-warm
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:parts=list(pool.map(part,range(4)))
 print('All inference chunks completed; merging',flush=True)
 collected={}
 for folder,drop in parts:
  d=np.load(folder/'raw_dense.npz')
  for key in d.files:collected.setdefault(key,[]).append(d[key][drop:])
 d={k:np.concatenate(v) for k,v in collected.items()}
 assert len(d['raw'])==n and np.array_equal(d['source_frame'],np.arange(n))
 out=ROOT/'results'
 anchors=np.load(ROOT/'data/selected_person_roi.npz');af=anchors['source_frame'];near=np.clip(np.searchsorted(af,d['source_frame'],side='right')-1,0,len(af)-1)
 reject=(~anchors['reliable'][near])&(d['status']!=0);d['status'][reject]=3;d['raw'][reject]=np.nan
 np.savez_compressed(out/'raw_dense.npz',**d)
 valid=d['status']==1
 rows=np.c_[np.repeat(np.flatnonzero(valid),33),np.tile(np.arange(33),valid.sum()),d['raw'][valid].reshape(-1,3),d['visibility'][valid].reshape(-1)]
 np.savez_compressed(ROOT/'data/attention_single_raw.npz',data=rows)
 meta=json.loads((parts[0][0]/'metadata.json').read_text(encoding='utf-8'))
 meta.update(requested_range_s=[0,n/fps],first_source_frame=0,last_source_frame=n-1,first_source_time_s=float(d['time_s'][0]),last_source_time_s=float(d['time_s'][-1]),frames=n,accepted_frames=int(valid.sum()),duration_s=n/fps,extraction_chunks=4,chunk_warmup_frames=60,chunk_starts=limits[:-1].tolist())
 meta['chunk_note']='Four independent temporal Pose sessions, each subsequent session warmed up for 60 original frames. Duplicate warm-up frames discarded; seam frames separately reviewed. No 3D interpolation.'
 (out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
 ff=imageio_ffmpeg.get_ffmpeg_exe()
 # Trim warm-up by exact frame index, then concatenate; no sample-rate conversion.
 for name,dest in [('pose_overlay.mp4',out/'pose_overlay.mp4'),('selected_clip.mp4',ROOT/'data/selected_clip.mp4')]:
  encoded=[]
  for k,(folder,drop) in enumerate(parts):
   target=work/f'{k}_{name}';encoded.append(target)
   subprocess.run([ff,'-y','-loglevel','error','-i',str(folder/name),'-vf',f'trim=start_frame={drop},setpts=PTS-STARTPTS','-c:v','libx264','-crf','22','-preset','veryfast','-pix_fmt','yuv420p','-threads','2',str(target)],check=True)
  manifest=work/'concat.txt';manifest.write_text(''.join("file '"+p.resolve().as_posix()+"'\n" for p in encoded),encoding='utf-8')
  subprocess.run([ff,'-y','-loglevel','error','-f','concat','-safe','0','-i',str(manifest),'-c','copy','-movflags','+faststart',str(dest)],check=True)
 print('COMPLETE full source',n,'frames;',int(valid.sum()),'accepted',flush=True)
if __name__=='__main__':main()
