"""Interactive course-style BlazePose viewer. No inference is rerun here."""
from pathlib import Path
import argparse
import time
import webbrowser
import cv2
import numpy as np
import viser

ROOT = Path(__file__).resolve().parents[1]
EDGES = np.array([(0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),(9,10),
    (11,12),(11,13),(13,15),(15,17),(15,19),(15,21),(17,19),
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),(11,23),(12,24),
    (23,24),(23,25),(24,26),(25,27),(26,28),(27,29),(28,30),
    (29,31),(30,32),(27,31),(28,32)])

def main():
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=4242)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    data = dict(np.load(ROOT / 'results/motion_stages.npz'))
    seq = [data[k] for k in ('raw', 'required', 'bonus')]
    continuous = dict(np.load(ROOT / 'results/motion_continuous.npz'))
    timing = dict(np.load(ROOT / 'results/playback_timing.npz'))
    seq.append(continuous['points'])
    times = data['time_s']; n = len(times)
    dt = float(np.median(np.diff(times)))
    # Decode a small synchronized source preview once; seeking must not block playback.
    cap = cv2.VideoCapture(str(ROOT / 'results/pose_overlay.mp4'), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS,1])
    preview = []
    decoded=0
    while cap.grab():
        i=decoded; decoded+=1
        if i % 4: continue
        ok, frame=cap.retrieve()
        if not ok: raise ValueError(i)
        preview.append(cv2.imencode('.jpg',cv2.resize(frame,(384,216)),[cv2.IMWRITE_JPEG_QUALITY,70])[1])
    cap.release()
    if decoded != n:
        raise ValueError(f'Preview has {len(preview)} frames; expected {n}')
    server = viser.ViserServer(host='127.0.0.1', port=args.port, label='BlazePose | Center composite')
    server.scene.set_up_direction('+y')
    server.gui.configure_theme(control_width='medium',
        show_logo=False, show_share_button=False, brand_color=(35,120,180))
    server.gui.main_panel.dock_right()
    def camera(client):
        client.camera.position = (0.0, 1.7, 6.0)
        client.camera.look_at = (0.0, 0.35, 0.0)
        client.camera.up_direction = (0.,1.,0.)
    server.on_client_connect(camera)
    if args.open:
        webbrowser.open(f'http://127.0.0.1:{server.get_port()}')
    server.gui.add_markdown(f'## BlazePose · 센터 통합 안무\n0–{times[-1]:.2f}초 · 여러 인물 → 하나의 기준 체격 · {n:,} frames · 33 joints')
    play = server.gui.add_checkbox('재생', initial_value=True)
    slider = server.gui.add_slider('프레임', min=0, max=n-1, step=1, initial_value=0)
    speed = server.gui.add_dropdown('속도', options=['0.25×','0.5×','1×','2×'], initial_value='1×')
    compare = server.gui.add_checkbox('3단계 나란히 비교', initial_value=False)
    stage = server.gui.add_dropdown('단일 화면', options=['Raw','Height corrected','Smoothed + height','Continuous display'], initial_value='Continuous display')
    match_speed = server.gui.add_checkbox('보간 동작 속도 맞춤 (재생 시간 단축)', initial_value=True)
    reset = server.gui.add_button('시점 초기화')
    reset.on_click(lambda _: [camera(c) for c in server.get_clients().values()])
    info = server.gui.add_markdown('')
    def preview_image(i):return cv2.cvtColor(cv2.imdecode(preview[i//4],cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    picture = server.gui.add_image(preview_image(0), label='원본 영상 · 선택 인물 표시', format='jpeg', jpeg_quality=75)
    server.gui.add_markdown('드래그: 회전 · 휠: 확대/축소\n\nY-up / 바닥 Y=0. Raw는 골반 중심 좌표이므로 발이 바닥 아래에 보입니다. 보정 결과는 실제 3D 정답이 아닙니다.')
    grid=[]
    for x in np.arange(-3,3.01,.25): grid.append([[x,0,-1.5],[x,0,1.5]])
    for z in np.arange(-1.5,1.51,.25): grid.append([[-3,0,z],[3,0,z]])
    server.scene.add_line_segments('/floor',points=np.array(grid,dtype=np.float32),colors=(160,173,185),line_width=1)
    nodes=[]; names=['Raw','Height corrected','Smoothed + height','Continuous display']
    for i,(name,color) in enumerate(zip(names,[(235,142,53),(46,147,218),(58,183,135),(58,183,135)])):
        cloud=server.scene.add_point_cloud(f'/pose{i}/joints',points=np.nan_to_num(seq[i][0]),colors=color,point_size=.023)
        bones=server.scene.add_line_segments(f'/pose{i}/bones',points=np.nan_to_num(seq[i][0][EDGES]),colors=color,line_width=4)
        label=server.scene.add_label(f'/label{i}',name,position=((i-1)*1.8,1.8,0),anchor='bottom-center')
        nodes.append((cloud,bones,label))
    last=time.perf_counter(); cursor=0.; last_gui_frame=0; next_gui=0.; next_preview=0.
    quality_labels=['추출 좌표 기반 스무딩','짧은 누락: 보간','긴 가림: 추정 연결 (실제 안무 복원 아님)','영상 종료: 마지막 자세 유지']
    server.gui.add_markdown('**Continuous display**는 구간별 센터 인물을 하나의 체격으로 연결한 합성 동작입니다. 동일 인물의 연속 추적이 아닙니다. 모든 관절은 파란색이며 전환/보간 여부는 상태 문구와 CSV에 기록합니다.')
    try:
        while True:
            tick=time.perf_counter(); elapsed=tick-last; last=tick
            seek=slider.value != last_gui_frame
            if seek: cursor=float(slider.value)
            elif play.value:
                if match_speed.value and not compare.value and stage.value=='Continuous display':
                    display_time=np.interp(cursor,np.arange(n),timing['display_time_s'])
                    cursor=float(np.interp(display_time+elapsed*float(speed.value[:-1]),timing['display_time_s'],np.arange(n)))
                else:
                    cursor=min(cursor+elapsed/dt*float(speed.value[:-1]),n-1)
                if cursor>=n-1: play.value=False
            f=int(cursor); other=min(f+1,n-1); alpha=cursor-f
            with server.atomic():
                for i,(cloud,bones,label) in enumerate(nodes):
                    chosen=(compare.value and i<3) or (not compare.value and names[i]==stage.value)
                    valid=i==3 or data['status'][f]==1
                    cloud.visible=bones.visible=label.visible=chosen and valid
                    if not chosen or not valid: continue
                    offset=np.array([(i-1)*1.8 if compare.value else 0,0,0])
                    points=seq[i][f].copy()
                    if np.isfinite(seq[i][other]).all(): points=(1-alpha)*points+alpha*seq[i][other]
                    points+=offset
                    cloud.points=points; bones.points=points[EDGES]
                    label.position=tuple(offset+np.array([0,1.8,0]))
                    if i==3:
                        color=(31,204,255)
                        cloud.colors=np.tile(np.array(color,np.uint8),(33,1)); bones.colors=np.tile(np.array(color,np.uint8),(len(EDGES),2,1))
                if tick>=next_gui or seek or not play.value:
                    slider.value=f;last_gui_frame=f;next_gui=tick+.1
                    quality=quality_labels[int(continuous['provenance'][f])] if not compare.value and stage.value=='Continuous display' else ('추정 가능' if data['status'][f]==1 else '누락/불확실: 원시 데이터 NaN')
                    if continuous['handoff_transition'][f] and not compare.value and stage.value=='Continuous display':quality='인물 전환: 뼈 길이 유지 + 곡선 연결'
                    quality+=f" · 선택 트랙 {int(continuous['track_id'][f])}"
                    clock_label=f"보간 속도 맞춤 · 원본 진행 {timing['source_rate'][f]:.2f}×" if match_speed.value and not compare.value and stage.value=='Continuous display' else '원본 시간 동기화'
                    info.content=f'**Frame {f+1} / {n}** · source **{times[f]:.3f} s**\n\n{quality}\n\n{clock_label}'
                if tick>=next_preview or seek:
                    picture.image=preview_image(f);next_preview=tick+.1
            time.sleep(max(.001,1/60-(time.perf_counter()-tick)))
    except KeyboardInterrupt:
        server.stop()

if __name__=='__main__':
    main()
