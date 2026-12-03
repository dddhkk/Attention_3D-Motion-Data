# Attention_3D Motion Data

동일 인물 한 명을 추적하는 방식 대신, 구간마다 센터에서 전신 동작이 잘 보이는 인물을 선택해 하나의 기준 체격으로 합칩니다. 서로 다른 인물의 실제 안무가 완전히 같지는 않으므로, 결과는 여러 인물을 합친 합성 동작입니다.

## 제출물

- Python 코드: `scripts/`, `run_pipeline.py`, 고정 버전 `requirements.txt`, 수업 제공 코드 `reference/`.
- 4장 보고서 PDF: [Attention_3D_Motion_Data_Report.pdf](Attention_3D_Motion_Data_Report.pdf)
- 실제 좌표와 분석: `results/attention_raw.csv`, `attention_target.csv`, `attention_bonus.csv`, `metrics.json`.
- 보너스: `results/attention_continuous.csv`, 전체 재생 MP4 두 종류, `unity/`, `scripts/view_blazepose.py`.

보고서 1장은 데이터 추출, 2장은 문제 시각화, 3장은 제공된 후처리와 추가 방법, 4장은 전후 비교와 한계입니다. 

## 보기

`start_blazepose.cmd`를 실행합니다. `Continuous display`는 체격 정규화와 전환 연결을 적용한 파란 관절입니다. 원시/지면 보정/스무딩 비교도 드롭다운과 3단계 비교 옵션으로 볼 수 있습니다. 보간 동작 속도 맞춤을 켜면 남은 누락 구간만 빠르게 통과합니다. 끄면 원본 180.08초 시간축입니다.

`results/continuous_playback.mp4`는 원본 시간 영상이고, `results/speed_matched_playback.mp4`는 보간 속도 맞춤 영상입니다. 왼쪽 선택 상자와 트랙 번호로 사용한 원본 인물을 확인합니다.

## 선택과 통합

- 기존 YOLO 2D 검출 캐시에서 관절 가시성, 화면 중심 거리, 전신 크기, 겹침을 평가합니다. Viterbi 경로에 전환 비용과 자세 차이 비용을 넣어 선택이 불필요하게 바뀌는 것을 줄입니다.
- 원본59.94fps의 모든10794프레임에서 MediaPipe Pose Heavy를 실행합니다. 다른 사람으로 선택이 바뀌면 Pose 추적 상태를 초기화하고, 독립2D 관절과 대응 검사를 합니다.
- 원시 좌표는 `(x,-y,z)`의 골반 중심 추정 좌표입니다. 선택 트랙은 프레임별로 기록하고, 품질 검사를 통과하지 못한 원시 프레임은 NaN으로 유지합니다.
- 표시용으로 팔·다리 방향을 유지하면서 길이를 전체 유효 프레임의 중앙값에 맞춥니다. 몸통, 어깨 너비, 골반 너비, 머리 높이도 기준 체격에 맞춥니다.
- 짧은 초기 연결과 누락 보간, SG15/2 및 지면 보정 후, 전환 주변 약0.6~0.8초에 뼈 방향의 구면 3차 곡선을 적용합니다. 앞뒤 움직임 방향을 반영하고 뼈 길이는 별도로 유지하며, 경계8프레임에서 원래 움직임으로 부드럽게 연결합니다. 겹친 전환 창은 합치며 가장 긴 창은1.902초입니다. 지면 클램프 때문에 발 주변 길이는 미세하게 달라질 수 있습니다.
- 전환 연결과 누락 보간은 합성 처리입니다. `continuous_quality.csv`의 handoff_transition, provenance, track_id를 보존합니다. 트랙 ID는 익명 검출기의 조각 번호이며 실제 사람 이름이나 서로 다른 인물 수가 아닙니다.

## 과제 분석

제공된 `create_height_corrected_target` 함수를 그대로 사용합니다. 프레임마다 낮은 발끝Y를 빼고 모든Y를0이상으로 제한합니다. 원시·필수·추가 스무딩 비교는 체격 정규화 이전의 선택 좌표를 사용합니다. 분석용 스무딩은 같은 트랙의 유효 연속 구간에서만 수행하며 가속도 계산은 인물 전환을 가로지르는 표본을 제외합니다.

원시 출력에도 MediaPipe 내장 스무딩이 포함됩니다. 지면 잔차0과 가속도 감소는 3D 정답 정확도가 아닙니다. 카메라 깊이 추정, 점프 높이 상실, 가림, 잘못된 대상 대응, 서로 다른 역할의 안무를 섞는 한계가 있습니다. 원본 영상의 무대 이동 경로를 복원한 결과도 아닙니다.

## 재현

Python3.11 환경에서 다음 순서로 실행합니다.

전체 패키지는 기존 원시 추출 결과로 후처리와 그래프를 재현할 수 있습니다. 코드 전용 패키지는 제공된 2D 캐시를 포함하며, 원본 영상을 `data/attention_source.mp4`에 둔 후 `--extract`로 전체 3D 추출부터 실행합니다. 캐시는 원본 영상의 프레임 순서·해상도에 대응하므로 다른 영상에 그대로 사용할 수 없습니다.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
# 전체 패키지의 원시 결과로 후처리와 분석 재현
.venv/Scripts/python run_pipeline.py
# 원본 영상과 2D 캐시로 추출부터 영상 생성까지 재실행
.venv/Scripts/python run_pipeline.py --extract --videos
```

단계별 실행은 다음과 같습니다.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/select_center.py
.venv/Scripts/python scripts/extract_full.py
.venv/Scripts/python scripts/p1_2_process_single.py
.venv/Scripts/python scripts/unify_body.py
.venv/Scripts/python scripts/make_continuous.py
.venv/Scripts/python scripts/make_playback_timing.py
.venv/Scripts/python scripts/p1_3_visualize.py --figures-only
.venv/Scripts/python scripts/render_continuous.py
.venv/Scripts/python scripts/render_continuous.py --match-speed
.venv/Scripts/python scripts/verify_center.py
.venv/Scripts/python -m unittest discover -s scripts -p test_*.py
.venv/Scripts/python scripts/view_blazepose.py --open
```

코드 전용 ZIP에는 원본 영상이 없습니다. 사용한 영상은 https://www.youtube.com/watch?v=Sv2MLXAT8Bw 이며 `data/attention_source.mp4`에 둡니다. 재현용 2D 캐시와 선택 기록은 포함되어 있습니다.

## Unity

```powershell
.venv/Scripts/python unity/install_unity.py "수업 UnityProject 경로"
```

Unity의 `Tools > Attention > Prepare Center Composite and Play`를 실행합니다. 새 `AttentionCenterBlazePose` 장면과 `StreamingAssets/AttentionCenter` 데이터를 사용합니다. 기존 한 사람 추적 데이터와 장면은 보존합니다. 같은 아바타에 통합한 좌표를 적용하지만 캐릭터 비율 때문에 발 접촉이 추출 관절과 완전히 같지는 않을 수 있습니다.

## 보고서

[4장 보고서 PDF](Attention_3D_Motion_Data_Report.pdf)는 Attention 전체 안무의 3D 관절 추출 과정을 정리했습니다. 한 사람만 추적했을 때 발생한 관절 누락을 확인하고, 구간마다 동작이 잘 보이는 센터 인물을 선택한 이유를 설명한다. 수업에서 제공한 지면 보정을 적용한 뒤 스무딩과 인물 전환 연결을 추가해 원시 데이터와 결과를 비교하고, 합성 안무의 한계도 함께 분석했습니다.

## 실제 결과

전체10,794프레임 중10,535프레임(97.60%)이 품질 검사를 통과했습니다. 기존 단일 인물 추적은87.36%였으며, 대상 선택이 달라진 비교이므로 정확도 향상 수치로 해석하지 않습니다. 내부의 짧은 누락106프레임을 보간했고,0.5초 초과 긴 누락은 없습니다. 엔딩153프레임은 마지막 자세를 유지합니다. 익명 트랙 변경50회를33개 전환 창으로 합쳐1690프레임에 표시용 곡선 연결을 적용했습니다.

이전 표시 버전과 비교한 전환 주변 관절 이동의95백분위는 약46%,3차 차분의95백분위는 약51% 감소했습니다. 전환 창 밖 좌표와 원본 시간은 유지합니다. 이는 표시 움직임의 연속성 지표이며 모든 최대값의 개선이나 정답 정확도를 뜻하지 않습니다. 상세 비교는 `results/natural_handoff_validation.json`에 있습니다.
