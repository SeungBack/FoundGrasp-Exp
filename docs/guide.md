# exp_foundgrasp 상세 가이드

간단한 실행은 [README](../README.md), 최종 비교 조건은 [비교 조건](benchmark_protocol.md)을 참고하세요.

FoundGrasp 파지 검출을 **실제 로봇(xArm7 + RealSense D435 + KORAS 그리퍼)** 에서
실행하는 파지-이적재 실험 플랫폼. 물체 박스를 스캔해 그립을 검출·선정하고,
집어서 릴리즈 박스로 옮기는 루프를 반복한다. 검출 백엔드가 교체 가능한 구조라
다른 파지 모델(비교군)을 같은 하드웨어·절차로 비교 실험할 수 있다.

<p align="center"><img src="sample_grasps.jpg" width="640" alt="검출 후보 예시"></p>

```
스캔 자세 → 캡처 → 검출(FoundGrasp) → ROI 필터 → 선정(IK·수직성·카메라 상향)
→ pre-grasp(그리퍼 개방 병행) → 저속 접근 → 파지 → 상승 → 상방 경유 → 릴리즈 → 반복
```

## 구성

```
exp_foundgrasp/
├── run.py                  실행 진입점 (python run.py [--gui|--dry-run])
├── configs/
│   ├── base.yaml           실행 설정 (로봇·카메라·그리퍼·선정·장면·옵션)
│   └── calib/              hand_eye.yaml, intrinsics.yaml, box_floor.npz, payload_baseline.npz
├── efg/                    핵심 패키지
│   ├── detectors/          파지 검출 백엔드 — 비교군 확장 지점 (base.py 계약)
│   ├── camera / robot / gripper / motion   하드웨어
│   ├── transforms / selection / roi / floor / payload / viz   파이프라인
│   └── demo.py             파지-이적재 루프
├── scripts/                사전 준비·점검 도구 (아래 "빠른 시작")
├── tests/                  단위 테스트 (하드웨어 불필요) + tests/data/sample_frame.npz
├── third_party/
│   ├── FoundGrasp/         원본 사본 — 수정하지 않음
│   └── koras-gripper-wrapper/  그리퍼 드라이버 원본 사본 — 수정하지 않음
└── outputs/                실행 산출물 (git 미추적)
```

## 요구 사항

| 항목 | 내용 |
|---|---|
| 로봇 | UFACTORY xArm7 (SDK 1.18.4, 이더넷). 설정의 **TCP offset = 그리퍼 끝**을 연결 시 적용·확인. **TCP payload = 실제 그리퍼 질량·무게중심** |
| 카메라 | Intel RealSense D435, 손목 장착(eye-in-hand). hand-eye 캘리브레이션 결과 필요 |
| 그리퍼 | KORAS 2FPA-I-03-100 (Modbus RTU, USB 시리얼). 계정이 `dialout` 그룹이어야 함 |
| GPU | CUDA GPU (FoundGrasp 추론) |
| 환경 | conda `foundgrasp` (Python 3.10, torch 2.9 cu128, numpy<2) |

## 설치

```bash
conda create -n foundgrasp python=3.10 -y && conda activate foundgrasp
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
pip install "numpy<2" scipy opencv-contrib-python pillow tqdm matplotlib albumentations h5py \
            transformers omegaconf huggingface_hub open3d pyyaml pytest
pip install git+https://github.com/seungback/graspnetAPI.git
pip install pyrealsense2 xarm-python-sdk pymodbus pyserial rerun-sdk==0.33.1 trimesh
```

- FoundGrasp 체크포인트는 git에 없다. `checkpoints/foundgrasp/final_model.pth`
  에 배치 (경로는 `detector.foundgrasp.checkpoint`). 백본 가중치는 첫 실행 시 HuggingFace 캐시로
  받는다 (오프라인 강제: `HF_HUB_OFFLINE=1`).
- `opencv-python`과 `opencv-contrib-python`을 함께 설치하지 말 것.

설치 확인 (카메라·로봇 불필요):

```bash
python -m pytest tests/ -q
python scripts/run_inference.py --npz tests/data/sample_frame.npz --vis outputs/grasps.jpg
```

## 빠른 시작

하드웨어 배치가 바뀌었을 때 순서대로 한 번씩. 각 스크립트는 결과를 `configs/base.yaml`에 기록한다.

```bash
conda activate foundgrasp && cd exp_foundgrasp

python scripts/set_roi.py            # 1) 스캔 영역: 카메라 이미지에서 물체 박스 내부 드래그
python scripts/align_scan_pose.py    # 2) 스캔 자세: 카메라를 박스 중심 수직 상방으로 (자동)
python scripts/teach_scan_pose.py    #    또는 수동 — 라이브 화면 보며 조정 후 s
python scripts/set_roi.py            # 3) 시점이 바뀌었으므로 스캔 영역 재지정
python scripts/teach_drop.py         # 4) 릴리즈 자세: 릴리즈 박스 상방으로 옮기고 Enter

python run.py --dry-run              # 5) 로봇 없이 스캔·검출·선정 확인
python run.py                        # 6) 실행 (pre-grasp 이동 중 폭 조절 후 자동 접근)
python run.py --gui                  #    브라우저에서 1회/연속 파지 선택
```

실행 중: 라이브 창에서 `q` = 정지 요청(홈 복귀 후 종료). ROI에 후보가 없거나 연속 실패
시 터미널에서 대기(Enter 재개 / q 종료). 이동 실패로 중단되면 로봇은 그 자리에 정지한다
(자동 복귀가 2차 충돌을 만들 수 있음 — xArm Studio로 확인 후 복귀).

## Rerun 뷰어

기본 설정(`rerun.viewer: native`)에서는 실행 시 별도의 데스크톱 창이 자동으로 열린다.
`.rrd` 기록 저장은 유지하며, 데이터 연결은 웹 서버와 겹치지 않는 9877 포트를 사용한다.

브라우저 방식이 필요하면 `python run.py --set rerun.viewer=web`으로 실행한다.
웹 모드에서는 아래 **동일한 주소**로 접속한다. 전체 링크를 북마크하면 된다.

[Rerun 열기](http://127.0.0.1:9090/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A9876%2Fproxy)
웹 포트는 `rerun.web_port: 9090`, 데이터 포트는 `rerun.grpc_port: 9876`이다.
`python run.py`가 서버를 시작하고, 다음 실행에서는 재사용한다. 실행이 끝나도 서버는
남아 있으며 기록은 실행별로 분리된다. `/` 주소만 열면 데이터에 자동 연결되지 않을 수
있으므로 위 전체 URL을 사용한다. 서버 시작 실패 로그는 `outputs/rerun_server.log`에 남는다.

로봇 외형은 제조사 xArm7 모델을 GLB로 변환해 부품별 흰 외장·회색 금속 재질을 보존한다.
원본에는 이미지 텍스처가 없다. 출처·라이선스는 `third_party/xarm7_visual/`에 있고,
재생성 도구는 `scripts/build_xarm_visuals.py`이다. 기구학은 기존 MJCF를 사용한다.

로봇 자세와 스캔·파지 데이터는 공통 `elapsed` 시간축으로 기록하며, 기본 뷰는
최신 시점을 따라간다. 관절각은 SDK 캐시에서 10Hz로 읽으므로 이동 중에도 갱신된다.
이 SDK 보고의 관절·TCP는 **제어기 목표값**이다. 접촉 시 실제 도달이나 이동 거리를
증명하지 않는다. 모션 기록에는 닫힘 직전/직후·C24/C31 조회 시
`joint_feedback`을 별도로 저장한다. `get_joint_states`의 실제 관절·속도·effort와
해당 관절의 제어기 FK를 목표값과 구분하며, 조회 실패를 목표값으로 대체하지 않는다.
이 기록은 파지를 거부하거나 접촉력을 제한하는 제어가 아니다.
기존 뷰어 설정이 남아 있으면 시간축을 `elapsed`로 선택하고 최신 시점 따라가기를 켠다.
`Scan snapshot (not live)`는 홈 스캔 당시의 이미지·점군이며 로봇 이동 중에도 고정된다.
`Robot / scene`에는 고정 스캔과 함께 이동 중 **최근 3프레임**의 라이브 점군도 표시한다.
`rerun.live_cloud_history`로 N을 바꾸고, 0이면 끈다. 기본 갱신은 5Hz,
픽셀 간격은 4 (`live_cloud_hz`, `live_cloud_stride`)이며 오래된 프레임부터 교체한다.
기존 카메라 공유 메모리와 로봇 보고 콜백을 사용하므로 카메라를 추가로 열거나
로봇 조회 명령을 보내지 않는다. 프레임 수신 시각을 앞뒤로 감싸는 로봇 보고 자세를
보간한 뒤 TCP 오프셋을 제거하고 hand-eye를 적용한다. 이는 **호스트 수신 시각 기준
근사 정렬**이므로 빠른 이동·depth temporal filter 잔상에 따라 점군이 어긋날 수 있다.
시간이 맞지 않거나 오래된 프레임은 버린다. 라이브 점군은 시각화 전용이며,
검출·후보 선정·모션은 기존 파지용 캡처를 사용한다. `Grasp detail`도 파지용 스캔만 표시한다.
화면에 보이는 개수는 N으로 제한되지만 `.rrd`에는 갱신 이력이 쌓여 기록 용량이 증가한다.
`--dry-run`에서는 실측 로봇 자세가 없으므로 라이브 점군을 시작하지 않는다.
충돌·폭·ROI 후처리를 통과한 후보에서 실패 위치 주변과 선정 과정에서 기각된 앞 순위를
제외하고, 남은 후보를 점수 순으로 최대 50개 표시한다 (`rerun.max_candidates`,
검출·제어 후보 수와 무관). 후보가 적으면 있는 만큼만 표시한다. `Grasp detail` 탭은
로봇을 제외한 파지 장면을 확대해 볼 수 있다. 첫 후보가 실제 선택된 `TOP 1`이다.
Matplotlib `RdYlGn`으로 표시 후보의 점수 최저→최고를 빨강→노랑→초록으로 매핑하고 범례에 범위를 적는다.
색은 현재 표시 집합 내 상대 점수이며 성공 확률이 아니다. 2D/3D와 저장 이미지는 같은
후보·검출 선 기하를 사용한다. Rerun의 `TOP 1`은 굵은 청록색 선과 라벨로 강조하며,
2D에서는 흰색 외곽선과 최상위 표시 순서를 적용한다. 나머지 후보까지 로봇 IK·전체 경로
검사를 받은 것은 아니다. 자동 실행의 `TOP 1`만 전체 경로 검사를 거쳤으며, 미리보기는
`preview: motion unchecked`로 구분한다. 성공·실패 색/지표는 표시하지 않는다.
상태 패널에는 홈 복귀·스캔·접근·닫기·상승·이송·놓기 등 동작 단계가 표시된다.
그리퍼 메쉬는 모서리를 다듬은 본체, 금속 핑거, 고무 팁의 근사 형상이며 제조사 CAD가 아니다.
개방 폭은 기존 제어 루프의 마지막 상태 판독값과 경과 시간을 표시한다(추가 Modbus 읽기 없음).
dry-run에서는 측정값이 없으므로 목표 폭 미리보기로 명시한다.

## 카메라 프로세스와 추론 초기화

기본 `calib.hand_eye`는 캘리브레이션 프로젝트의 `outputs/hand_eye_latest.yaml`을
직접 가리킨다. `calib.intrinsics: hand_eye`이면 같은 파일의 `camera_intrinsics`에서
K/D를 읽는다. 새 캘리브레이션 저장 후 프로그램을 재시작하면 적용되며, 별도 복사는
필요 없다. 다른 장비에서는 `calib.hand_eye` 경로를 수정한다. 파일이 없으면 오류로
종료하며 과거 값으로 자동 대체하지 않는다. 기존 분리형 intrinsics YAML 경로도 지원한다.

`calib.undistort: true`가 기본이다. RealSense color 정렬과 depth 필터 뒤에,
캡처 프로세스에서 보정 K/D로 RGB·depth를 동일하게 remap한다. RGB는 선형 보간,
depth는 최근접 보간(깊이 경계의 가짜 표면 방지), 영상 밖은 0이다. 출력 크기와 K는
유지하고 광학 좌표축을 회전하지 않으므로 hand-eye 변환은 그대로 사용한다.
추론·점군·Rerun·라이브 프리뷰·ROI 지정은 모두 이 보정 영상 좌표를 사용한다.
기존 `scan_roi_px` 숫자는 유지되지만 영상 내용이 보정되므로 박스 경계를 확인한다.
보정은 캐시된 맵을 재사용하며 크기 불일치·보정 파일 누락 시 조용히 우회하지 않는다.

현재 K/D는 `calibrate_intrinsics.py`의 OpenCV 추정값이다. 이 스크립트가 복사한
이전 RealSense `distortion.inverse_brown_conrady` 이름보다 생성 출처를 우선하여
OpenCV 계수로 해석한다. 출처가 확인되지 않은 inverse-Brown 계수는 거부한다.
새 NPZ에는 `rectified` 표시를 저장한다. `run_inference.py`는 예전 무표시 파일만
보정하고, 이미 보정된 파일은 저장된 영상/K를 유지해 이중 보정을 막는다.
`--set calib.undistort=false`는 기존 미보정 캡처 동작으로 돌아가는 옵션이며,
이미 보정된 NPZ를 원본 영상으로 되돌리지는 않는다.

`run.py`는 카메라 SDK의 생성·캡처·정렬·depth 필터·종료를 별도 프로세스에서 수행한다.
메인 프로세스는 공유 메모리의 최신 RGBD 한 장만 복사한다. 캡처 시각 기준 2초 이상
오래된 프레임이나 카메라 프로세스 오류가 있으면 다음 접근·자동 홈 복귀를 차단한다.
SDK의 암묵적인 재연결 대신 프레임 수신 기한을 적용하며, 종료가 멈추면 카메라
프로세스만 종료한다. USB 장치 자체의 단절을 자동 복구하거나 동작을 재개하지는 않는다.
카메라·외부 추론 worker는 터미널 SIGINT를 직접 처리하지 않고 주 제어 프로세스가
Ctrl+C 취소와 종료 순서를 관리한다. Ctrl+C 한 번은 다음 동작 차단 및 현재 이동의
정지 처리를 요청하며 자동 홈 복귀를 약속하지 않는다. 취소 중 확인된 실제 로봇 오류는
유지하고, 정상 정지가 확인되면 사용자 취소로 기록한다. 두 번째 Ctrl+C는 강제 인터럽트다.

최초 CUDA 초기화 비용은 `detector.warmup_runs: 1`로 사이클 측정 전에 처리한다.
GFLA는 실측 카메라 자세가 필요하므로 초기 홈 복귀 후 워밍업한다.
워밍업 결과는 파지 선정에 사용하지 않는다. 로그의 `검출` 시간에는 refiner가 포함되며,
공유 충돌검사·선정·로봇 이동 시간은 포함되지 않는다.
실제 실행은 로봇 홈 복귀를 완료한 뒤 그리퍼 연결·방향 점검을 진행한다.
홈 복귀 실패 시 그리퍼 점검을 시작하지 않는다. 첫 사이클은 이 홈 자세에서 바로
스캔하며 초기 홈 복귀·그리퍼 점검은 택타임에서 제외한다. 이후 사이클은 홈 복귀부터 측정한다.
`--dry-run`은 로봇 홈 이동과 그리퍼 점검을 모두 생략한다.

모델과 로봇 없이 카메라 연결만 확인하려면:

```bash
python scripts/check_camera.py --seconds 60
```

Linux UVC 경로의 연결 오류를 우회해 확인하려면 별도 RSUSB 설치를 사용할 수 있다.
SDK 2.58.2를 `~/.cache/foundgrasp-rsusb/install`에 빌드하며, 기존 Conda 패키지는
덮어쓰지 않는다. 빌드에는 C/C++ 컴파일러, make, git, curl, libusb 런타임이 필요하다.

```bash
conda activate foundgrasp
bash scripts/build_rsusb.sh
bash scripts/with_rsusb.sh python scripts/check_camera.py --seconds 60
# 카메라 확인 후 추론까지 확인 (로봇 연결/이동 없음)
bash scripts/with_rsusb.sh python run.py --dry-run
```

실제 로봇 실행에도 같은 접두사(`bash scripts/with_rsusb.sh`)를 붙인다.
접두사 없이 실행하면 기존 SDK를 사용한다. RSUSB는 커널 `uvcvideo` 대신 libusb를
사용하지만, 케이블·전원·USB 컨트롤러 등에서 발생하는 단절까지 해결을 보장하지는 않는다.
RealSense Viewer와 캡처 프로그램은 동시에 실행하지 않는다.

## 실행 옵션

실행 옵션 외의 동작은 설정 파일에서 정한다.

| | |
|---|---|
| `--gui` | 브라우저 GUI 실행 (기본 설정 `configs/base.yaml`) |
| `--confirm` | pre-grasp에서 정지하고 접근 확인 (블렌딩 비활성) |
| `--dry-run` | 스캔·검출·선정만, 로봇/그리퍼 미사용 |
| `--config PATH` | 다른 설정 파일 사용 |
| `--set KEY=VALUE` | 설정 항목 일시 변경 (반복 가능) |
| `--grasp-detector NAME` | 검출 모델 선택 (`detector.name` 별칭) |

```bash
python run.py --set live.enabled=false                   # 라이브 창 끄기
python run.py --set floor_limit.enabled=true             # 하강 제한 켜기
python run.py --set output.save_cycles=true              # 사이클 이미지 기록
python run.py --set selection.approach_max_tilt_deg=20
```

실행 설정은 `configs/base.yaml` 하나에서 관리합니다. 기본 실행·콘솔·통합 시험도
같은 파일을 읽으며, 일시 변경은 `--set`을 사용합니다. 모델 선택은 `--grasp-detector`입니다.
보정 데이터(`configs/calib/`)와 외부 모델의 설정은 실행 설정과 별개입니다.

## 설정 요약 (`configs/base.yaml`)

| 그룹 | 주요 항목 |
|---|---|
| `detector` | `name`(백엔드), `device`, `foundgrasp.{config, checkpoint, top_k, collision_detection}` |
| `calib` | `hand_eye`(T_flange_cam), `intrinsics`(캘리브레이션 K/D), `undistort`(RGB-D 왜곡 보정) |
| `robot` | `ip`, `tcp_offset_mm_deg`(플랜지→팁 끝 중앙, XYZ mm/RPY deg), `home_joints_deg`(스캔 자세), 이동·접근 속도/가속도 |
| `camera` | 해상도·fps, `postprocess`(RealSense depth 필터) |
| `gripper` | `port`(by-id 고정 경로), 힘/속도, `stroke_mm`(실물 최대 안쪽 간격), `pre_open_margin_mm`, `grip_success_min_pct`, `tip_length_mm`·`finger_width_mm`·`finger_thickness_mm`·`pad_thickness_mm`(시각화) |
| `selection` | 작업공간, `approach_max_tilt_deg`, 삽입 깊이(`approach_extra_m`), `j7_limit_deg`, `camera_up` |
| `scan_roi_px`, `drop` | 스캔 영역, 릴리즈 자세·이송 속도·경유 높이 |
| `grip_check`, `payload_check`, `floor_limit` | 아래 "선택 기능" |
| `live`, `output` | 라이브 창, 산출물 폴더·사이클 이미지 저장 |

## 하강 제한·파지 판정

**하강 제한 `floor_limit`** — 현재 기본값은 `enabled: true`, `source: plane`,
`plane_z_m: 0.06`이다. 2026-12-03 새 배치에서 기존 바닥 기준(base Z≈0)에
사용자가 확인한 상승량60mm를 더했다. 새 영상의 바닥 추정82.7mm와 차이가 남아 있으며,
그 값을 자동 보정으로 적용한 것은 아니다. 설정한 평면을 기준으로
TCP 중심과 양쪽 핑거 끝에 8mm 여유가 남도록 삽입량을 줄인다. 삽입 10mm를
남길 수 없는 후보는 접근 전에 제외하고 재선정한다. 보정한 자세로 전체 경로를
다시 검사하며 자동 실행에서도 삽입 축소량을 출력한다.
평면 모드는 저장된 높이맵을 읽지 않으며 박스 벽·잡은 물체의 외형은 반영하지 않는다.
TCP offset과 핑거 끝 위치가 실제 장착 상태와 맞아야 이 높이 기준이 유효하다.

바닥·벽의 높이를 함께 반영하려면 현재 박스 위치·스캔 자세·ROI에 맞춰 새 높이맵을
만들고 `source: map`을 지정한다. 이전 환경의 높이맵은 그대로 재사용하지 않는다.
```bash
python scripts/scan_box_floor.py        # 빈 박스 스캔 → configs/calib/box_floor.npz
python run.py --set floor_limit.source=map
```

**페이로드 파지 판정 `payload_check`** — 릴리즈 자세에서 관절 토크를 빈 손 기준값과 비교해
"손에 질량이 있는가"로 성공을 판정한다. 플렉스 팁처럼 finger 간격으로 판정할 수 없는
그리퍼용. 릴리즈 자세를 다시 티칭하면 재측정.
```bash
python scripts/calib_payload.py         # 빈 손 + 샘플 물체 → configs/calib/payload_baseline.npz
python run.py --set payload_check.enabled=true
```

**파지 성공 판정 `grip_check`** — **기본 꺼짐**: 판정값(finger %, 페이로드 Δ)을 출력만 하고 항상 이송을
진행한다 (플렉스 팁은 finger 간격 판정이 부정확하므로). `enabled: true`로 켜면 finger 간격
(`gripper.grip_success_min_pct`) + 켜져 있는 경우 페이로드 판정으로 실패를 걸러 재시도한다.
꺼진 상태에선 이 판정에 따른 실패 재시도가 동작하지 않는다.

## 비교군(다른 파지 모델) 추가

AnyGrasp는 기존 레지스트리·상주 워커를 사용합니다. SDK 코드는
`~/Workspaces/anygrasp_sdk`, 가중치는 `ckpts/checkpoint_detection.tar`, 라이선스는
`license_registration/license`에 둡니다. 원본 SDK를 수정하지 않고 워커 임시 폴더에
Python 버전에 맞는 바이너리와 라이선스 디렉터리 링크를 만들어 로드합니다.

```bash
# 최초 설치: foundgrasp 환경과 분리된 efg-anygrasp 환경
bash envs/setup_anygrasp.sh

# 저장 프레임으로 검사 — 로봇/카메라 연결 없음
python scripts/run_inference.py --config configs/base.yaml \
  --grasp-detector anygrasp --npz outputs/live_frame.npz \
  --warmup 3 --repeat 5 --record-dir outputs/anygrasp_check \
  --out outputs/anygrasp_check/grasps.npy --vis outputs/anygrasp_check/overlay.jpg

# 동일 설정에서 AI만 교체: 위 명령의 --grasp-detector foundgrasp
# 실제 실행 (기존 캘리브레이션·모션·그리퍼·재시도 설정 상속)
python run.py --config configs/base.yaml --grasp-detector anygrasp
```

`--grasp-detector`는 `detector.name`을 덮어쓰는 별칭이며 `--set detector.name=...`도
계속 지원합니다. 기본 검출기는 FoundGrasp이며 현재 통합 실행의 추론 설정을 유지합니다.
`configs/base.yaml`은 **FoundGrasp / AnyGrasp / RNGNet / GFLA**용 공통 실행
프로토콜입니다. EconomicGrasp/HGGD는 아직 이 프로토콜의 검증 대상에 포함하지 않습니다.

RNGNet과 GFLA도 원본 저장소를 수정하지 않고 별도 환경의 상주 워커로 실행합니다.

| 방법 | 원본 저장소 / 체크포인트 기본 위치 | 설치 |
|---|---|---|
| RNGNet | `~/Workspaces/RegionNormalizedGrasp/checkpoints/realsense` ([원본](https://github.com/THU-VCLab/RegionNormalizedGrasp)) | `bash envs/setup_hggd.sh` |
| GFLA | `~/Workspaces/GFLA-release/base_weights/realsense_best.pth` + `FastSAM-s.pt` ([원본](https://github.com/Nx1021/GFLA-release)) | `bash envs/setup_gfla.sh` |

설치 스크립트는 Python 3.10 / PyTorch 2.9 / CUDA 12.8 환경과 원본 커밋을 고정하고,
RTX 5090용 PyTorch3D를 빌드해 두 환경에서 재사용합니다. GFLA의 Python 3.11 annotation과
사용하지 않는 Windows 바로가기 import는 격리 워커에서만 호환 처리합니다.
공식 체크포인트에 남은 비활성 CSF decoder 24개 키만 명시적으로 제외하고,
실제로 사용하는 모든 가중치의 누락·shape 불일치는 오류로 처리합니다. 이 내역도 기록합니다.

```bash
# 동일한 설정에서 인식 모델만 교체
python run.py --config configs/base.yaml --grasp-detector rngnet
python run.py --config configs/base.yaml --grasp-detector gfla

# 저장 프레임 검사 (로봇/카메라 연결 없음)
python scripts/run_inference.py --config configs/base.yaml \
  --grasp-detector rngnet --npz outputs/live_frame.npz \
  --record-dir outputs/rngnet_check --vis outputs/rngnet_check/overlay.jpg

# GFLA: 새 사이클 저장본에는 촬영 당시 T_base_cam이 포함됨
python scripts/run_inference.py --config configs/base.yaml \
  --grasp-detector gfla --npz outputs/captured_frame_with_pose.npz \
  --record-dir outputs/gfla_check --vis outputs/gfla_check/overlay.jpg
```

**GFLA의 추가 입력:** 원본은 RGB-D/K뿐 아니라 카메라→작업대 변환도 사용합니다.
이 실험에서는 **작업대 좌표계=로봇 베이스(평면 Z=0)**를 가정하고, 홈에서 실측한
플랜지 자세와 hand-eye로 계산한 `T_base_cam`을 프레임과 함께 전달합니다.
평면 추정이나 항등행렬 대체는 하지 않습니다. 같은 실행 조건을 쓰지만,
GFLA만 이 보정 정보를 인식에 쓰므로 **동일한 입력 정보량의 비교라고 주장하지 않습니다**.
가정·자세 출처는 manifest와 저장 프레임에 기록합니다.
오래된 저장본에 자세가 없으면 `--camera-pose /path/to/T_base_cam.npy`(4×4, 미터)를
제공해야 합니다. 홈에서 촬영한 프레임임을 확인한 경우에만 `--assume-home-pose`로
설정된 홈 FK+hand-eye를 명시적으로 가정할 수 있습니다. `run.py --dry-run`도
실측 자세가 없어 홈 자세를 가정하고 이를 출력합니다.

공통 설정은 같은 입력 ROI·실측 K·폭 한계·공유 충돌 검사(voxel 1cm, 접근 5cm,
thresh 0.01)·ROI 필터·IK·대칭 선정·모션을 사용합니다. FoundGrasp의 최종 NMS/top-50과
AnyGrasp 데모의 외부 NMS를 켜고, 각 모델의 내부 후보 생성·refiner/내장 CD를 유지합니다.
SDK 내부 처리는 비공개이므로 동일한 내부 후보 수를 보장하지 않습니다.
RNGNet은 원본 `test_graspnet.py`의 2D 중심 NMS(최대 48개 영역), 영역당 10개 후보를
사용합니다. 선택 사항인 내부 충돌 검사(voxel 1cm, 접근 5cm)는 켜고,
이 테스트 경로에 없는 최종 3D NMS는 추가하지 않습니다. 원본 실행 스크립트의
기본값(내부 충돌 검사 꺼짐)이나 데모(추가 score 필터·NMS·top-50)와 구분되는 설정입니다.
GFLA는 원본 SDF 충돌 검사·force closure·3cm/30° NMS를 유지합니다.
RNGNet의 ROI 밖/무효 depth 중심은 다른 물체의 평균 depth로 채우지 않고 제외하며,
네트워크 입력 resize는 기존 시뮬레이션 어댑터의 nearest 방식을 사용합니다
(원본 데이터셋 로더의 PIL resize와 구분). 이 입력 어댑터 차이와 내부 처리 설정도
워커 메타데이터에 남깁니다.
RNGNet의 깊이 입력 정규화는 **양수인 유효 depth의 평균**을 뺍니다. 원본 데모의
전체 영상 평균을 ROI 마스킹 뒤 그대로 사용하면 무효값 0이 평균을 낮춰,
물체 대신 ROI 경계에 후보가 몰리는 문제가 있었습니다. 무효 depth 자체를 보간하거나
ROI 밖 정보를 추가하지 않으며, local patch·점군·충돌 검사에는 기존 depth를 사용합니다.
FoundGrasp는 refiner가 실제 평가한 최대 개방 폭의 출력 누락만 어댑터에서 복원합니다.
원본/공통 조건의 차이와 충돌 검사의 범위는 [비교 조건](benchmark_protocol.md)에 정리했습니다.
실장비 설정은 refiner 측정면 검사에 `VERIFIER_BODY: center`를 사용합니다.
5mm 격자 셀이 몸체에 조금만 걸쳐도 포함하는 원본 `overlap` 대신, 셀 중심이 몸체 안에
있는 경우 검사합니다. 얇은 물체에서 격자 근사로 인한 과도한 기각을 줄이기 위한 변경이며,
원본 판정을 재현하려면 `detector.foundgrasp.refiner.env.VERIFIER_BODY=overlap`으로 설정합니다.
측정면 거리 2.5mm와 refiner 신경망·공유 충돌 검사는 유지합니다.
공통 설정의 AnyGrasp 검사 높이는 기존 FoundGrasp 후보와 같은 20mm로 지정합니다.
모든 검출기의 최종 출력 폭에 `postprocess.open_multiplier`(기본 1.2)를 곱한 뒤
실측 `gripper.stroke_mm`(120mm)로 제한합니다. FoundGrasp도 refiner 이후 최종 폭에 적용합니다.
예: 60mm → 72mm, 90mm → 108mm, 100mm → 120mm. 후보 폭 한계 100mm는 그대로입니다.
AnyGrasp의 숨은 x1.2 마진을 추정해 나누던 코드는 제거했습니다.
RNGNet의 학습된 폭에는 워커에서 추가 배율을 적용하지 않습니다.
GFLA 원본 출력에는 `WIDTH_ADD=16mm`가 이미 포함되며, 이 값을 보존한 뒤
공통 실행 배율 1.2를 적용합니다. 폭 필터는 배율을 적용하기 전 모델 출력 폭을 검사합니다.
이는 실제 장비의 공통 실행 비교이며, 시뮬레이터의 raw-width × 1.2 규약을 그대로
재현했다는 의미는 아닙니다. 기존 단독 실행 결과와 공통 프로토콜 결과를 구분해 기록하세요.

`efg/perception.py`는 실제 실행과 저장 프레임 검사에 같은 인식·후처리 경로를 제공합니다.
`efg/recording.py`는 실제 설정, 코드/가중치/캘리브레이션 해시, 원본 저장소 커밋,
워커 환경, 입력 RGB-D/K와 촬영 자세,
필터 전후 후보와 단계별 개수·시간을 기록합니다. `output.save_cycles=true`이면
실행에서도 사이클/재추론별로 같은 산출물을 저장합니다.
비교군의 **워커 내부 시간**은 전처리+모델+디코딩/고유 필터를 CUDA 동기화 후 측정하고,
**검출 시간**은 파일 통신·폴링까지 포함합니다. 공통 후처리 시간은 별도입니다.
모델 로딩과 워밍업은 측정에서 제외됩니다. 이송 완료를 실제 파지 성공으로 간주하지 않습니다.

검출 백엔드 하나만 구현하면 ROI·좌표 변환·선정·모션·판정은 그대로 쓰인다.

1. 원본 코드를 `third_party/<Name>/`에 두고(무수정), `efg/detectors/<name>.py`에 구현:
   ```python
   from ..paths import THIRD_PARTY, add_vendor_paths
   from .base import GraspDetector

   class MyDetector(GraspDetector):
       name = "mymethod"
       def __init__(self, cfg, device="cuda"):
           super().__init__(cfg, device)
           add_vendor_paths(THIRD_PARTY / "MyMethod")
           ...  # cfg = 설정의 detector.mymethod 블록
       def detect(self, rgb, depth_m, K, top_k=None):
           ...  # → graspnetAPI GraspGroup (카메라 좌표계, score 내림차순)
   ```
   계약: 입력 `rgb (H,W,3) uint8`, `depth_m (H,W) float32 m (무효=0)`, `K (3,3)`; 출력은
   graspnetAPI 규약(회전행렬 1열=접근, 2열=개폐, width·depth 미터).
2. `efg/detectors/__init__.py`의 `REGISTRY`에 `"mymethod": ("efg.detectors.mymethod", "MyDetector")` 추가.
3. 설정에 `detector.mymethod: {...}` 블록을 두고 `detector.name: mymethod` (또는 `--set detector.name=mymethod`).

오프라인 검증: `python scripts/run_inference.py --npz tests/data/sample_frame.npz --set detector.name=mymethod --vis outputs/my.jpg`

## 운용 규칙 · 안전

- **그리퍼**: 전원 투입 후 본체 버튼(I)으로 초기화. 소프트웨어 Modbus 초기화(101)는 close 방향
  학습을 손상시키므로 금지 (`initialize_on_connect: false` 유지). 연결 시 개방·close 방향을
  실측 점검해 이상 상태로 로봇이 움직이는 것을 차단한다.
- **로봇**: 확인 프롬프트가 필요하면 `--confirm`으로 실행하고 비상정지에 손을 올린 채 진행.
  TCP offset·payload가 실제 그리퍼와 다르면 삽입 깊이·충돌 감지(C31)가 어긋난다.
- **캘리브레이션**: 카메라 마운트를 다시 조이거나 위치가 바뀌면 hand-eye 재캘리브레이션
  (별도 도구 `r_foundgrasp/02.dev/hand_eye_calib`) 후 `configs/calib/hand_eye.yaml`·`intrinsics.yaml` 교체.
- **팁·툴 교체 시**: TCP offset/payload, `gripper.stroke_mm`, `selection.max_grasp_width_m`,
  파지 판정 방식(`grip_success_min_pct` 또는 `payload_check`) 재검토.

## 점검 도구

```bash
python scripts/camera_preview.py                 # D435 라이브 (s: 프레임 npz 저장)
python scripts/gripper_test.py [--status]        # 그리퍼 연결·개폐 / 상태만
python scripts/gripper_direction_check.py        # 펌웨어 방향 반전 여부 실측 판정
python scripts/run_inference.py --live --vis outputs/live.jpg   # 검출만
```

## 테스트

```bash
python -m pytest tests/ -q     # 변환·선정·모션·그리퍼(모의), 카메라 수명 관리,
                              # 설정 상속, 검출기 입출력·워커 프로토콜 검증
```

## 트러블슈팅

| 증상 | 조치 |
|---|---|
| `그리퍼 포트 열기 실패` | `ls -l /dev/serial/by-id/`로 경로 확인 → `gripper.port`. 권한: `sudo usermod -aG dialout $USER` 후 재로그인 |
| `grip_close 방향 점검 실패 (반전/무동작)` | 펌웨어 방향 손상 — 24V 재투입 + 핑거 자유 상태에서 버튼(I) 초기화. 임시 우회 `gripper.grip_mode: "position"` |
| `후보 N개 → ROI 내 0개` 반복 | ROI가 박스 안쪽인지, 스캔 자세 변경 후 `set_roi.py`를 다시 했는지 확인 |
| 선정 후보 전부 `작업공간 밖` | `--dry-run`은 로봇 자세가 없어 정상. 실행 시엔 `selection.workspace_*_m`·hand-eye 확인 |
| `릴리즈 자세가 기준값 측정 자세와 다름` | `teach_drop.py` 후 `calib_payload.py` 재실행 |
| C31 충돌 감지 | 주변 물체 걸림 여부 확인. 실제 접촉이 없으면 TCP payload 질량·무게중심과 가속도 점검. 닫힘 시간 초과와는 다른 오류 |
| 시작하자마자 C31, 사이클 0 | 컨트롤러에 C31이 남아 있어 실행 전 중단된 상태. 원인 해소 후 `python run.py --recover-c31`에서 `해제`를 입력하면 정지·빈 큐를 확인하고 C31만 1회 해제. STOP 유지 확인 후 종료하며, 실험은 별도로 시작 |
| `TCP offset 설정 실패 (code=1)` | 함께 출력되는 컨트롤러/서보 오류 확인. 예: C12는 2번 관절 서보 오류, S34는 모터 과부하. Studio에서 해당 관절 오류와 실제 부하를 확인하며 TCP 값을 임의 변경해 우회하지 않음 |
| 백본 다운로드 시도 | 오프라인이면 `HF_HUB_OFFLINE=1` |

## 설계 근거 (요약)

- **ROI = depth 마스킹 + 투영 필터**: 전체 프레임 추론은 top-k가 ROI 밖 물체 더미에 몰려 ROI 내
  0개가 되는 문제가 실측됨. ROI 밖 depth를 0으로 두면 인공 표면 없이 후보가 ROI 안에서만 생긴다.
- **선정**: score 순으로 첫 실행 가능 후보 채택. 같은 후보의 두 파지 대칭 중
  관절 이동 비용이 작은 경로를 선택. tilt 상한 25°(29°에서 self-collision 실측).
- **모션**: 그리퍼 폭 조절은 pre-grasp 이동과 병행. 파지 후 pre-grasp까지 복귀해
  파지 방향을 유지하며 상승한 뒤 릴리즈 자세로 조인트 이송하며 자세 전환.
  제어된 종료만 홈 복귀.
- **재시도**: 실패 시 홈 복귀 후 전체 재스캔(물체가 밀렸을 수 있음), 직전 실패 지점 반경 제외.

접근은 pre-grasp 이동을 먼저 비차단 전송하고, 이동 중 그리퍼 폭을 조절합니다.
폭 도착을 확인한 뒤에만 grasp 명령을 전송합니다. 폭 조절이 늦으면 pre-grasp에서
대기할 수 있으며, 조절 중에도 카메라·중단 요청을 확인합니다.
통합 실행의 `gripper.pre_open_during_reporting: true`에서는 후보의 전체 경로 검사와
스캔 위치 정지 확인 후 폭 명령을 먼저 보내고, 선정 이미지·기록 갱신과 겹칩니다.
최종 접근 전에는 기존 위치 도착·정착·상태 검증을 그대로 수행합니다. ACK만으로
통과하지 않으며, 준비 중 오류나 첫 접근 명령 거절 시 남은 폭 명령을 취소합니다.
새 스레드는 사용하지 않습니다. 선행 시간이 짧거나 그리퍼가 느리면 pre-grasp 정지는
여전히 발생할 수 있습니다. 수동 확인·dry-run에서는 이 선행 명령을 보내지 않습니다.
`robot.pregrasp_blend_radius_mm` 설정은10mm입니다. 이동과 최종 접근의 속도·가속도가
같을 때만 이 반경으로 연결합니다. 현재처럼 두 상한이 다르면 기존 pre-grasp에서
정확히 정지하도록 검사·전송해 속도 구간을 분리합니다. 별도 호스트 대기는 추가하지 않습니다.
홈→pre-grasp는 `robot.travel_speed_mm_s`(1000 mm/s), 잡기 직전 pre-grasp→grasp는
`robot.approach_speed_mm_s`(200 mm/s)를 사용합니다.
가속도는 각각 `robot.travel_acc_mm_s2`(2160 mm/s²)와
`robot.approach_acc_mm_s2`(600 mm/s²)를 적용합니다. 마지막 100mm의 접촉 구간에
국한한 감속이며 경유점은 추가하지 않았습니다. 실제 장애물 여유나 특정 위치에서의
실측 속도를 보증하지 않습니다.
이 값들은 접촉을 줄이기 위한 초기 조정값이며 최적값으로 검증된 수치가 아닙니다.
travel 가속도를 생략한 기존 설정은
approach 가속도를 공유합니다. 확인 모드에서도 각 명령에 이 값을 명시해 이전 이동의
가속도가 최종 접근에 남지 않도록 합니다. 재선정 역방향 복귀는 기존의 보수적인
복귀·접근·검사 통과 명령 상한을 모두 지킵니다. 최종 파지점은 정지 후
위치 2 mm·자세 1° 이내 도착을 확인해야 그리퍼를 닫습니다. 카메라 오류나
로봇 오류, 접근 시간 초과 시 정지하고 대기 명령을 취소합니다. 파지·릴리즈·스캔
정지는 유지됩니다. `drop.cartesian_transfer_blend_radius_mm: 10`에서는 각 상승 경로에
같은 릴리즈 TCP까지 Cartesian 명령으로 연결하는 대안을 먼저 검사합니다.
릴리즈 TCP는 시작 시 제어기 FK로 확인한 기존 관절 목표의 위치·자세이며,
설정한 `height_offset_mm`도 반영합니다. 현재는 최종 놓기 자세를 직접 기록했으므로0입니다.
경로 대안을 찾더라도 이 릴리즈 위치·자세를 바꾸지 않습니다.
상방 반경은 기존 높이 여유와 인접 구간 길이로 제한하고, 목적지가 설정된 수평 이송
최소 높이보다 낮으면 그 Cartesian 대안을 만들지 않습니다. 릴리즈까지의 중간 IK·J7·
카메라 방향과 전체 native 경로 검사를 통과해야 채택하며, 이동 중 재계획은 하지 않습니다.
Cartesian 대안이 기각되면 같은 높이의 기존 정지 후 조인트 이송을 검사합니다.
선택된 방식은 `이송 방식`에 표시합니다. 이 설정을 0으로 두면 기존 경로만 사용합니다.
기존 관절 기준의 `payload_check`와 Cartesian 이송은 병용하지 않습니다.

Cartesian 이송은 상방 도착 정지·조인트 재검사를 거치지 않고 이미 수락된 명령을
연속 전송합니다. 릴리즈에서는 실제 TCP 위치 2 mm·자세 1° 이내, 정지·빈 큐 조건을
확인한 뒤 놓습니다. 실제 J7 제한도 감시하지만 최종 7개 관절각을 기존 목표와 같게
강제하지는 않습니다. 독립 IK 표본은 연속 관절해 보장이 아니며, 잡힌 물체의 전체
충돌 체적을 검증하는 기능도 아닙니다. 초기 탈출의 걸림·C31은 별도로 남은 문제입니다.

조인트 대안에서는 상승→조인트 이송의 혼합 블렌딩을
`drop.transfer_blend_radius_mm: 0`으로 기본 해제합니다. FW 2.7.1 실험에서 20 mm
연결부 부근에 C24가 재발했으며, 감속 사전 검사 통과 후에도 실제 오류가 발생했습니다.
높은 경유점에서 정지·빈 큐·TCP 위치 2 mm/자세 1° 이내 도착을
`drop.transfer_confirm_s`(0.05초) 동안 확인한 뒤, 실제 관절 상태에서 아직 전송하지 않은
조인트 이송 단계를 준비합니다. 목표 관절과 정지 반경은 유지하고, 이 단계의 검사에서만
속도 초과가 나오면 준비된 이송 명령의 속도·가속도를 제한적으로 낮춰 재검사합니다.
검사 중 시작 관절이 변하거나 J7 제한을 벗어나면 이송을 보내지 않습니다.
0보다 큰 값은 검증되지 않은 혼합 연결 경로를 사용하므로
현재 장비의 오류 대응으로 다시 켜지 않습니다.
파지 후에는 파지 자세로 pre-grasp까지 기존 100mm 역방향 복귀를 유지합니다.
`drop.escape_path: approach_axis`는 최저 이송 높이에서 이 복귀 직선을 상공까지
연장하는 대안을 먼저 검사합니다. pre-grasp에서 수직으로 꺾는 방향 전환을 없애고,
상공 경유점의 XY만 바꿉니다. 첫 복귀의 목표·명목 상한, 이송 높이·릴리즈 목표는 유지하며 새 정지는
추가하지 않습니다. pre-grasp는 저속 복귀와 빠른 상승을 구분하는 명령 경계로 남습니다.
전체 경로를 다시 검사하므로 native 검사에 따른 실제 수락 속도는 달라질 수 있습니다.
기존 작업 공간 안의 경로이며, 관측된 점군에서 닫힘 전체 폭을 포함한 핑거 영역의
추가 간섭이 없는지 비교한 뒤 전체 IK·컨트롤러 검사를 통과해야 채택합니다.
검사 불가·추가 간섭·경로 기각 시에는 기존 수직 상승 대안을 계속 검사합니다.
접근 전과 파지점 도착 후에 각각 검사하며, 도착 후에는 실측 TCP로 연장 방향을 다시
계산합니다. 잡힌 물체·가려진 공간·실제 연결 곡선과 상공→릴리즈 구간의 외부 충돌은
이 관측 검사에 포함되지 않습니다.
`vertical` 또는 키 생략 시 기존 XY 고정 상승만 사용합니다. 높은 경로·자세 전환
대안도 기존 형상을 유지합니다. 초기 100mm의 걸림이나 C24 해소를 보증하는 기능은 아닙니다.
기본 `drop.lift_orientation: grasp`는 각 높이에서 먼저 검사할 자세입니다. 이 경로는
Cartesian 복귀·상승 동안 파지 방향을 유지하고 조인트 이송에서 릴리즈 자세로 전환합니다.
`drop.route_search: true`이면 높이와 상승 중 자세 전환 대안도 탐색합니다.
기존 높이·기울기 경로가 모두 기각된 경우에만
`drop.upright_yaw_offsets_deg: [15, -15, 30, -30]`의 수직 자세 방향 대안을 검사합니다.
최근접 수직 자세의 툴 z축을 기준으로 회전하며, 파지점·pre-grasp와 상승 XY는 유지합니다.
추가 회전 전에는 파지 자세를 유지한 채 `drop.min_transfer_height_m`보다 높은 경유점까지
올라가는 경로를 사용하고, 경유점 블렌딩 반경도 해당 높이 위로 제한합니다.
이 구간부터 J7 한계를 만족하지 못하면 그 대안도 기각합니다.
명시적인 최소 높이가 있어야 사용할 수 있고, `[]`이면 기존 탐색만 수행합니다.
방향 대안은 중복 없는 최대 8개, 각각 0°를 제외한 ±45° 이내로 제한합니다.
모든 대안에 중간 IK·카메라 방향·컨트롤러 경로 검사를 동일하게 적용합니다.
환경과 잡은 물체의 전체 충돌 경로를 보장하는 기능은 아니며, 전부 기각되면
그리퍼를 닫기 전에 검사된 역방향 복귀와 재선정을 수행합니다.
상승 목표를 180° 뒤집는 대안은 `grasp` 모드에서 허용하지 않습니다.
2026-11-04 기록에서 회전이 섞인 pre-grasp 연결부를 지나며 실측 J7이
−86°에서 −120°까지 변하고 C31이 발생했습니다. 자세 유지는 그 구간의 툴 회전을
없애기 위한 조치이며, 7축 로봇의 개별 관절각이 고정된다는 보장은 아닙니다.
상승 중에도 실측 J7을 계속 확인하며 범위를 벗어나면 큐를 정지합니다.
`upright`는 홈 툴 z축 방향으로 세우고, `home`은 홈의 전체 방향에 맞추는 기존 모드입니다.
이 두 모드는 상승 방향의 180° 대칭 후보도 검사합니다. 기본
`robot.retreat_blend_radius_mm: 0`에서는 pre-grasp 복귀 도착·정지·빈 큐를
확인한 뒤 상승 명령을 보냅니다. 복귀 중 C31 또는 도착 확인 실패가 나면
상승·조인트 이송을 보내지 않습니다. 양의 반경을 지정하면 pre-grasp에서 연결합니다.
`robot.first_retreat_blend_radius_mm`을 지정하면 첫 복귀 코너에만 우선 적용하며,
자세 전환 대안의 뒤쪽 경유점에는 기존 `retreat_blend_radius_mm`을 사용합니다.
연결 명령 직전에는 오류/상태/실측 J7을 확인하지만 pre 도착을 기다리지 않습니다.
명령 전송 뒤 발생하는 C31의 정지 보호도 그대로이며, 연결이 접촉 대응 제어는 아닙니다.
접근·복귀 반경은 인접 직선 구간 길이의 1/4 이하로, 상방 반경은 기준 높이까지의
상승 거리의 1/4 이하로 제한합니다. 반경을 키우면 경유점
주변에서 경로를 더 둥글게 통과합니다. 현재 `drop.via_height_m: 0.41`,
`drop.min_transfer_height_m: 0.31`은 기존350/250mm에 새 pick 상승량60mm를 더한 값입니다.
후자는 수평 이송 시작 높이의 하한입니다.
이전 하한25cm는 빈 높이10cm와 적재물을 고려한 값이었습니다. 하한을 `null`로 설정하면
더 낮은 경로를 만들지 않습니다. 각 경유점은 `max(grasp 높이 + selection.lift_height_m,
해당 후보 높이, pre-grasp 높이 + 5 cm)`에 높이 여유와 유효 블렌딩 반경 중 큰 값을
더합니다. `drop.transfer_clearance_margin_mm`의 기본값은 10 mm이므로,
다른 하한이 더 높지 않으면 현재 이송 시작점은320mm입니다.
이는 연결 코너의 높이 여유이며, 내려가는 릴리즈 조인트 경로 전체의 최저 높이나
박스·물체 충돌을 보장하지는 않습니다. 높은 경유점의 IK·J7도 파지 후보 선정 시
검사하며, 파지점 도착 후 **그리퍼를 닫기 전** 실측 자세에서 IK·J7을 다시 확인합니다.
경로 생성기는 허용된 낮은 높이부터 `drop.height_search_step_m` 간격으로 검사하고,
기존 기준 높이를 마지막에 포함합니다. 기본 간격은 10mm로, 다른 높이 하한이 없으면
실제 TCP 목표는 260·270·280·…·360mm입니다.
각 높이에서 설정 자세 → 기울임을 25%·50%·75%·100% 줄인 자세를 시도합니다
(`drop.tilt_correction_fractions`). 실측 재검사는 이전에 통과한 경로를 우선합니다.
후보는 순차 생성하며, 현재 후보가 통과하면 이후 대안은 만들지 않습니다. 탐색 순서와
각 후보에 적용하는 IK·native 검사는 그대로이고, 앞 후보가 기각되면 다음 것을 생성합니다.
경로가 같은 대안은 중복 검사하지 않습니다. 같은 정지 상태의 계획 안에서 공통 경유점의
성공한 IK 질의도 재사용하며, 로봇 시작 자세가 바뀐 새 계획에는 재사용하지 않습니다.
높이는 최대 64개까지 허용하며,
간격이 너무 작아 이를 넘으면 오류로 알려 줍니다. 높은 경로를 임의로 잘라내지 않습니다.
자세를 바꾸는 대안에는 pre-grasp 위의 짧은 수직 경유점을 둡니다. 경유점 블렌딩을
인접 구간 길이의 1/4 이하로 제한해 pre-grasp 아래에서 회전이 시작되지 않도록 합니다.
상승 경로는 위쪽으로 움직이며, 축 연장 대안에서는 XY도 함께 변합니다. 선택한 경로와
실제 이송 시작 Z를 로그에 출력합니다.
`upright/home`의 명시적 설정에서는 기존 상승 대칭 검사도 유지합니다.
카메라 하향 제한과 IK·J7 조건은 동일합니다. 상승 경로의 중간 자세도 병진 20mm·회전 5°
중 더 촘촘한 간격으로 검사합니다 (`robot.rise_ik_step_mm`, `rise_ik_step_deg`).
중간 IK/J7 검사 실패 시 선정 단계에서는 다른 대칭 조합·후보를 검토하고,
파지점에서의 계획 실패 시에는 닫힘·상승 명령을 보내지 않습니다.
자동 실행은 `pick_plan.py`에서 **접근 전에** 후보의 접근→복귀→상승→이송 전체를 계획합니다.
`robot.transfer_joint_speed_screen_deg_s`가 지정되어 있으면 같은 IK 표본 검사와
관절 속도 예산을 스캔→pre-grasp→grasp 접근에도 적용합니다. 기존 20mm·5° 간격을
재사용하며, 문제 있는 구간의 명령 상한만 낮춥니다. 심한 관절 변화나 J7 범위 이탈은
접근 전에 후보를 기각합니다. 접근 경로는 같은 후보의 상승 대안마다 반복 검사하지 않습니다.
시작 관절은 정지된 제어기 기준값이며, 중간 표본은 독립 IK 해입니다. 엔코더 실측이나
제어기 내부의 연속 IK 분기를 검증한 것으로 해석하지 않습니다. 손목 예측 범위에는
접근 표본도 포함하며 `approach_execution.joint_rate_screen`에 계산 근거를 저장합니다.
`transfer_plan.py`는 복귀 경로 대안을 생성·검사하고 `motion.py`는 확정된 명령을 실행합니다.
바닥 제한으로 파지점을 수정할 경우 수정된 좌표를 기준으로 계획합니다.
좌표·속도·가속도·반경은 불변 `MotionCommand` 목록으로 구성하고, 전체 명령열을
컨트롤러의 비구동 검사 `only_check_type=1 → 3 → … → 2`로 확인합니다
(FW 1.11.100 이상, Mode 0). 통과한 `PickPlan`의 접근 명령을 그대로 실행합니다.
같은 파지의 복귀 대안이 모두 불가능하면 반대 파지 대칭·다음 score 후보를 검사합니다.
각 단계에서 통과한 동일 명령을 `only_check_type=0`으로 실행하며, 전역 검사 모드를 변경하지 않습니다.
`robot.transfer_joint_speed_screen_deg_s: 144`는 접근·복귀·상승·이송의 IK 표본에서
`|관절각 차이| / TCP 이동거리 × 해당 구간의 도달 가능한 속도 상한`을 계산하는 계획 예산입니다.
정지 출발/도착이 확실한 구간에는 `v² ≤ 2a × 정지점까지의 거리`를 적용합니다.
각 IK 표본 사이에서는 그 구간의 속도 상한을 사용하며, 연결 경유점의 속도를 0으로 가정하지 않습니다.
양끝이 정지인 독립 명령의 도달 불가능한 최고속도는 `√(aL)`로 제한하되 가속도는 유지합니다.
최고속도에 도달할 수 없는 구간까지 최고속도로 평가해 가속도를 과도하게 낮추던 문제를 줄입니다.
각 직선 구간에 독립적으로 예산을 적용합니다. 필요한 구간만 속도와 가속도를 각각
비율·비율²로 낮추고, 좌표·반경을 유지한 전체 명령열을 연결부까지 native 검사합니다.
인접 구간의 최대 추정값을 더해 다시 감속하지 않습니다. 구간별 최대값의 합은 실제
연결부 속도의 재현이 아니며, 이전 구현에서는 상승 구간이 앞뒤에서 거듭 감속됐습니다.
기존 IK 표본을 재사용하므로 추가 장비 조회는 없습니다. 결과는 motion.json의
`joint_rate_screen`에 남습니다. 이 계산은 컨트롤러의 실제 블렌딩 곡선·관절해를 재현하지
않으며 관절 가속도/jerk 검증도 아닙니다. C24 방지를 보증하는 값으로 해석하지 마세요.
2026-12-02 저장 실행에서는 native 감속 검사 통과 뒤에도 상승 Z149mm에서 Joint2
C24(306.607°/s)가 발생했습니다. Cartesian 연결은 유지하며 이 계획 검사를 보완했습니다.
사전 검사만 속도 초과(`code=1, only_check_result=24`)로 기각되면 **기각된 연결 구간만**
속도 상한을 원본 명령의 80% → 60% → 50%, 가속도 상한을 각각 64% → 36% → 25%로 낮춥니다.
0 이상 반경으로 연결된 명령은 함께 조정하고, 정확 정지점(`radius < 0`) 너머의 구간에는
그 감속을 적용하지 않습니다. 현재 Cartesian 연결 기본값에서는 접근과
복귀→상승→이송이 별도 연결 구간입니다.
조정 후에는 **전체 명령열을 처음부터** 다시 검사합니다. 가상 경유점부터 부분 검사하지 않습니다.
각 연결 구간에 최대 세 번 감속하므로 검사는 최대 `1 + 3 × 연결 구간 수`회입니다.
매 검사 전 실제 로봇의 정지·오류 없음·시작 자세 유지를 확인하고,
목표 좌표와 블렌딩 반경은 유지합니다. 실제 구간별 명령 속도를 로그에 표시합니다.
이는 명령 상한 조정이며, 컨트롤러 내부 jerk와
실제 궤적의 정확한 시간 스케일링을 보장하지 않습니다.
속도 외 오류에는 감속 반복을 하지 않습니다. C21(기구학 경로 불가)은 다른 경로를
찾아야 하는 결과입니다. 사전 검사에서만 발생한 C21/22/23/24와 정상 실제 로봇 상태가
확인되면 다른 대안을 검사합니다. 알 수 없는 검사 결과·통신 오류·실제 컨트롤러 오류는
계획 탈락으로 숨기지 않습니다. 접근과 이송 중에도 실측 J7 범위를 확인합니다.
초기 전체 검사의 상승 관절값은 가상 계획 상태이므로, 실제 도착 후의 검사 결과와
다를 수 있습니다. 원본 명령 상한과 검사된 명령을 각각 불변 목록으로 보존합니다.
실제 파지점에서 정지한 뒤 복귀·상승·이송을 새로 계획할 때, 그리고 상승 도착 후
미전송 조인트 구간을 확정할 때에는 **원본 상한**을 기준으로 다시 검사합니다.
원본 120°/s가 초기 검사에서 96°/s로 낮아졌더라도, 실제 상승 정지점에서는
120 → 96 → 72 → 60°/s 순으로 최대 네 번 검사합니다. 96°/s에 감속을 중첩하지 않습니다.
실행하는 것은 새로 통과한 명령뿐이며, 실행 중 설정이 바뀌어도 보관한 원본 상한을 넘기지 않습니다.
연속 블렌딩 모드에서는 중간 정지와 이 재계획을 생략하고 통과한 연결 명령열을 그대로 실행합니다.
`이송 계획` 로그에는 감속 시 실제 적용 속도·가속도를 출력합니다.
최저 한도에서도 실패하거나 속도 이외의 오류이면 이송하지 않습니다.
실행 전 시작 자세가 유지되는지 확인하며, 실제 조인트 명령 전송 후에는 재계획·재시도하지 않습니다.
추가 IK 질의 시간은 선정·상승 계획에 포함됩니다. 거부 시 복귀점/상승점/중간 경로와
IK 실패 또는 J7 제한 초과를 구분해 출력합니다.
IK 실패에는 SDK 원래 반환 코드와 검사한 TCP 목표(mm/rad)도 남깁니다.
상승 계획 실패의 전체 사유와 파지·복귀 목표는 `output.save_cycles: true`일 때
`cycleNNN_attemptNN_planning_failure.json`에도 저장하며 콘솔 실행 기록에 함께 남깁니다.
실패 이유를 기억하거나 터미널의 긴 메시지를 복사하지 않아도 이후 진단할 수 있습니다.
`get_inverse_kinematics()`의 API 반환값 10(`RET_IS_INVALID`)은 유효한 IK 결과를
얻지 못한 후보로 처리합니다. 실제 로봇의 정지·오류 없음·빈 큐를 재확인한 뒤
다른 높이·자세를 검사하며, 모든 경로가 불가하면 다른 파지 후보를 선정합니다.
API 반환값 1(`HAS_ERROR`)이나 통신·파라미터·관절 데이터 오류는 중단합니다.
이는 비구동 모션 검사의 `code=1, only_check_result=21`과 별개의 반환 규약입니다.
FW 2.7.1의 독립 IK 질의에는 이전 표본 관절해를 시드로 전달할 수 없어, 홈에서의
후보 검사와 실제 파지점에서의 검사 결과가 달라질 수 있습니다. 독립 IK 실패가
반드시 물리적 도달 불가를 뜻하지는 않지만, 이를 무시하고 실행하지는 않습니다.
실제 파지점에서는 선택된 복귀 경로를 먼저 재검사하고 필요하면 나머지 대안도 찾습니다.
순수 계획 기각(`PlanRejected`)으로 대안이 모두 소진되었고 아직 그리퍼를 닫지 않았다면,
실측 파지점→pre-grasp→캡처 당시 스캔 TCP의 역방향 Cartesian 복귀를 새로 검사합니다.
정상·정지·빈 큐·시작 위치·J7 조건과 복귀 경로 검사를 통과한 경우에만 복귀합니다.
이 결과는 파지 실패가 아닌 `replan`으로 기록하고 해당 지점을 제외한 새 프레임에서 계속합니다.
실제 충돌/C31·통신/카메라 오류·사용자 정지에는 이 자동 복귀를 적용하지 않으며,
복귀 경로 자체가 불가하면 정지합니다. 보호 오류를 자동 해제하거나 검사 실패를 무시하지 않습니다.
자동 모드에서 후보가 소진되면 스캔 위치에서 `retry.no_candidate_wait_s`(2초) 대기 후
지점 제외 목록을 비우고 새 프레임으로 재스캔합니다. 즉시 재선정 시에는 제외를 유지하되,
한 차례 재추론까지 모두 소진한 뒤에는 장면 변경을 다시 평가합니다.
검사된 역방향 복귀나 추론만 반복한 경우에는 중복 홈 이동을 보내지 않습니다.
수동 확인 모드와 드라이런은 기존 사용자 재개 입력을 유지합니다.
이를 줄이기 위해 `selection.j7_selection_margin_deg: 10`으로 접근 전 후보 선정에는
실행 한계 `[-89,90]°`보다 안쪽인 `[-79,80]°`를 사용합니다. pre-grasp·grasp·상승
경유점과 상승 내부 IK 표본에 모두 적용하며, 통과하지 못하면 이동 전에 다른 파지
대칭 또는 다음 score 후보를 검토합니다. 이 10°는 관절해 오차를 보장하는 값이 아닌
계획 여유입니다. 실제 파지점에서는 **실측 J7과 복귀·상승 IK**를 실제 한계
`[-89,90]°`로 검사합니다. 2026-12-02 실행의 실측80.52°처럼 여유를 소비했어도 실제
한계 안이면 복귀 경로를 검사하며, 여유 부족만으로 즉시 재선정하지 않습니다.
실측 자세에서 복귀 경로 IK/관절 속도/native 검사를 모두 통과한 뒤에만 닫습니다.
실측이 실제 한계 `[-89,90]°`를 넘었거나 로봇/통신 오류가 있으면 복귀하지 않고 중단합니다.
접근 전 후보 선정과 실측 도착 후 판단을 구분하며 릴리즈 관절 목표와 실행 중 J7 감시는
`[-89,90]°`를 유지합니다. 여유가 0이거나 설정을 생략한 기존 파일은 이전 범위를 사용합니다.
`손목 예측`에 선정 당시 IK의 예상 J7 범위와 여유를 출력하며, 상승 계획 실패
시에도 이 예상 범위를 함께 남깁니다. 실제 로봇이 따라갈 연속 관절 경로를 뜻하지는 않습니다.
이는 직선 병진·최단 회전 경로의 표본 검사이며, 컨트롤러 블렌딩·관절해 연속성·특이점·충돌을
보장하는 경로 계획은 아닙니다. 상승 중 오류에는 실제 TCP·관절각·상승 목표와 error/warn을
분리해 출력합니다. C24에는 `get_c24_error_info()`의 컨트롤러 원본 servo ID와
관절 속도(°/s)를 정지 명령 전에 조회합니다. 진단 조회 실패가 원래 오류를 가리지는 않습니다.
검사 전용 C24 기각에는 이 API가 이전 실제 오류를 반환할 수 있으므로 사용하지 않으며,
대신 실제 시작 관절·목표 관절·검사 기준 속도·가속도를 남깁니다.
릴리즈에서는
정지·큐 비움·관절 목표 오차 0.5° 이하를 확인한 뒤 개방합니다. 명령 거부 시
다른 경로로 재시도하지 않고 큐를 정지합니다.
컨트롤러 검사는 자체 충돌·관절/Cartesian 제한·속도 초과 검사를 제공하지만,
외부 박스·파지 물체·블렌딩 경로 전체를 인증하는 검사는 아닙니다.
구조는 [MoveIt Task Constructor 논문](https://noah.nrw/ubbihs/download/pdf/5137431)의
단계별 조작 계획과 [Fallbacks](https://moveit.picknik.ai/main/doc/concepts/moveit_task_constructor/parallel_containers.html)
원리를 따릅니다. 여기서는 이미 쓰는 xArm 명령 생성기·검사기를 이용해 유한한 경로 집합을
탐색합니다. MoveIt/OMPL을 통합한 전역 장애물 회피 계획이나 완전성 보장은 아닙니다.
[사전 검사 API](https://github.com/xArm-Developer/xArm-Python-SDK/blob/master/xarm/wrapper/xarm_api.py)는
실제 혼합 블렌딩 전체의 동역학을 보증하지 않습니다.
[공식 SDK 이슈 답변(2023-03-22)](https://github.com/xArm-Developer/xArm-Python-SDK/issues/63#issuecomment-1478833694)은
IK의 비결정성 때문에 선형→조인트 블렌딩을 지원하지 않는다고 설명합니다.
오래된 혼합 블렌딩 예제만으로 현재 장비에서의 안정성을 판단하지 않습니다.
[UFACTORY C24 안내](https://help.ufactory.cc/en/articles/4712781-guide-user-to-solve-the-error-c24-speed-exceeds-limit)는
속도 감소를 권장하지만 특이 경로도 가능한 원인이므로, 감속만으로 해결된다고 가정하지 않습니다.

IK 검사를 사용하는 실제 실행에서는 파지 두 방향을 비교하며,
`upright/home`에서는 상승 두 방향까지 최대 네 조합을 비교합니다.
현재 실측 관절 → pre-grasp → grasp → pre-grasp → 상승 → 티칭된
릴리즈 관절 경로에서, 각 구간의 최대 관절 변화량을 합산하고 동률이면 전체 관절
이동량 합계를 비교합니다. 각도 차를 ±180°로 감아 케이블 회전을 축소 계산하지 않습니다.
카메라 하향 한도와 J7 범위를 통과한 조합만 비교하고, 비용이 같으면 카메라 상향을
우선합니다. 제약 때문에 두 대칭 중 하나만 가능하면 회전량이 줄지 않을 수 있습니다.
이는 종점 IK 기반 비용 추정이며 전체 경로 충돌 검사나 실제 최단시간 보장은 아닙니다.
드라이런·후보 IK 검사 비활성 시에는 관절 비용 최적화를 하지 않고 설정된 상승 기본 방향을 우선합니다.
실제 파지점에서의 상승 계획 검사는 후보 IK 설정과 관계없이 수행합니다.
사이클 상세에 선택한 상승 방향과 TCP 회전각을 표시하며, `--verbose`에서는
파지·상승 sign, 가능한 조합 수와 관절 이동 비용도 볼 수 있습니다.

파지점과 릴리즈 관절 목표의 연속 도착 확인 시간은 각각
`robot.approach_confirm_s`, `drop.arrival_confirm_s`(기본 설정 모두 0.05초)입니다.
세 확인 시간은 0.04~1초 범위이며 조건이 깨지면 연속 확인을 처음부터 다시 합니다.
설정이 없는 기존 파일은 0.2초를 유지합니다. 이 시간은 실제 이동이 끝난 뒤의
추가 확인 시간이며, 정지·빈 큐·목표 도착 조건을 생략하지 않습니다.
연속 모드 택타임에는 `복귀·상승·이송` 합산 구간과 릴리즈 도착 확인 시간을 표시합니다.
중간 정지 시점이 없으므로 상승·이송 시간을 명령 전송 시각으로 임의 분리하지 않습니다.
현재 속도 상한은 이동 1000, 접근 200, 첫 복귀 150, 상승 1000 mm/s, 홈·이송 180°/s입니다.
`upright/home`에서 회전량/이동거리 기반 속도 산정 기준은 300°/s이며,
이동·최종 접근·첫 복귀·상승 가속도 상한은 각각2160·600·300·1800mm/s²입니다.
홈·이송 조인트 가속도는 각각450·420°/s²입니다. 이 값은 명령 상한이며,
컨트롤러 사전 검사 결과에 따라 앞서 설명한 감속이 적용됩니다.
홈 속도는 SDK 1.18.4의 조인트 명령 상한 180°/s를 이미 사용하므로 가속도만 올렸습니다.
바닥 제한은 먼저 적용한 뒤 보정된 목표의 IK와 전체 경로를 검사합니다.
복귀 도착·정지 확인과 C31 보호 정지는 속도 상한과 별도로 유지합니다.
`상승 계획`에는 감속 여부와 관계없이 각 명령의 속도·가속도 상한을 표시합니다.
조인트 이송은 상승 도착 후 재검사에서 추가 감속될 수 있습니다.
실제 도달 속도와 택타임은 경로·부하에 따라 달라집니다.

최종 접근의 200 mm/s·600 mm/s²와 pre-grasp 연결 반경 10mm는 접근 중 접촉 충격을
줄이기 위한 비교값입니다. 기존 100mm 접근 구간의 파지 목표와 삽입량은 유지합니다.
최적값이나 C31 해결이 검증된 값은 아닙니다. 연결된 홈→pre→grasp는 같은 감속 단계로
사전 검사되므로, 홈→pre의 설정 상한이 같아도 실제 수락 상한과 소요시간은 달라질 수 있습니다.
상승 중 걸림·잡힌 물체 하중 문제는 이 접근 변경의 해결 범위에 포함되지 않습니다.

그리퍼 닫힘은 이동 시작을 확인한 뒤 최대 10초 동안 정착을 기다립니다.
천천히 닫히는 것 자체는 실패가 아니며, 물체 접촉으로 멈췄을 때의 유지 전류도 허용합니다.
이 대기 중에도 카메라·사용자 정지 요청과 로봇 정지 상태·오류를 검사합니다.
닫힘 명령 실패·방향 이상·정착 실패는 빈 파지 판정과 구분하여 `grip_check.enabled: false`여도
상승하지 않습니다. 로봇 오류는 발생한 단계에서 출력하고 자동 해제하거나 다시 움직이지 않습니다.
특히 [C31](https://docs.supportarticle.ufactory.cc/support_articles/software/how-to-solve-c31-error.html)은
관절 전류 기반 충돌 감지이며 그리퍼 대기 시간 초과가 아닙니다. 닫힘 중 또는 최초 상승 때
다른 물체에 걸렸다면 그 원인을 제거해야 하며, 대기 시간을 늘리는 것으로 해결되지 않습니다.
2026-12-01 사용자가 제공하고 측정 시작점을 재확인한 현재 강성 핑거 치수는 로봇 플랜지 장착면→팁 끝 약 197mm,
핑거 길이 80mm × 너비 25mm × 금속 두께 6mm, 안쪽 고무 두께 1mm입니다.
`robot.tcp_offset_mm_deg: [0, 0, 197, 0, 0, 0]`를 연결 시 정지·빈 큐 상태에서 적용하고,
컨트롤러 판독값을 확인한 뒤 내부 좌표 변환을 갱신합니다. 적용·확인 실패 시 이동하지 않습니다.
연결 중 오류·경고를 자동 해제하지 않으며, SDK의 첫 보고를 기다린 뒤 TCP offset을 읽습니다.
남아 있는 C31은 별도 `python run.py --recover-c31` 명령으로 복구합니다. 걸림·눌림 등
원인 해소와 작업 공간 확보를 현장에서 확인한 뒤 `해제`를 입력해야 합니다. 이 명령은
카메라·검출기·그리퍼를 초기화하지 않고, 정지·빈 큐 상태의 C31만 한 번 해제합니다.
해제 후 오류 0·STOP 상태를 0.5초 확인하고 종료합니다. 다른 오류, 해제 실패 또는 C31
재발에는 재시도하지 않습니다. C31이 이미 없으면 해제 명령을 보내지 않습니다.
기존 관절 오류가 있으면 TCP 설정 전에 중단합니다. 설정 직후 오류가 발생해 명령이 거부되면
반환 코드와 새로 조회한 컨트롤러·서보 상세를 함께 출력합니다. C12/S34는 각각 2번 관절
서보 오류/모터 과부하이며, TCP 설정값 형식이나 IK 실패를 뜻하지 않습니다.
이 키가 없는 기존 설정은 Studio의 TCP offset을 그대로 읽습니다.
프로그램은 `save_conf()`로 컨트롤러의 전체 설정을 저장하지 않고, 실행마다 이 TCP 값을 확인합니다.
충돌 감도는 사용자 요청에 따라 `robot.collision_sensitivity: 1`로 지정했습니다.
연결 시 TCP 설정 다음에 정지·빈 큐를 확인하고 감도를 적용하며, 제어기 보고값이1인지
확인한 뒤에만 시작합니다. 터미널에는 `충돌 감도  요청 1 · 이전 3 → 보고 1 · 적용 확인 완료`가
표시됩니다(이미1이면 이전1). 기존 GUI 서버는 종료 후 `python run.py --gui`로 다시 실행해야
새 설정을 읽습니다. 키가 없으면 기존 Studio 설정을 유지합니다.
SDK1.18.4의 상위 감도 setter는 `set_state(0)`을 호출하므로, 같은 설정 패킷만 보내고
보고값을 확인합니다. 오류 해제·활성화·전체 설정 영구 저장을 추가하지 않습니다.
감도1은 충돌 감지를 유지하면서 덜 민감하게 하는 값이며 접촉을 제거하는 기능은 아닙니다.
[제조사 설명](https://docs.ufactory.cc/user_manual/ufactoryStudio/7.settings.html)은
일반적으로3미만을 권장하지 않습니다. 이번 변경의 C31 감소 효과는 아직 실물 확인되지 않았습니다.

Rerun도 같은 TCP 설정을 사용합니다. `gripper.tip_length_mm: 80`, `finger_width_mm: 25`,
`finger_thickness_mm: 6`, `pad_thickness_mm: 1`은 시각화, 바닥 제한의 핑거 외곽 검사,
`efg/execution_geometry.py`의 최종 접근 검사와 오프라인 재생에서 함께 사용합니다.
검출기의 내부 검사와 별개로, 추가 삽입·실제 개방 여유·바닥 제한을 적용한 TCP에서
실물 핑거가 지나는 직선 pre→grasp 구간을 검사합니다. ROI 밖 박스 벽도 포함한
전체 관측 점군을 사용하며, 핑거 사이의 물체 공간을 충돌체로 채우지 않습니다.

`execution_collision`은 모든 검출 방법에 동일하게 적용합니다. 기본 `insertion_policy: report`는
관측 간섭을 기록하되 이 결과로 후보를 기각하거나 TCP 목표를 후퇴시키지 않습니다.
간섭이 있으면 `clear: false`를 그대로 남기고 `enforced: false`, `backoff_m: 0`으로 기록합니다.
콘솔에도 `점군 진단`으로 표시하며, 후보 채택을 무충돌 판정으로 표시하지 않습니다.
이 정책은 기존 파지 목표를 보존하기 위한 변경이며 실제 충돌 후보도 통과할 수 있습니다.
실제 충돌·C31 해결 또는 과거 동작의 완전 복원을 뜻하지 않습니다.

명시적으로 선택한 `reject`는 간섭 후보를 기각합니다.
`trim`은 간섭이 있는 후보만 접근축 반대로 후퇴시키며,
`max(적용된 검출 depth, floor_limit.min_insertion_m)`을 남기지 못하면 기각합니다.
바닥 제한에도 같은 depth 보존 규칙을 적용합니다. 원본 배열의 depth를 유지하는 것만으로는
충분하지 않으므로 실제 목표가 예측된 팁보다 후퇴하는 것도 금지합니다. 변경된 목표는
바닥·점군·IK·컨트롤러 검사를 다시 받습니다. 검출 score는 바꾸지 않습니다.
간섭 기록은 손가락 체적 내부의 voxel과 추가 여유에만 걸리는 voxel을 구분합니다.
`reject`/`trim`은 두 종류 모두 기존 기각 기준을 적용하며, `report`는 두 수치를 기록만 합니다.
잘못된 입력·좌표나 검출 depth보다 얕아진 목표에 대한 기존 오류 처리는 유지합니다.
3mm voxel, 3mm 추가 여유, 지지점/간섭점 하한 3개는 관측 점군 판정 설정이며
절대 센서 오차나 실제 충돌률의 보증값이 아닙니다. 저장 장면 재생과 단위 검사만으로
실제 파지 성공이나 충돌 감소를 입증하지 않습니다.

이 검사는 고정 자세의 직선 접근만 다루므로 `reject`/`trim` 정책은
`pregrasp_blend_radius_mm: 0`을 요구합니다. `report`는 양수 연결 반경도 허용하지만,
명목상 직선 pre→grasp만 계산하며 실제 연결 곡선은 검사하지 않습니다.
이를 `configured_pregrasp_blend_radius_mm`, `blended_entry_modeled: false`로 기록합니다.
설정 반경은 실제 명령의 반경과 다를 수 있습니다(짧은 구간은 명령 생성 시 축소).
scan→pre 이동, 그리퍼 하우징·카메라·팔, 닫힘, 잡은 물체와 상승·이송, 가려진 공간은
이 검사 범위에 포함되지 않습니다. 관절/자기충돌 preflight 및 C31 보호 정지는 그대로 유지합니다.
`*_execution_geometry.json`에 기각 사유와 최종 TCP·pre·간섭 검사/후퇴량을 남깁니다.
입력까지 재현하려면 `output.save_cycles=true`를 사용합니다(저울 실험 설정은 이미 필수).

현재 `configs/base.yaml`은 기존 통합 실행의 최종 설정을 한 파일로 병합한 것입니다.
접근 연결10mm, 첫 후퇴 연결 최대10mm, 분리된 후퇴의 명목 상한150mm/s·600mm/s²,
홈→pre 명목 가속도2160mm/s², 상승 뒤 조인트 가속도420°/s², 폭 명령 선행을 사용합니다.
실제 연결 명령에는 아래의 공통 상한을 적용하므로 설정값과 전송값은 다를 수 있습니다.
저울 측정 병행과 지속 UNDER_ZERO 자동 영점도 유지합니다. 삽입50mm·NMS·보정은 같습니다.
별도 P3/benchmark/scale_pilot/검증용 YAML은 정리했고 원본은
`outputs/base_config_merge_20261202_164259/before.tar.gz`에 보관했습니다.
과거의 설정 변경 순서와 실물 결과는 `SESSION_HANDOFF_20261201.txt`에 남아 있습니다.

2026-12-03에는 사용자가 좌우 교환한 박스에서 스캔 자세·ROI·실제 놓을 자세를
`record_bin_layout.py`로 다시 기록했습니다. 기록은
`outputs/bin_layout_20261203_113911_745894/`에 있습니다. 현재 놓는 TCP는
기록한 Z314.660mm이고 `drop.height_offset_mm: 0`으로 중복 상승을 방지합니다.
추가 삽입50mm·검출 depth·NMS·캘리브레이션·속도·저울 선택사항은 유지했습니다.
이 등록과 저장 영상의 계산은 실로봇 C31/C24 해결을 뜻하지 않습니다.

`drop.height_offset_mm: 100`을 명시하면 초기 홈 정지 후 제어기의 FK로 얻은 기준
`drop.joints_deg`의 TCP에서 base Z만100mm 올리라는 요청입니다. 실측 TCP/FK 일치와
새 목표의 IK/FK 왕복을 확인한 뒤 기존 이송 계획기로 넘깁니다. 낮은 원래 목표로
자동 대체하지 않습니다. 해석 결과는 manifest의 `config.drop.height_resolution`에
기록하며, 기존 자세의 `payload_check`와는 함께 사용하지 않습니다.
2026-12-02 실행 `20261202_144902_foundgrasp`에서 높이 변경 후1회 이송을 완료했고,
제어기 기준 릴리즈 Z는243.510→343.510mm였습니다. 전체 경로 안전의 증명은 아닙니다.

실행 명령은 `python run.py`로 통일했습니다. 공통 `efg.experiment_runner`를 통해
`base.yaml`의 `_console` 종료 한도(현재 최대10회)를 적용하고 설정·실행 이벤트를
`outputs/runs/<시각>/`에 저장합니다. 로봇 오류는 중단하며, 선택사항인 저울의 판정 보류는
실행을 막지 않습니다. `--confirm`, `--set`, `--grasp-detector`도 그대로 지원합니다.
`--dry-run`은 로봇·그리퍼 없이 검출·선정1회 후 종료합니다.
조인트 대안에서는 상승 끝 정지와 실측 시작 재검사를
유지하며, Cartesian 대안에서는 사전 검사한 연결 명령과 릴리즈 도착 확인을 사용합니다.
같은 파지/삽입을 유지한 감속 후에도 초기 후퇴 C31이 재발했고, 이전 실행에서 사용자가
걸림·눌림을 관찰했습니다. 접촉 주체는 핑거/잡힌 물체 중 구분되지 않았습니다.
선행 폭 조절이나 경로 계산 단축으로 이 문제가 해결됐다고 판단하지 않습니다.
`metadata.transfer_plan`/`transfer_execution`에 수락된 상한·전송 명령·오류를 기록합니다.
C31의 `fault_snapshot`은 중단 후 조회값이며 충돌 순간의 계측이 아닙니다.
`save_cycles: true`이면 CLI/runner 모두 `cycleNNN_attemptNN_motion.json`에도
접근·닫힘·이송 기록을 저장합니다. 이동 중에는 메모리에 모으고 실행 함수가 반환하거나
예외로 종료될 때 파일에 씁니다. 접근·닫힘의 오류 원문과 가능한 제어기 상세를 보존하며,
진단 조회 실패가 원래 오류를 덮어쓰지 않습니다. 강제 프로세스 종료 시 저장은 보장하지 않습니다.
`transfer_plan.rejected_routes`는 그 준비 단계에서 기각한 경로 사유이며 실제 충돌 라벨이 아닙니다.

`controller_evidence`에는 기존 SDK 보고의 관절각·TCP·상태·오류·대기 명령 수와
명령 검사/전송 및 닫힘 시각을 저장합니다. 실행 중 메모리에는 최근 4096개 보고와
1024개 이벤트만 유지합니다. 성공 기록은 보고를 최대 256개로 줄이며, 오류 기록은
남아 있는 보고를 모두 저장합니다. `last_controller_evidence.json`에는 종료 시점의
기록도 남겨 실행 함수 진입 전 실패를 보존합니다. 이동 중 새 조회·대기·파일 쓰기는
추가하지 않습니다. 연결할 때만 근사해 옵션과 토크/전류 보고 모드를 읽기 전용으로 조회합니다.
관절 속도/effort 캐시는 같은 시각의 값이 아닐 수 있고, 보고 간 차분은 구간 평균이므로
순간 C24 속도나 외력을 계측한 것으로 해석하지 않습니다.
`close_execution`에는 이미 읽던 그리퍼 위치·전류·상태를 최대 256개 보존합니다.
그리퍼 전류는 로봇 외력이 아니며 닫힘 정착도 파지 성공 판정은 아닙니다.
`transfer_plan.joint_rate_screen`의 각 구간 `path_samples`는 기존 IK 조회의 전체 표본을
재사용하고, `escape_scene_check`는 새 축 연장 대안의 관측 검사 결과와 한계를 기록합니다.

`metadata.approach_execution.submitted_commands`에 접근 명령별 전송 시각(접근 시작 대비),
명령 상한과 반환값을 남기며, `width.early_lead_s`는 폭 확인을 시작하기 전 선행 시간입니다.
이 시각은 실제 모션 시작·종료나 pre-grasp에서의 정지 시간을 뜻하지 않습니다.
저장된 목표5개에서 후보99개씩의 순서·명령이 수정 전후 동일함을 확인했습니다.
첫 후보가 통과할 경우 후보 생성 계산만 약49~52ms→0.6~0.7ms로 감소했습니다.
이는 동일한 가상 스캔 방향을 쓴 오프라인 비교이며 실제 IK 선택·택타임·MPPH 검증은 아닙니다.
조사·비교 자료는 `outputs/grasp_execution_survey_20261202/`와
`outputs/p3_execution_schedule_20261202/`에 있습니다. 실제 끊김과 C31 개선은 미확인입니다.
2026-12-03 C24는 첫 복귀 목표10mm 전(J1,399.647°/s), 이후 약2.7mm 뒤
(J2,567.819°/s)에서 발생했습니다. 두 번째는 native `radius=0` 적용 후이므로,
원호만 제거한 수정으로는 해결되지 않았습니다. 두 사례 모두 느린 후퇴와 빠른 상승의
명령 전환 부근이며, 제어기 내부 궤적·순간 과속의 원인은 아직 확정할 수 없습니다.
현재 `approach_axis`에서 같은 직선·같은 자세인 후퇴와 상승은 **한 명령으로 합칩니다**.
pre-grasp는 기하 기준으로 유지하고 실제 명령은 파지점에서 기존 이송 높이까지 바로 보냅니다.
기존 상승 속도 상한과 두 구간 중 낮은 가속도 상한을 사용하며, 합쳐진 명령 전체에
IK 표본·관절 속도·native 검사를 다시 적용합니다. 첫100mm 전체를150mm/s로 제한하던
속도 조건은 제거되므로, 처음의 가속도 제한은 유지해도 기존 접촉 속도가 보장되지는 않습니다.
첫 상승은 정지 출발이므로 `v ≤ √(2aL)`로 도달 가능한 속도를 먼저 제한하고 관절 속도를
검사합니다. 예를 들어250mm·300mm/s²라면 약387mm/s이며, 도달 불가능한1000mm/s를
기준으로 가속도까지 과도하게 줄이는 것을 피합니다. 원래 설정 상한은 보존하고 이후 구간에는
이 정지 출발 가정을 적용하지 않습니다. 제어기 내부 궤적이나 실측 속도를 보증하는 식은 아닙니다.
2026-12-07 이후에는 각 표본 구간의 출발 가속·도착 감속도 반영합니다. 같은 날26회 이송 완료
기록에서 촬영→놓기 평균9.4초, 접근 평균2.6초를 확인했습니다. 파지 직전200mm/s·600mm/s²는
유지하고, 파지 후 상승 가속도는300→600mm/s²로 변경했습니다. 상승 속도 상한1000mm/s,
관절속도 예산144°/s, native 사전 검사와 실제 오류 감시는 유지합니다. 저장 경로의 가감속
모델에서는 접근 약0.49초·단일 상승 약0.59초의 평균 단축 여지가 있었지만, 같은 native 감속
비율을 가정한 계산이며 실제 단축이나 변경 후 안정성을 검증한 값은 아닙니다.
설정의 `first_retreat_blend_radius_mm: 0`에 따른 명시 정지(native `-1`)와 실제 자세 보정은
별도 명령으로 유지합니다. 상공에서 정지 후 조인트 이송하는 대안도 정지·실측 재검사를 유지합니다.
2026-12-03 단일 상승 변경 당시에는 삽입·NMS·캘리브레이션·상승 높이·릴리즈 위치·base.yaml 설정을 바꾸지 않았습니다.
저장 경로 재구성과 필요한 코드 검사는 통과했으나, 실제 C24/C31 재발 방지와 속도 개선은
미검증입니다. 근거와 변경 전 파일은 `outputs/c24_20261203_120254/`에 보존했습니다.

이후13:37 실행은 이송10회 완료·실제 C24/C31 기록0회였지만, 후속 이송에 명령한
82mm/s와 TCP 보고 차분 약310mm/s가 일치하지 않았습니다. 실제 제어기의 연결 정책은
확정하지 않았으며, 구간별 서로 다른 속도를 실제 구간 상한으로 간주하지 않습니다.
현재 연결된 Cartesian 명령에는 검사에서 허용된 **공통 최소 속도·가속도**를 적용한 뒤
native 검사를 수행하고, 반환된 명령 그대로 실행합니다. 음수 반경의 정지와 관절 명령은
Cartesian 공통화 경계입니다. 관절의 deg/s와 Cartesian의 mm/s는 비교하지 않습니다.
연결된 상태로 준비된 명령의 상한이 서로 다르면 전송 전에 기각합니다.
다만 접근은 먼 이동과 접촉 구간의 설정 상한이 다르면 기존 pre-grasp에 정확 정지를
지정해 두 속도를 분리합니다. 전체를 낮은 접근 속도로 묶지 않습니다. 두 명령은 그리퍼 폭
확인 후 별도 호스트 도착 대기 없이 큐에 넣으며, 파지점 도착·정지 확인은 유지합니다.
같은 속도·가속도인 경우에는 설정된 연결 반경을 사용할 수 있습니다.
설정 상한은 이동1000/2160, 접촉200/600(mm/s, mm/s²) 그대로이며 native 검사는 각
정지 구간을 따로 감속합니다. 따라서 과거 첫 구간의 검사 기각 때문에 함께 감속됐던
최종160/384가 항상 유지되는 것은 아닙니다. 실제 전송값은 접근 로그에 표시됩니다.
이전 명령의 속도가 적용되더라도 후속 구간의 검사 상한을 넘지 않도록 명령을 일치시키는
수정이며, 실제 제어기의 순간 속도·가속도나 충돌 회피를 보증하지 않습니다.

다만 뒤쪽 Cartesian 구간의 낮은 상한 때문에 첫 상승까지 감속되는 경우와,
상승 구간의 낮은 속도·가속도 때문에 마지막 이송 상한까지 낮아지는 경우에는,
native 검사에 통과한 연속 경로와 **같은 상승점에서 정지한 뒤 관절 이송하는 대안 하나**를
비교합니다. 대안도 기존 IK·관절 속도·native 검사를 거치며, 통과한 명령의 이동 거리와
속도·가속도로 계산한 시간이 짧은 쪽을 선택합니다. 상승 목표나 높이를 추가하지 않으며,
관절 이송을 선택하면 상공 도착 후 제어기 기준 관절값으로 다시 검사합니다. 단일 상승으로
합친 2명령 경로도 비교 대상이며, 상한 공통화로 감속되는 구간이 없으면 비교를 생략합니다.
대안이 검사에서 탈락하거나 더 느리면 통과한 연속 경로를 유지합니다.
시간 계산은 jerk·통신·재검사 지연과 제어기의
실제 IK 분기를 포함하지 않는 비교 모델이며, 실측 시간은 아닙니다. 선택 이유와 비교값은
모션 기록의 `phase_choice`에 남습니다.

실측 파지점에서 같은 첫 구간의 관절 속도 검사 실패가 명시적으로 확인된 경우에만
그 실패를 해당 계획 호출 안에서 재사용합니다. 시작 TCP·관절값·설정·첫 명령이 다른 경우,
다른 구간의 실패, 통신 오류 등은 이 재사용 대상이 아닙니다. 캐시를 쓰기 전에도 정지 요청과
실측 상태를 확인하며, 검사·재사용 횟수와 전체 기각 사유를 모션 기록에 보존합니다.

저울 안정 시간에는 호스트 수신 시각의 경계 오차를 위해 최대1ms이면서 지정 구간의0.1%
이하인 여유만 둡니다. 동일 무게 두 번이0.999970473초 간격으로 들어온 기존 기록을
1초 조건에서 누락하던 문제를 수정했습니다. 무게 변화·최소 표본·수신 간격·단위·상태 조건은
유지하며, 이 수정으로 과거 미확정 이송을 성공으로 바꾸지 않습니다.
관련 재생 결과와 수정 전 파일은 `outputs/connected_motion_fix_20261203/`에 보존했습니다.

14:52~15:01 기록에서 공통 상한 적용 뒤 평균 접근이2.27초→3.06/4.03초로 늘어난 것을
확인해 위 접근 분리를 적용했습니다. 특히 큰 회전이 있는 접근은4.72/5.18초였습니다.
3명령 이송 전체가120mm/s로 묶여6.99초 걸린 사례도 위 비교 범위에 포함했습니다.
이후15:20/15:22 실행에서 이송 완료5회의 평균 촬영→놓기 시간은9.09초, 접근2.01초,
상승·이송3.80초였습니다. 이 실행에는 실제 C31/C24가 없었으나 재발 방지 확정은 아닙니다.
근거와 수정 전 파일은 `outputs/visual_speed_fix_20261203/`, 최신 시간·오류 근거는
`outputs/ui_cli_refactor_20261203/latest_motion_review.json`에 있습니다.

Rerun은 위 후보 표시 규칙에 따라 최대50개와 실제 선택된 `TOP 1`을 보여줍니다.
선정 전에는 `Checking N candidates`로 안내하고, 재선정·중단 시 이전 표시를 지웁니다.
검출 파지선과 삽입이 적용된 TCP 외곽선을 혼용하지 않도록 별도 `Execution target`은
제거했습니다. 이전 라벨은 TCP에서115mm 뒤에 있었으며, 두 기록의 검출 선 끝과 실제
명령 목표도28.30/31.58mm 차이였습니다. 모든 후보와 강조 표시는 같은 스캔 카메라 좌표의
검출 선을 사용합니다. 영어 라벨·상태·로그를 유지하고 추가 로봇 검사를 수행하지 않습니다.
움직이는 그리퍼 메쉬는 제어기 캐시 TCP 보고값을 사용합니다.
명목 FK와 보고 TCP 차이는 약2~3mm로, 사용자가 관찰한 전체 실물 오차의 원인은 아직
확정하지 않았습니다. 그림을 맞추기 위한 실제 목표·삽입·보정 변경은 하지 않았습니다.

다음 명령은 base.yaml을 읽고 매번 새 기록 폴더를 만듭니다.

```bash
/home/user/miniconda3/envs/foundgrasp/bin/python run.py
```

초기 홈 이동과 실제 파지·이송, 정상 종료 홈 복귀를 포함합니다. 로봇 오류는 중단하며
자동 해제/재시도하지 않습니다. 저울은 관찰 전용으로, 미연결·측정 실패·도착 미감지·판정 보류는
실행을 막지 않습니다. 유효한 무게 비교가 필요하면 측정 중 목적지 통·적재물을 유지합니다.
영점은 새 파지 전 지속 UNDER_ZERO에만 요청하며 사후 비교 중에는 바꾸지 않습니다.
정상0g 판독은 확인됐지만 실제 USB 영점 명령 성공은 아직 확인되지 않았습니다.
관찰은 실제 운반, 접근/첫 후퇴 끝의 끊김, 접촉/C31입니다. 추가 단독 시험을 먼저
요구하지 않으며, 사용자의 2026-12-02 지시에 따라 검사는 변경 지점에 한정합니다.

현재 보정 파일을 바꾸거나 로봇을 연결하지 않는 비교 재생은 다음과 같습니다.

```bash
python scripts/audit_grasp_collision.py outputs/<실행기록> \
  --out outputs/<재생결과> --execution-replay
```

현재 실물 치수/설정을 과거 프레임에 적용하는 비교이며, 당시의 실제 장착 상태나
접촉을 확정하는 결과가 아닙니다. 후보 수에는 실제 로봇 IK 가능 여부가 포함되지 않습니다.
TCP 좌표계에서 z는 접근 방향, y는 개폐 방향, x는 핑거 너비 방향입니다.
금속 핑거 길이는 80mm이고, 고무는 안쪽에 붙으므로 길이에 1mm를 더하지 않습니다.
패드 안쪽 면 사이가 개방 폭이며 한쪽 핑거의 금속+고무 두께는 7mm입니다.
고무 부착 범위는 아직 측정하지 않아 안쪽 면 전체를 덮는 외곽으로 근사합니다.
본체·마운트 형상은 근사이고 장착 캐리지·카메라는 이 메시의 검증 대상에 포함되지 않습니다.

실측 안쪽 간격은 완전 닫힘 0mm, 완전 열림 120mm입니다. `gripper.stroke_mm: 120`으로
명령·피드백·릴리즈 폭을 같은 비율로 환산합니다. 선형 관계를 가정하면 60mm 명령은 50%,
100mm 명령은 약 83.3%입니다. 이전 100mm 설정으로 60mm를 명령하면 60%가 되어 실제로는
72mm가 벌어지는 차이가 있었습니다. 이 차이는 선형 환산에 따른 계산이며 중간 개방 폭의
실물 검증은 아직 하지 않았습니다. `postprocess.max_open_m: 0.10`의 후보 폭 상한은 유지합니다.

이전 수정에서 팁 길이 보정을 삽입량에서 분리할 때 `approach_extra_m`는 70→50mm로 조정했습니다.
접근 축과 플랜지 +Z축이 일치하는 현재 구성에서 `(extra − TCP Z)`가 같으므로,
당시 TCP 223mm/extra 70mm와 TCP 203mm/extra 50mm는 같은 파지점·pre-grasp의
플랜지 목표를 만듭니다. 절대 TCP 높이로 지정한 상승 경유점의 플랜지 위치까지 같다는 뜻은 아닙니다.
이번 203→197mm 변경은 그와 달리 실측 길이를 반영하는 수정입니다. 같은 TCP 목표에서
플랜지는 접근 방향으로 6mm 더 이동합니다. 실제 길이가 197mm인데 203mm로 설정했을 때는
팁이 목표보다 6mm 덜 들어갔다는 뜻이므로, 이전 TCP 길이가 과삽입을 만들었다고 해석하면 안 됩니다.
카메라와 플랜지의 상대 위치가 그대로라면 hand-eye 변환은 유지됩니다.

카메라 점군과 실물 팁의 좌표를 한 점에서 대조하려면 `scripts/check_geometry.py`를 사용합니다.
기존 실험을 종료하고, 움직이지 않는 단단한 수평면에 작은 표식을 붙인 뒤 표식이 보이는
정지 자세에서 `python scripts/check_geometry.py --capture`를 실행합니다.
고정된 RGB-D 화면에서 표식을 클릭하고 Enter를 누르면 `outputs/geometry_check_*/reference.json`이 저장됩니다.
이 도구는 로봇을 활성화·이동하거나 TCP·페이로드·오류 상태를 변경하지 않습니다.

다음으로 Studio에서 실물을 보며 저속 조그로 **닫힌 팁 중앙**을 같은 표식의 수직 위에 맞추고
정지한 뒤, 표식과 팁 사이의 수직 간격을 실측합니다. 기준면과 표식은 옮기지 않습니다.
`python scripts/check_geometry.py --compare <reference.json 경로> --gap-mm <실측 간격>`을 실행하면
실측 기준점과 카메라 예측점의 XYZ 차이를 mm로 저장합니다. 팁은 수직 아래 방향이어야 합니다.
컨트롤러에 남아 있는 TCP가 203mm여도 그 보고값을 제거한 플랜지 자세에 확인된 197mm를
계산상 적용하므로, 점검을 위해 컨트롤러 설정을 바꾸지 않습니다.
차이에는 수동 정렬·간격 측정 오차도 포함됩니다. 한 점으로 작업공간 전체를 검증하거나
hand-eye·깊이·TCP 중 어느 요소가 틀렸는지 확정하지 않으며, 보정값을 자동 변경하지 않습니다.

속도·가속도 조정은 이미 걸린 물체를 자동으로 빼내는 기능은 아닙니다.
현재 기본 `selection.approach_extra_m`는 기존 실행값인 50mm로 복구했습니다.
`selection.use_grasp_depth: true`로 네트워크가 예측한 depth를 함께 적용합니다.
2026-12-01 저장 장면 분석만으로 기본 추가 삽입을 0mm로 바꾼 뒤 사용자가 다시
허공에서 닫히는 동작을 보고했습니다. 같은 후보에서 추가 삽입 50→0mm는 목표를
접근 방향 반대로 50mm 이동시키므로, 실물 검증 없이 기본값에 적용한 변경을 철회했습니다.
실물 팁까지의 길이 197mm는 TCP offset으로 반영하며 추가 삽입과 별개의 설정입니다.
기본값 복구는 충돌/C31 해결이나 실물 검증 완료를 뜻하지 않습니다.
콘솔의 `검출점`은 검출된 파지 위치, `TCP 목표`는 이 삽입을 반영한 실제 명령 위치입니다.
`검출점에서 삽입`은 최종 목표까지의 거리로, 하강 제한을 사용하면 제한 후 거리입니다.
`삽입 구성`은 적용된 검출 depth·요청한 추가 삽입·실행 삽입을 함께 표시합니다.
이전에 만들었던 추가 삽입0mm·NMS/top-k 해제 검증 프로파일은 폐기된 실행 설정입니다.
해당 값은 현재 base.yaml에 반영하지 않았고, 원본만 설정 정리 압축본에 보관했습니다.

저장된 전체 사이클의 정책 비교는 장비 연결 없이 수행할 수 있습니다.
`python scripts/audit_execution_policy.py --out outputs/execution_policy_review`
이 비교는 과거 장면에 현재 실측 핑거를 적용하며, IK·컨트롤러 경로 검사와 실물 성공 판정은 제외합니다.

NMS 비교는 `python scripts/audit_nms.py --out outputs/nms_review`로 수행합니다.
기존 `raw_grasps.npy`도 검출기 내부의 최종 NMS 이후 자료이므로, 저장 RGB-D를
NMS/top-k 없이 다시 추론한 동일 후보 배열에 각 NMS/top-k 조합을 적용합니다.
2026-12-01의 143개 저장 장면에서는 3mm 여유의 기하 검사를 통과하는 후보가
기존 50mm/30° NMS·상위 50개에서 121개 장면, 10mm/10°·상위 200개에서 123개,
최종 NMS·top-k 제한을 모두 해제하면 123개 장면에 남았습니다.
NMS만 해제하고 상위 50개를 유지하면 98개 장면으로 줄었습니다.
가까운 고득점 후보들이 목록을 채울 수 있으므로 NMS와 후보 수 제한을 함께 검토합니다.
기존 NMS 때문에 후보가 없어지는 두 장면에서는 기울기 26°·30°인 대표 후보가
근처의 통과 가능한 후보를 억제한 뒤, 자신도 현재 25° 기울기 제한에 걸렸습니다.
따라서 제거 개수뿐 아니라 실행 조건 검사 이전에 대체 후보를 버리는 순서도 문제입니다.
이는 기본 legacy 후처리에서의 기하 후보 가용성 비교이며, 실제 파지 성공률·IK 통과율이나
benchmark의 common 후처리 결과를 뜻하지 않습니다. 실로봇 선정 지연도 별도 확인해야 합니다.

C24(속도 한계 초과) 검사에 사용하는 파지 후 복귀와 손목 자세 전환의 명목 상한은 별도입니다.
`robot.retreat_speed_mm_s`는 pre-grasp 복귀 상한,
`robot.reorient_speed_mm_s`는 pre-grasp 이후 상승 상한입니다. 두 값 모두
`robot.lift_speed_mm_s` 이하로 제한됩니다. 연결 실행 시에는 각 구간 검사 후 공통 상한으로
컴파일하며, 같은 자세의 단일 상승에는 앞서 설명한 통합 상한을 사용합니다.
`upright/home`의 자세 전환은 추가로 `이동거리(mm) × reorient_angular_speed_deg_s / 회전각(deg)`로
속도를 제한합니다. 이는 TCP 경로 평균 회전 시간 기반의 보수적 산정이며 관절별
최대 속도나 특이점 회피를 보장하지 않습니다. 전환 가속도는
`robot.reorient_acc_mm_s2`, 조인트 이송 속도는 `drop.joint_speed_deg_s`입니다.
오류 발생 시 실제 TCP·관절각·대기 명령 수를 출력하고 큐를 정지하며 자동 재시도하지 않습니다.

정상 반복 운전에서는 최초 활성화 이후 모드·모터·오류·정지 상태·빈 큐를 확인하고,
매번 활성화 명령과 0.5초 대기를 반복하지 않습니다. 실행 중 정지/오류/모드 변경이
발견되면 자동 재활성화 없이 중단합니다. 조인트 가속도는 홈 복귀의
`robot.home_joint_acc_deg_s2`, 이송의 `drop.joint_acc_deg_s2`로 지정합니다.
기본 설정은 홈 330·이송 220°/s²입니다. 키를 생략하면 기존 50°/s²를
사용합니다. 짧은 이동에서는 최고 속도보다 가속도가
이동 시간을 제한할 수 있습니다.

매 사이클 홈 복귀 시작부터 릴리즈 조건 충족까지의 전체 시간과 구간별 시간을 출력합니다.
접근 시간은 병행하는 폭 조절을 포함하고, 추론·선정·시각화 시간은 결과 기록까지
포함합니다. 재추론은 같은 사이클에 누적되며, `--confirm`에서는 사용자 입력 대기도
포함됩니다. 이 값은 호스트에서 측정한 구간 경과 시간으로, 컨트롤러 내부 궤적 시간과
동일하지 않습니다.
접근 상세에는 최종 grasp 명령 전송 전·후의 시간을 나눠 표시합니다. 명령 전 시간에는
pre-grasp 이동과 병행하는 폭 조절이 포함됩니다. 명령 후 시간에는 남은 pre-grasp 이동,
최종 접근과 도착 확인이 포함될 수 있습니다. 폭 조절 시간은 별도 참고값으로 표시하며
전체 시간에 다시 더하지 않습니다.

기본 터미널 출력은 사이클별 검출·후보·선정·실행 결과와 **택타임**으로 묶습니다.
평균·최단·최장 택타임은 릴리즈까지 완료한 사이클만 집계하며, 파지 성공률을 뜻하지
않습니다. 후보 없음·중단·dry-run은 `소요시간`으로 표시하고 평균에서 제외합니다.
장면 보충 입력 대기는 해당 사이클 측정을 끝낸 뒤 시작합니다.
refiner 통계·폭 분포·자세 선택·모션 속도 등 상세 진단은 `python run.py --verbose`
또는 `--set output.verbose=true`로 표시합니다. 경고·오류는 기본 모드에서도 표시합니다.
모델 초기화의 긴 stdout은 `outputs/<실행이름>/model_init.log`에 저장합니다
(`output.save_cycles`와 무관). stderr 경고와 로딩 진행률은 그대로 표시합니다.

출력 예시 (시간은 설명용):

```text
  CYCLE 003  |  홈 → 파지 → 릴리즈
  검출      114 ms  |  추론 113 ms (refiner 64 ms 포함) · 후처리 1 ms
  후보      50 → score 50 → 폭 5 → ROI 5  |  폭 한계 95 mm
  선정      #1/5 · score 0.265133 · 폭 60 → 개방 60 mm · 기울기 18°
  결과      이송 완료
  택타임    6.42s  |  평균 6.51s · 최단 6.42s · 최장 6.60s · 완료 3회
  구간      홈 복귀 1.20s · 캡처·안정화 0.31s · 추론·선정·시각화 0.18s
            모션 준비 0.02s · 접근(폭 조절 병행) 1.30s · 파지 닫힘 0.40s
            복귀·상승 1.50s · 조인트 이송 1.20s · 개방 0.31s
```

pre-grasp 폭 조절 최소 대기는 `gripper.pre_open_min_wait_s`(기본 0.15초, 기존 1초)이며,
목표 폭 도착과 연속 3회 정지 확인을 통과해야 최종 접근 명령을 보냅니다.
폭 조절 중 USB/Modbus 통신이 실패하면 `gripper.pre_open_reconnect_timeout_s`(기본 3초,
0이면 해제) 동안 시리얼 포트를 닫고 by-id 경로로 다시 여는 복구를 시도합니다.
USB 재연결로 tty 번호가 바뀌어도 새 포트를 열 수 있습니다. 이 시간은 재연결 **시도** 한도이며,
진행 중인 개별 Modbus 호출의 타임아웃을 단축하지는 않습니다.
재연결 후 활성·오류 없음·초기화 중 아님을 새 상태로 확인한 뒤 같은 목표 폭을 한 번만
다시 명령합니다. 폭 도착·정착을 확인하기 전에는 최종 grasp 접근을 보내지 않습니다.
통신 복구에서 모터 enable·Modbus 초기화·방향 점검을 다시 실행하지 않습니다.
실제 fault·잼·정상 ACK 후 무동작은 이 재연결의 대상이 아닙니다. 복구 후 재시도도 실패하면
중단하며, 닫힘·릴리즈 중의 통신 실패 처리도 유지합니다.
그리퍼 닫힘 최소 대기는 `gripper.close_min_wait_s`(기본 설정 0.15초)입니다.
`gripper.speed_pct`는 이미 API 상한인 100%이며, 최소 대기를 줄이는 것은
모터 회전 속도 증가와 다릅니다. 손가락 이동·정착이 더 오래 걸리면 계속 기다립니다.
명령 후 이동 시작과 연속 3회 위치 안정 확인은 유지하며, 안정화 실패 시
파지 성공 판정 사용 여부와 관계없이 상승을 중단합니다.

place는 기본 `gripper.release_mode: width`입니다. 완전 개방 명령을 보내되,
`min(stroke, max(선정 개방 폭, 실측 파지 폭) + release_margin_mm)`까지 벌어졌으면
`release_confirm_s` 동안 폭을 확인하고 복귀합니다. 기본 여유는 5 mm, 확인 시간은
현재 기본 설정은 0.1초이며 나머지 개방은 펌웨어가 홈 복귀 중 계속 수행합니다.
일반 목표의 판독 허용 오차는 여유의 10%, 최대 0.5 mm입니다. 목표가 최대 스트로크에
걸리면 `release_full_open_tolerance_mm`(기본값 2.0mm)를 사용합니다.
허용 오차는 최대 2mm 또는 스트로크의 2% 중 작은 값이며, 이전 100mm 환산 설정에서
98.2~98.9mm로 보고된 사례를 반영한 기준입니다. 현재 120mm 설정에서는 118mm가 기준이며
개방 방향 진행과 낮은 전류도 확인합니다. 처음부터 기존 엄격한 끝단 범위
(현재 기본 119.5mm 이상)에 있으면 이미 열린
상태로 처리할 수 있습니다. 단순한 명령 ACK만으로 작은 폭을 끝단으로 간주하지 않습니다.
힘 유지에서 개방으로 전환할 때 작은 역방향 변화는 최대 폭 대비 0.5 mm를 넘는 상태가
0.2초 지속되는지 확인합니다. 2 mm 초과 역방향은 즉시 중단하며, 단일 표본의 작은
변화 뒤 정상 개방하는 경우에는 계속합니다. 개방 진행이 없으면 한 번만 재전송합니다.
이는 폭에 따른 릴리즈 가정이며 실제 물체 이탈을 감지한 결과는 아닙니다.
폭 미도달·통신 오류·fault·잼·카메라 오류 때는 복귀하지 않고 중단합니다.
`release_timeout_s`(기본 5초)는 최초 명령부터 재전송·폭 확인을 포함한 전체 실패 한도이며,
시간이 지났다고 성공 처리하지 않습니다. 시간 초과에는 통과 기준·측정 폭 범위·마지막
전류와 상태를 출력합니다.
기존 완전 개방·정착 대기는 `--set gripper.release_mode=full`로 사용할 수 있고,
이 모드와 연결 점검에서는 `gripper.open_min_wait_s`(현재 기본 설정 0.2초)가 적용됩니다.
`payload_check.enabled: false`이면 토크 측정용 `payload_check.settle_s` 대기는 적용되지 않습니다.

FoundGrasp 어댑터는 `third_party/FoundGrasp/grasp_detector.py`의 독립 `detect()`를
직접 호출합니다. 모델 내부 4 mm voxel NMS(최대 4096개), 원본 폭 보정,
refiner/GPU collision 분기, 최종 grasp NMS(5 cm / 30°), top-50을 그대로 사용합니다.
원본과 동일하게 forward에 별도 autocast를 추가하지 않습니다. Refiner는 기존
가중치·환경 레시피를 사용하며, 원본 함수의 max_w=0.1 m를 따릅니다.
측정면 검사가 켜진 refiner 사용 시 내부 점군 collision은 생략되고,
refiner를 끄면 원본 GPU hard collision 검사가 실행됩니다.
기본 common 프로토콜은 FoundGrasp를 포함한 모든 방법에 공유 충돌 검사를 적용합니다.
legacy 프로토콜에서는 FoundGrasp의 추가 공유 충돌 검사만 생략합니다.
로봇 실행 시 score<=0 후보와 후보 폭 한계 100 mm 초과 후보를 제외하고,
ROI·기하·IK 검사를 유지합니다. 따라서 실행 가능한 후보 수는 50보다 적을 수 있습니다.
실행 개방 폭은 모든 방법의 최종 출력에 x1.2를 적용하고 실측 stroke 120 mm로 제한합니다.
공유 충돌 검사는
`postprocess.collision.backend=auto`에서 CUDA가 있으면 GPU `detect_soft()`를 사용합니다.

후보가 없거나 ROI·IK·하강 제한 후 실행 자세가 없으면 같은 홈에서 새 프레임으로
`retry.max_inference_retries`회(기본 3회) 추가 추론합니다. 첫 시도 포함 총 4회
실패한 뒤 사용자 입력을 기다리며, 재추론 중에는 홈 이동과 파지 동작을 하지 않습니다.
refiner 로그는 최종 NMS 이전 후보의 측정면 기각·예산 제외·네트워크 평가 후
0점 수를 구분합니다. 점수와 원본 후보 처리 순서는 변경하지 않습니다.

## 목적지 도착 감지 예비 실험

물체 등록 전에도 `scripts/check_delivery.py`로 수거함의 **전후 무게 증가**를 점검할 수
있습니다. 로봇·카메라를 연결하지 않습니다. 수거함 전체를 저울 위에 놓고, 테이블·케이블·손이
수거함의 무게를 받치지 않게 합니다. HOLD를 해제하고 단위를 유지하세요.

```bash
# 현재 로봇 예비 설정과 같은 1g 직접 비교 / 첫 증가 감지
python scripts/check_delivery.py --min-increase-g 1 --threshold-rule direct \
  --positive-detection first_increase --min-samples 2
```

1. Enter로 기준 무게를 측정합니다.
2. 한 개 이상을 수거함에 추가하거나, 아무것도 추가하지 않습니다.
3. 손을 떼고 Enter를 누르면 사후 무게를 읽고 기준과 비교합니다.
4. 다음 시험을 반복하거나 q로 종료합니다. 수거함을 비워야 하면 다음 기준 측정 전에 비웁니다.

`--trials 3`처럼 시험 횟수를 제한하거나, `--outdir PATH`, `--device /dev/hidrawN`,
`--timeout 15`를 지정할 수 있습니다. 안정 조건 옵션은 아래 저울 점검 도구와 같습니다.
임계값보다 작은 물체는 감지되지 않을 수 있으므로 무투입·한 개·여러 개·가벼운 물체를 각각
반복하고 실제 투입과 판정을 대조합니다. 수동 투입 시험은 로봇 GSR로 세지 않습니다.

### 판정과 기록

현재 로봇 설정은 `threshold_rule: direct`, `min_increase_g: 1`입니다. 유효한 측정값의
차이가 **1g 이상이면 성공**, **1g 미만이면 실패**로 기록하고 다음 시도로 진행합니다.
경계에 걸렸다는 이유로 `threshold_ambiguous`를 만들지 않으며, 음수 차이도 미감지로 기록합니다.
눈금 범위(`delta_range_g`)는 근거로 보존하지만 직접 비교의 성공/실패를 바꾸지 않습니다.
oz 0.1 눈금은 약 2.835g이므로 현재 oz 모드에서는 한 눈금 증가부터 감지합니다.
이는 1g 측정 분해능을 뜻하지 않습니다. 단위 변경·유효 무게 미수신·시간 초과 등은
계속 보류/오류로 남기고 중단합니다.

`threshold_rule: resolution_band` 또는 수동 도구의 `--threshold-rule resolution_band`를
사용하면 기존 방식으로 비교합니다. 수동 도구에서 이 옵션을 생략한 기본값도 `resolution_band`입니다.
이 방식은 중앙값 차이뿐 아니라 안정 구간의 최소·최대와 표시 증분을 포함한 범위를 비교합니다.
표시 증분은 HID 단위/지수에서 읽되 M25의 최소 2g보다 작게 취급하지 않습니다. 이는
임계값 근처를 보류하기 위한 범위이며 통계적 신뢰구간이나 보정된 정확도가 아닙니다.
예를 들어 같은 값이 반복되는 g 모드에서 임계값 5g, 차이 6g이면 범위가 4~8g이므로 보류합니다.
oz 0.1 표시의 증분은 약 2.835g으로 처리합니다.

- 범위 전체가 임계값 이상: `delivery_detected=true`.
- 범위 전체가 임계값 미만: `false` — 증가 미감지이며 실제 미도착의 확정 라벨은 아닙니다.
- 경계에 걸림·단위/증분 변경·허용 변동보다 큰 감소: `null`(보류).
- 불안정·단절 등 측정 오류: `null`과 오류 사유를 기록합니다.

보류나 오류가 발생하면 새 시도를 시작하지 않습니다. 상태 확인 후 새 실행으로 시작합니다.
원시 근거를 보존하므로 실제 관찰과 대조해 사후 보정할 수 있지만, 자동 수량 추정은 하지 않습니다.
정의상 GSR 성공은 **한 개 이상 목적지 도착**이며, DR에는 실제 도착 개수가 필요합니다.

실행 폴더에는 다음 파일을 저장합니다. 기존 결과 파일은 덮어쓰지 않습니다.

| 파일 | 내용 |
|---|---|
| `scale_samples.jsonl` | 원시 HID·단위·상태·시각·시도 ID·기준/사후 구분 |
| `delivery_events.jsonl` | 설정·성공 정의·기준값·닫힘 송신/ACK·사후값·판정·오류·시작/종료 |
| `delivery_summary.json` | 실행 확인/미확정/미실행 수, 도착 감지/미감지/보류 수, 잠정 감지율 |
| `cycleNNN_attemptNN_motion.json` | 접근·닫힘·이송 명령/오류·최종 결과; CLI에서도 저장 |

`delivered_count`, 검증된 GSR/DR는 `null`입니다. 실행 미확정 또는 실행 후 보류가 하나라도
있으면 잠정 감지율도 미확정으로 남깁니다. 로그는 행마다 flush하며 전원 손실까지 보장하지 않습니다.

### 로봇 루프 연결

수거함을 올린 높이에 맞춰 기존 릴리즈 자세를 확인하거나 다시 티칭한 뒤 실행합니다.
예비 설정에 1g 직접 비교가 지정되어 있습니다. 네 검출기는 같은 경로를 사용합니다.

```bash
python run.py --config configs/base.yaml --grasp-detector foundgrasp
```

`scale_pilot.positive_detection: first_increase`는 **목적지 수거함이 저울 위에 있고,
도착한 물체가 수거함에 남는다**는 조건에서 사용합니다. `threshold_rule: direct`에서는 측정 증가량이
`min_increase_g` 이상인 첫 유효 보고를 받으면 도착으로 판정합니다. 이 양성 판정에는
ZERO/STABLE 상태나 수렴을 요구하지 않고, 튕겨 나감도 검사하지 않습니다. 해당 근거와
판정 모드를 로그에 남깁니다. 첫 보고에 증가가 없으면 바로 실패 처리하지 않고 계속 측정합니다.
`--set scale_pilot.positive_detection=stable`로 사후에도 안정값을 기다릴 수 있습니다.

사전 기준 무게와 증가가 없는 사후 측정에는 `scale_pilot.stability`의 새 안정 보고 **2개**,
관측 구간 **1초 이상**, 변동 **2g 이내** 조건을 적용합니다. 두 보고 간격이 1초 미만이면
추가 보고를 기다립니다. 기존 3개 조건은 `--set scale_pilot.stability.min_samples=3`입니다.
`timeout_s`는 최대 대기 한도여서 줄여도 정상 계량이 빨라지지 않습니다.
수동 점검 도구는 기존 안정 판정과 3개 표본을 기본으로 사용합니다.
로봇 없이 같은 기준으로 시험하려면 위의 `--min-increase-g 1 --threshold-rule direct` 명령을
사용합니다. 이전 실행 명령에 `--set scale_pilot.min_increase_g=5`가 남아 있으면 설정을 덮어쓰므로
제거하거나 `=1`로 바꿉니다. 임계값과 비교 방식은 세션·시도·요약 로그에 보존합니다.

최종 놓는 위치·높이·방향은 `base.yaml`의 `drop.joints_deg`와 `drop.height_offset_mm`로 결정합니다.
`drop.via_height_m`과 `drop.min_transfer_height_m`은 이송 경유 높이이며 최종 놓는 높이는
바꾸지 않습니다. 현재 Z만 조절하는 설정은 없으므로, 자세를 바꾸려면 xArm Studio에서
목표 자세를 맞춘 뒤 `python scripts/teach_drop.py --config configs/base.yaml`로 저장합니다.

기본 `scale_pilot.required: false`는 저울을 관찰용으로만 사용합니다. 미연결·측정 오류는
그 세션의 계량을 비활성화하고 파지를 계속하며, 미측정과 증가 미감지는 성공으로 바꾸지 않습니다.
runner의 판정 확인·저울 연속 실패 한도에도 걸리지 않지만 전체 시도 한도와 로봇 오류는 유지합니다.
사후 측정은 다음 촬영·추론·계획과, 사전 측정은 접근과 병행합니다. 닫힘 또는 다음 시도 시점까지
완료되지 않은 측정은 건너뜁니다. HID 대기는 50ms마다 건너뛰기/취소를 확인합니다.
기준값 없이 닫은 시도는 사후 차이를 계산하지 않습니다. 오류가 아닌 미완료 건너뛰기는 다음 시도에
새 계량을 시도하며, 실제 계량 오류가 난 세션은 다음 실행에서 다시 연결합니다.
시도마다 기준 무게를 새로 측정하고, 하나의 저울에서 이전 사후 값과 다음 기준값을 순서대로 읽습니다.
저울 worker에서는 로봇·카메라 SDK를 호출하지 않습니다. 로그의 시도 ID와 측정 시각으로
병행 구간을 확인할 수 있고, 사이클 출력에는 `저울 사전/이전 사후 잔여 대기`가 표시됩니다.
`required: true`를 명시한 계량 필수 운용에서만 오류·판정 보류에 중단하며,
그 경우 `overlap_measurements=false` 또는 `--confirm`은 순차 측정합니다.
홈 복귀 후 경과 시간은 다음 촬영의 0.3초 안정화 대기에 포함합니다.
닫힘 직전 상태 검사를 통과한 뒤 **실제 close 송신 직전** 요청을 기록하며, ACK가 확인되면
실행 시도로 집계합니다. ACK 없는 송신은 실행 미확정, 명령 재전송은 같은 시도입니다.
닫기 전 경로 재선정·후보 없음은 분모에 넣지 않습니다. 실행 후 오류/중단은 보류로 보존하고,
위험한 모션 abort 뒤 측정을 위한 추가 이동을 하지 않습니다. `--dry-run`에서는 저울도 연결하지 않습니다.

`outputs/<시각>_<방법>_scale/`에 저울 로그와 함께 기존 manifest·RGB-D·후보를 저장합니다.
선택 자세·폭·삽입 깊이·입력 파일 연결도 시도에 기록합니다. 기존 `success` 통계는 이송 완료이며
저울 감지와 별도입니다. 잠정 도착 감지율이 자동 판정 예비 결과이고 논문 GSR은 아직 아닙니다.
저울 결과는 기존 후보 선정·재시도 정책을 바꾸지 않습니다. 본 실험의 episode 종료 조건은 미확정입니다.
기존 택타임에는 사후 홈 복귀/계량이 포함되지 않으므로 전체 실험 시간 대신 사용하지 마세요.
계량·재시도·오류가 포함된 시작/종료 시각은 세션 로그에 남습니다.

### 하드웨어 없이 재생

```bash
python scripts/check_delivery.py --min-increase-g 5 \
  --replay outputs/delivery/<실행>/scale_samples.jsonl --outdir outputs/delivery_replay
python -m pytest tests/test_delivery.py tests/test_check_delivery.py tests/test_cycle_replanning.py -q
```

재생은 연속 안정 구간을 기준/사후 쌍으로 사용하는 **계량 로직 시험**입니다. 실제 시도 경계를
복원하는 기능이 아니며, 원래 로봇 시도 결과는 `delivery_events.jsonl`에서 확인합니다.
저장된 안정 설정을 사용하고 CLI 옵션으로 덮어쓸 수 있습니다. 불완전한 로그는 거부합니다.

## DYMO M25 저울

`efg/scale.py`는 Linux의 DYMO M25 (`0922:8009`)를 읽는 독립 wrapper입니다.
Python 3.10 이상과 표준 라이브러리만 사용합니다. 로봇·그리퍼·카메라를 연결하지 않으며
저울에 영점·HOLD·전원 명령을 보내지 않습니다. 물체 개수나 파지 성공은 판정하지 않습니다.

### USB 보고 주기 실측

`scripts/check_scale_rate.py`는 로봇을 연결하지 않고 원시 보고 간격을 측정합니다.
기본 실행은 읽기 전용이며 안정 판정의 대기 없이 연속 수신합니다.

```bash
python scripts/check_scale_rate.py --seconds 10
```

HID `GET_IDLE`/`SET_IDLE` 지원 여부와 반복 보고 주기를 시험하려면 로봇 실험을 정지하고
저울 전원을 켠 뒤 다음을 실행합니다. 기존 hidraw 읽기 권한과 별도로 USB 제어 전송에는
USB 장치 노드의 읽기/쓰기 권한이 필요하므로 이 진단만 관리자 권한으로 실행합니다.
M25의 HID 드라이버가 인터페이스를 사용 중이면 관리자 권한에서도 `Device or resource busy`가
발생합니다. 아래 독점 모드는 진단 동안 해당 저울의 인터페이스만 분리해 입력과 제어를 함께
읽고, 종료 시 원래 드라이버를 다시 연결합니다. 다른 저울 프로그램도 종료하세요.
권한 규칙은 영구 변경하지 않습니다.

```bash
sudo python3 scripts/check_scale_rate.py --exclusive-usb --seconds 10 --idle-ms 100 --idle-ms 20
```

원래 설정 → 100ms 요청 → 20ms 요청 → 원래 설정 복원 순서로 각 10초 수집합니다.
각 단계에서 같은 물체를 올렸다 내리며 정지 구간도 남깁니다. 최초 `GET_IDLE`이 실패하면
idle 설정을 변경하지 않습니다. 변경 이후 오류나 Ctrl+C/SIGTERM에도 원래 설정의 복원과 읽기
확인을 시도하며, 복원 실패는 오류로 남깁니다. 이 읽기 확인은 드라이버 재연결 전이며, 재연결 시
OS가 자체 idle 기본값을 적용할 수 있습니다. 정상 종료 외 강제 종료나 전원 단절까지
복원을 보장하지는 않습니다. `--inspect-idle`은 현재 idle을 읽고 원래 상태에서만 수집합니다.

원시 보고·요청/읽기 값·복원 결과는 `outputs/scale_rate/<시각>/events.jsonl`,
단계별 간격 중앙값·p95·동일 보고 수·무게 변화 수는 `summary.json`에 저장합니다.
무게가 없는 보고는 별도로 셉니다. 동일 값의 반복 보고가 빨라져도 실제 센서 갱신이나
물체 도착 반응이 빨라졌다는 뜻은 아닙니다. 접촉 시각을 외부에서 기록하지 않으므로
물리 반응 지연은 `null`로 남깁니다. 실험의 안정 판정 조건은 이 도구가 변경하지 않습니다.

HID idle은 4ms 단위이며 `0`은 변화가 있을 때만 보고하라는 의미입니다. 지원 여부와
효과는 장치 실측으로 확인해야 합니다. 정의는
[USB HID 1.11 §7.2.3–7.2.4](https://www.usb.org/sites/default/files/hid1_11.pdf)를 따릅니다.

### 연결과 점검

```bash
python scripts/check_scale.py --list
```

`읽기=권한 필요`이면 다음 명령을 최초 한 번 실행합니다. 관리자 암호는 사용자
터미널에서 입력합니다. 현재 계정은 `plugdev` 그룹에 속해 있습니다.

```bash
sudo bash scripts/setup_dymo_permissions.sh
python scripts/check_scale.py --seconds 30
python scripts/check_scale.py --stable --timeout 10
```

설정 스크립트는 `configs/udev/70-dymo-m25.rules`를 설치하고, 연결된 DYMO에만
규칙을 다시 적용합니다. 해당 모델의 HID 장치에 `plugdev` 그룹 읽기 권한(`0640`)을
부여합니다. 다른 컴퓨터에서는 실행 계정의 `plugdev` 가입 여부도 확인하세요.
USB 재연결로 `/dev/hidrawN` 번호가 바뀌어도 VID/PID로 다시 찾습니다.
동일 모델이 여러 대면 `--device /dev/hidrawN`으로 선택해야 합니다.
실행 중 단절되면 오류로 종료하며 자동 재연결하지 않습니다.

### 안정 무게와 상태

`--stable`은 기본적으로 **1초 이상, 최소 3표본, 최대-최소 차이 2g 이하,
연속 수신 간격 1.5초 이하**인 구간의 중앙값을 반환합니다. 연결된 M25의 실측 보고
주기는 약 1초로, 최소 3표본을 모으는 구간은 약 2초가 됩니다. 저울 상태도 ZERO/STABLE이어야
합니다. 움직임·오류·단위 변경·긴 수신 공백이 있으면 구간을 새로 수집합니다.
음수(UNDER_ZERO)는 음수로 표시·기록하지만 안정 기준값으로 채택하지 않습니다.

선택 기능 `scale_pilot.auto_zero_under_zero: true`는 새 baseline 측정 중에만
지속적인 UNDER_ZERO에 대해 장치 영점을 한 번 요청합니다. 최소3개·2초 이상의
새 음수 보고가 기존 tolerance/gap 조건을 만족해야 합니다. 제어 명령 후 입력 큐를
비우고 정상 ZERO/STABLE의 새0g 구간을 확인해야 baseline으로 채택합니다.
전체 측정 시간 한도는 기존 timeout 안이며, 후퇴/릴리즈 뒤 post 측정에는 적용하지
않습니다. 통이나 물체를 post 판정 중 내렸다면 그 시도의 도착 판정은 보류됩니다.
다음 시도 baseline에서만 영점을 바꿀 수 있습니다. 기존 프로파일은 기본false입니다.

현재 M25 descriptor는 Output report2의 Zero Scale(bit1), Enforced Zero Return(bit0)를
명시합니다. `efg/scale_zero.py`는 확인된 descriptor/장치에 한해 기존 제어 비트를
먼저 읽고, EZR을 유지하며 Zero를 요청·해제합니다. 제어 보고 읽기 미지원 시 명령을
추정 전송하지 않습니다. descriptor 선언과 실제 펌웨어 동작은 별도이므로 단독 확인이
필요합니다. 기존 DymoScale과 check_scale.py는 계속 읽기 전용입니다.

로봇 실험 사이에 **현재 저울 하중을 영점으로 잡아도 되는 상태**에서 다음을 실행합니다.
첫 명령은 해당 M25에만 쓰기 권한을 부여하며, 두 번째는 로봇에 연결하지 않습니다.

```bash
sudo bash scripts/setup_dymo_permissions.sh --allow-zero
/home/user/miniconda3/envs/foundgrasp/bin/python scripts/check_scale_zero.py
```

정상 양수/0g baseline이 이미 있으면 명령을 보내지 않습니다. 이 경우 출력에
`영점 명령 불필요`가 표시되므로 USB 영점 기능을 검증했다고 해석하면 안 됩니다.
결과/명령/원시 표본은 `outputs/scale_zero/<시각>/`에 저장됩니다.
옵션 없이 권한 설정 스크립트를 실행하면 알려진 M25 규칙을 읽기 전용으로 되돌립니다.
알 수 없는 기존 규칙은 덮어쓰지 않습니다. 정의는
[USB HID POS1.02 §4.6/6.2.3](https://www.usb.org/sites/default/files/pos1_02.pdf)를 따릅니다.
FAULT/OVERLOAD/CALIBRATION_REQUIRED/ZERO_REQUIRED의 무게는 `null`로 기록합니다.
실장치에서 관측된 단위 누락 보고(`030200000000`)도 `unit_unavailable`, 무게 `null`로
보존하고 안정 구간을 초기화합니다. 이전 보고의 단위를 가져와서 추정하지 않습니다.

**자동 꺼짐:** [M10/M25 공식 설명서](https://download.dymo.com/dymo/user-guides/Scales/M10_M25_UserGuide_en-US.pdf)는
3분 동안 사용하지 않으면 자동 종료한다고 명시하며 해제 절차는 안내하지 않습니다.
2026-11-20 실장치 시험에서 LCD가 꺼진 동안 위 단위 누락 보고가 반복됐고, 사용자가
전원을 다시 켠 뒤 정상 ZERO 보고가 복구되었습니다. 단위 누락만으로 전원 상태를
확정하지는 않습니다. USB 읽기를 계속하는 것만으로 꺼짐 방지가 보장되지는 않습니다.
시험 중 꺼졌다면 진행 중인 판정은 보류하고 **새 실행에서 기준 무게를 다시 측정**하세요.
물체를 올린 채 켜면 그 하중을 영점으로 삼을 수 있어 이전 기준과 비교하면 안 됩니다.

M25/M10의 단위 버튼을 외부 회로로 2분마다 누르는
[Adafruit 구현 사례](https://learn.adafruit.com/data-logging-iot-weight-scale/code-walkthrough)는
있으나 하드웨어 개조가 필요하며 현재 wrapper에 포함하지 않습니다. 단위 전환은 판정에도
영향을 주므로 측정 구간 밖에서 수행하고 같은 단위로 복귀한 뒤 안정값을 다시 얻어야 합니다.

```bash
python scripts/check_scale.py --stable --timeout 15 \
  --window-s 2 --tolerance-g 2 --min-samples 5 --max-gap-s 1.5
```

위 기본값은 점검용 안정 조건이며 정확도·물체 검출·성공 판정의 확정 임계값이 아닙니다.
표본은 호스트 수신 시각으로 기록하며 저울 내부 측정 시각을 제공하지 않습니다.
`read_stable()` 시작 시 이전에 쌓인 HID 입력을 비우고 새 구간을 수집하지만,
저울 자체의 HOLD는 감지할 수 없으므로 본체에서 해제해야 합니다.
안정값 대기 한도는 `--timeout`, 연속 점검의 보고 수신 한도는 `--read-timeout`입니다.

M25는 표시 증분 2g, 최대 하중 11kg이며 표시 증분과 정확도는 다릅니다.
수거함을 포함한 실제 하중과 반복 투입 후 안정화 시간을 확인하세요.
장치 상태·조작 조건은 [DYMO 설명서](https://download.dymo.com/dymo/user-guides/Scales/M10_M25_UserGuide_en-US.pdf),
프로토콜은 [USB HID POS 1.02](https://www.usb.org/sites/default/files/pos1_02.pdf)의
4절과 6.2.4절을 기준으로 합니다. g·kg·mg·oz·lb를 g으로 변환하며 지원하지 않는
단위나 잘못된 보고를 0g으로 대체하지 않습니다.

### Python API

```python
from efg.scale import DymoScale, StabilityConfig

with DymoScale() as scale:
    sample = scale.read(timeout_s=2)
    print(sample.weight_g, sample.status.name, sample.raw_hex)
    stable = scale.read_stable(timeout_s=10, config=StabilityConfig())
    print(stable.weight_g, stable.spread_g, stable.samples)
```

`ScaleTimeout`, `ScaleDisconnected`, `ScalePermissionError`, `ScaleProtocolError`로
대기 초과·단절·권한·형식 오류를 구분합니다. 모두 `ScaleError`의 하위 클래스입니다.

### 원시 로그와 하드웨어 없는 재생

실장치 점검은 기본적으로 `outputs/scale/<시각>.jsonl`에 저장합니다.
`--log PATH`로 지정할 수 있으며 기존 파일은 덮어쓰지 않습니다. 첫 행에는 장치 정보,
HID descriptor 해시, 안정 조건과 시각을, 이후에는 원시 6바이트·단위·상태·g 변환값·
UTC/monotonic 수신 시각을 기록합니다. 오류와 종료 사유도 보존합니다.
각 행을 flush하지만 전원 손실에 대한 디스크 영속성을 보장하지는 않습니다.

```bash
# 합성 예제로 먼저 확인 (실측 자료 아님)
python scripts/check_scale.py --replay tests/data/dymo_m25_synthetic.jsonl
# 저장한 실측 파일의 첫 안정값 재계산
python scripts/check_scale.py --replay outputs/scale/측정파일.jsonl --stable
python -m pytest tests/test_scale.py -q
```

재생은 저장된 원시 바이트를 다시 해석하고, 원래 시간 간격과 안정 설정을 사용해
대기 없이 계산합니다. CLI 안정 옵션으로 설정을 덮어쓸 수 있습니다. 기본 재생 범위는
파일 전체이며 `--seconds`로 제한할 수 있습니다. 실측 수신 공백과 단절도 재현합니다.
잘못된 JSON·시간 역행·손상된 보고는 거부합니다. 종료 행이 없는 파일은 중단된 로그로
표시하며 `ReplayScale.complete`가 `False`입니다. 앞부분의 안정값을 얻었더라도 전체
기록이 완료된 것은 아닙니다. 정상 재생 끝은 `ReplayFinished`로 구분합니다.
