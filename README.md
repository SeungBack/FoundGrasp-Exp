# FoundGrasp 로봇 실험

FoundGrasp · AnyGrasp · RNGNet · GFLA를 같은 로봇 실행 파이프라인에서 비교합니다.
현재 장비의 환경·체크포인트·캘리브레이션이 준비되어 있다는 기준입니다.

```bash
conda activate foundgrasp
cd ~/exp_foundgrasp

# foundgrasp | anygrasp | rngnet | gfla 중 하나만 변경
grasp_detector=foundgrasp

# 실제 로봇 실행: 홈 복귀 후 자동 파지·이송, 현재 최대 10회
python run.py --config configs/base.yaml --grasp-detector "$grasp_detector"
```

기본 실행 명령은 `python run.py` 하나입니다. `base.yaml`의 횟수 제한과 실행 기록을
함께 적용합니다. 현재 최대 10회이며, 저울 미연결·측정 실패는 실행을 막지 않습니다.

카메라 검출만 1회 확인하려면 같은 명령에 `--dry-run`을 추가합니다.
로봇은 움직이지 않으므로 카메라가 이미 스캔 자세에 있어야 합니다.

```bash
python run.py --config configs/base.yaml --grasp-detector "$grasp_detector" --dry-run
```

- 설정: [configs/base.yaml](configs/base.yaml). 일시 변경은 `--set 항목=값`.
- 기본 실행·비교·콘솔·통합 시험은 모두 **`configs/base.yaml`**을 사용합니다. 기본 검출기는 FoundGrasp입니다.
- 비교군의 별도 Conda 환경은 자동으로 실행됩니다. Rerun도 별도 창으로 열립니다.
- 기록: `outputs/runs/<시각>/`에 설정·실행 이벤트, 기존 `outputs/` 실행 폴더에 입력 프레임·후보·시간, 별도 `.rrd`에 시각화 저장.
- 모델 고유 필터·폭·추가 입력의 차이: [비교 조건](docs/benchmark_protocol.md).
- 설치·저장 프레임 추론·상세 설정: [상세 가이드](docs/guide.md).
- 실험 GUI 실행·자동 저장·판정 검토: [실험 콘솔 사용법](docs/experiment_console.md).

## 실험 GUI

```bash
conda activate foundgrasp
python run.py --gui
```

브라우저에서 **http://127.0.0.1:8766/** 을 엽니다. 화면에서 시작을 눌러야 장비를 연결합니다.
모델을 선택하고 **추론만 → 1회 파지 → 연속 파지** 순서로 테스트할 수 있습니다.
실제 장비 없이 GUI·판정·저장 흐름을 시험하려면 명령에 `--simulate`를 추가하세요.
실제 기록은 `outputs/console/`, 모의 기록은 `outputs/console_simulated/`에 따로 저장합니다.

## DYMO M25 저울 점검

로봇 없이 저울만 읽습니다. Python 표준 라이브러리로 동작합니다.

```bash
python scripts/check_scale.py --list
# 최초 1회, 읽기 권한이 없을 때만 실행
sudo bash scripts/setup_dymo_permissions.sh
python scripts/check_scale.py --seconds 30
python scripts/check_scale.py --stable --timeout 10
```

원시 로그는 `outputs/scale/*.jsonl`에 저장됩니다. 안정 조건·Python API·로그 재생은
[저울 사용 안내](docs/guide.md#dymo-m25-저울)를 참고하세요.

## 물체 등록 없이 도착 감지 테스트

GSR은 **실행한 파지 중 한 개 이상을 목적지로 옮긴 시도의 비율**로 정의합니다.
한 번에 여러 개를 옮겨도 성공 시도는 1회이며, DR에는 실제 옮긴 물체 개수를 반영합니다.

먼저 로봇 없이, 저울 위 수거함에 물체를 추가하거나 그대로 두고 감지를 확인합니다.
현재 예비 설정은 측정 증가량을 `1g` 기준과 직접 비교합니다.

```bash
python scripts/check_delivery.py --min-increase-g 1 --threshold-rule direct \
  --positive-detection first_increase --min-samples 2
```

화면 안내에 따라 기준 무게 측정 → 물체 추가/무투입 → 사후 측정을 반복합니다.
원시 무게·판정·요약은 `outputs/delivery/`에 저장됩니다. 유효한 증가량이 1g 이상이면
성공, 미만이면 실패로 기록하고 계속합니다. 단위 변경·측정 시간 초과·단절은 보류로 남기고 중단합니다.

수거함을 저울 위에 고정하고 **변경된 높이에 맞는 릴리즈 자세를 확인한 뒤**, 같은
판정을 실제 로봇 루프에 연결할 수 있습니다. 아래 명령은 로봇을 움직입니다.

```bash
python run.py --config configs/base.yaml --grasp-detector "$grasp_detector"
```

목적지 수거함 아래 저울에서, 파지 전 기준보다 임계값 이상 증가한 첫 보고를 도착으로 판정합니다.
자동 실행은 사후 측정을 다음 촬영·추론과, 사전 측정을 접근 이동과 병행합니다.
집게를 닫기 전에는 사전 측정 완료를 확인합니다. 저울의 잠정 도착 감지율과
로봇의 이송 완료 횟수를 구분하며, 물체 개수·최종 GSR/DR는 아직 확정하지 않습니다.
판정 범위·실행 분모·재생 방법은 [예비 실험 안내](docs/guide.md#목적지-도착-감지-예비-실험)를 참고하세요.
