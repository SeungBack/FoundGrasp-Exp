#!/usr/bin/env python3
"""물체 등록 없이 저울의 목적지 도착 감지를 점검합니다. 로봇은 연결하지 않습니다.

  python scripts/check_delivery.py --min-increase-g 5
  python scripts/check_delivery.py --min-increase-g 5 --trials 3
  python scripts/check_delivery.py --min-increase-g 5 --positive-detection first_increase
  python scripts/check_delivery.py --min-increase-g 1 --threshold-rule direct --positive-detection first_increase
  python scripts/check_delivery.py --min-increase-g 5 --replay scale.jsonl

5g은 명령 예시이며 검증된 성공 판정 임계값이 아닙니다.
이 도구는 수동 투입 시험으로, 파지 성공률(GSR)이나 DR을 계산하지 않습니다.
"""
import argparse
from dataclasses import asdict
from datetime import datetime
import math
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from efg.delivery import DeliveryPilot
from efg.scale import ReplayScale, ScaleError, StabilityConfig


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('유한한 양수여야 합니다')
    return value


def nonnegative(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError('유한한 0 이상의 수여야 합니다')
    return value


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError('양의 정수여야 합니다')
    return result


def _continue(prompt):
    try:
        return input(prompt).strip().lower() not in {'q', 'quit', 'exit'}
    except EOFError:
        return False


def _print_result(record):
    detected = record['delivery_detected']
    label = ('도착 감지' if detected is True else
             '감지되지 않음' if detected is False else '판정 보류')
    delta = record.get('delta_g')
    weight = '무게 변화 미측정' if delta is None else f'무게 변화 {delta:+.3f} g'
    print(f'{label} · {weight} · {record.get("reason") or "완료"}', flush=True)
    if detected is False:
        print('임계값 이상의 증가가 감지되지 않았습니다. 물체 미도착을 확정한 결과는 아닙니다.',
              flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--min-increase-g', type=positive, required=True,
                        help='시험할 최소 무게 증가(g); 물체·환경에 맞게 검증 필요')
    parser.add_argument('--positive-detection', choices=('stable', 'first_increase'), default='stable',
                        help='양성 판정: 안정 무게(stable, 기본) 또는 최초 증가 보고(first_increase)')
    parser.add_argument('--threshold-rule', choices=('direct', 'resolution_band'), default='resolution_band',
                        help='임계값 비교: 측정 차이(direct) 또는 눈금 범위(resolution_band, 기본)')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--device', help='DYMO /dev/hidrawN (생략 시 자동 탐색)')
    source.add_argument('--replay', type=Path,
                        help='원시 저울 JSONL의 연속 전후 구간을 선택 모드로 재생 (파지 이력 재현 아님)')
    parser.add_argument('--trials', type=positive_int,
                        help='시험 횟수 (실장치: q까지 반복, 재생: 기본 1회)')
    parser.add_argument('--timeout', type=positive, default=10.,
                        help='전후 무게 판정 각각의 대기 한도 (기본 10초)')
    parser.add_argument('--outdir', type=Path, help='결과 폴더 (기본 outputs/delivery/한국시간)')
    parser.add_argument('--window-s', type=positive, help='안정 구간 길이 (기본 1초)')
    parser.add_argument('--tolerance-g', type=nonnegative, help='안정 구간 허용 범위 (기본 2g)')
    parser.add_argument('--min-samples', type=int, help='안정 구간 최소 표본 수 (기본 3)')
    parser.add_argument('--max-gap-s', type=positive, help='최대 수신 간격 (기본 1.5초)')
    args = parser.parse_args(argv)
    overrides = {key: getattr(args, key) for key in
                 ('window_s', 'tolerance_g', 'min_samples', 'max_gap_s')
                 if getattr(args, key) is not None}
    try:
        stability = StabilityConfig(**overrides)
    except ValueError as exc:
        parser.error(str(exc))

    outdir = args.outdir
    if outdir is None:
        stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
        outdir = Path(__file__).resolve().parents[1] / 'outputs/delivery' / stamp
    trials = args.trials if args.trials is not None else (1 if args.replay else None)
    try:
        reader = None
        if args.replay:
            reader = ReplayScale(args.replay)
            # Read metadata before constructing the pilot, preserving the original
            # stability settings unless the command explicitly overrides them.
            with reader:
                if not reader.complete:
                    raise ScaleError('중단된 원시 로그입니다: 종료 기록이 없어 시험에 사용할 수 없습니다.')
                stability = StabilityConfig(**(asdict(reader.recorded_stability) | overrides))
            pairing = ('연속 안정 구간을 전후 쌍으로 사용합니다.' if args.positive_detection == 'stable'
                       else '연속 로그 구간에서 안정 기준 무게와 최초 증가 보고를 전후 쌍으로 사용합니다.')
            print(f'로그 재생: {args.replay} · {pairing}', flush=True)
            print('이 재생의 구간 경계는 시험용이며 실제 파지 시점·결과를 복원하지 않습니다.', flush=True)
        else:
            print('목적지 수거함을 저울 위에 놓고 시험 중 위치를 유지하세요. HOLD를 해제하고 단위를 유지하세요.',
                  flush=True)
            print('안정 무게 측정 중에는 저울·수거함에 손이나 다른 물체가 닿지 않도록 하세요.', flush=True)
            print('매 시험에 물체를 한 개 이상 추가하거나, 아무것도 추가하지 않아도 됩니다. 물체 등록은 필요 없습니다.',
                  flush=True)
        print('수동 도착 감지 시험 · GSR/DR 미산출', flush=True)
        print(f'양성 판정 모드: {args.positive_detection}', flush=True)
        print(f'임계값 비교: {args.threshold_rule} · {args.min_increase_g:g} g', flush=True)
        settings = {'min_increase_g': args.min_increase_g, 'timeout_s': args.timeout,
                    'device': args.device, 'stability': asdict(stability),
                    'positive_detection': args.positive_detection,
                    'threshold_rule': args.threshold_rule}
        with DeliveryPilot(settings, outdir, source='manual', reader=reader) as pilot:
            count = 0
            while trials is None or count < trials:
                if not args.replay and not _continue('\nEnter: 기준 무게 측정 / q: 종료 > '):
                    break
                print(f'시험 {count + 1}: 기준 무게 측정 중...', flush=True)
                pilot.begin(metadata={'manual_trial': count + 1,
                                      'replay_path': str(args.replay) if args.replay else None,
                                      'pairing': ('successive_stable_windows' if args.positive_detection == 'stable'
                                                  else 'successive_baseline_and_first_increase')
                                                 if args.replay else 'operator_prompt',
                                      'positive_detection': args.positive_detection,
                                      'threshold_rule': args.threshold_rule})
                if not args.replay and not _continue(
                        '물체를 추가하거나 그대로 두고, 손을 뗀 뒤 Enter / q: 이 시험 취소 > '):
                    pilot.finish('manual', reason='operator_cancelled_before_deposit', measure=False)
                    break
                # These events acknowledge the operator's manual step; source=manual
                # ensures it cannot become a robot grasp or enter an official GSR.
                pilot.close_event('requested')
                pilot.close_event('acknowledged', True)
                print('도착 후 안정 무게 측정 중...' if args.positive_detection == 'stable' else
                      '도착 후 첫 임계값 이상 증가 보고 대기 중...', flush=True)
                record = pilot.finish('manual', measure=True)
                _print_result(record)
                count += 1
                if record['delivery_detected'] is None:
                    raise ScaleError('도착 판정 보류: 저울·수거함 상태와 임계값을 확인한 뒤 새 시험을 시작하세요.')
            print(pilot.summary_text(), flush=True)
        print(f'시험 기록: {outdir}', flush=True)
        return 0
    except KeyboardInterrupt:
        print('\n시험 중단. 진행 중이던 시험은 완료된 도착 판정으로 집계하지 않습니다.', flush=True)
        print(f'시험 기록: {outdir}', flush=True)
        return 130
    except (ScaleError, OSError, ValueError) as exc:
        print(f'도착 감지 시험 실패: {exc}', file=sys.stderr, flush=True)
        print(f'기록 저장 위치: {outdir}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
