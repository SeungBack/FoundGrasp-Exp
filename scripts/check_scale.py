#!/usr/bin/env python3
"""DYMO M25 전용 읽기 점검. 로봇·그리퍼·카메라를 연결하지 않습니다.

  python scripts/check_scale.py --list
  python scripts/check_scale.py --seconds 30
  python scripts/check_scale.py --stable --timeout 10
  python scripts/check_scale.py --replay outputs/scale/example.jsonl
"""
import argparse
from dataclasses import asdict
from datetime import datetime
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from efg.scale import (DymoScale, ReplayScale, ReplayFinished, ScaleError, ScaleLog,
                       ScaleTimeout, StabilityConfig, StabilityTracker, discover_scales, utc_now)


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--list', action='store_true', help='장치와 현재 읽기 권한 표시')
    source.add_argument('--device', help='특정 DYMO /dev/hidrawN (생략 시 자동 탐색)')
    source.add_argument('--replay', type=Path, help='JSONL 원시 로그를 시간 간격을 보존해 빠르게 재생')
    parser.add_argument('--seconds', type=positive, help='점검 시간 (실장치 기본 10초, 재생 기본 전체)')
    parser.add_argument('--stable', action='store_true', help='첫 안정 무게를 얻고 종료')
    parser.add_argument('--timeout', type=positive, default=10., help='안정값 전체 대기 한도 (기본 10초)')
    parser.add_argument('--read-timeout', type=positive, default=2., help='새 보고 수신 한도 (기본 2초)')
    parser.add_argument('--window-s', type=positive, help='안정 구간 길이 (실장치 기본 1초)')
    parser.add_argument('--tolerance-g', type=nonnegative, help='구간 최대-최소 허용값 (실장치 기본 2g)')
    parser.add_argument('--min-samples', type=int, help='안정 구간 최소 표본 수 (실장치 기본 3)')
    parser.add_argument('--max-gap-s', type=positive, help='안정 구간 내 최대 수신 간격 (실장치 기본 1.5초)')
    parser.add_argument('--log', type=Path, help='JSONL 저장 경로. 실장치는 생략 시 outputs/scale/에 저장')
    args = parser.parse_args(argv)
    overrides = {key: getattr(args, key) for key in
                 ('window_s', 'tolerance_g', 'min_samples', 'max_gap_s')
                 if getattr(args, key) is not None}
    try:
        stability = StabilityConfig(**overrides)
    except ValueError as exc:
        parser.error(str(exc))
    if args.list:
        try:
            devices = discover_scales()
            for device in devices:
                print(f'{device.path}  {device.vendor_id:04x}:{device.product_id:04x}  '
                      f'{device.name}  읽기={"가능" if os.access(device.path, os.R_OK) else "권한 필요"}')
            if not devices:
                print('DYMO M25가 없습니다. USB 연결과 저울 전원을 확인하세요.', file=sys.stderr)
            return 0 if devices else 1
        except ScaleError as exc:
            print(f'저울 탐색 실패: {exc}', file=sys.stderr)
            return 1

    reader = ReplayScale(args.replay) if args.replay else DymoScale(args.device)
    log = None
    result = 0
    reason = 'completed'
    stable_result = None
    count = valid_count = 0
    last_print = None
    tracker = StabilityTracker(stability)

    def record_sample(sample):
        nonlocal count, valid_count, last_print
        count += 1
        valid_count += sample.weight_g is not None
        if log is not None:
            log.sample(sample)
        stable = tracker.add(sample)
        if last_print is None or sample.monotonic_s - last_print >= .5:
            weight = '유효 무게 없음' if sample.weight_g is None else f'{sample.weight_g:.3f} g'
            state = '구간 안정' if stable else '구간 확인 중'
            status = sample.status.name
            if sample.invalid_reason:
                status += f'/{sample.invalid_reason}'
            print(f'{weight:>18}  {status:<20}  {state}', flush=True)
            last_print = sample.monotonic_s

    try:
        with reader:
            if args.replay:
                print(f'로그 재생: {args.replay} (실제 장치 사용 안 함)', flush=True)
                stability = StabilityConfig(**(asdict(reader.recorded_stability) | overrides))
                tracker = StabilityTracker(stability)
                if not reader.complete:
                    print('주의: 종료 기록이 없는 중단된 로그입니다. 앞부분의 표본만 보존되어 있습니다.',
                          file=sys.stderr, flush=True)
            else:
                print(f'저울 연결: {reader.device.name} ({reader.device.path})', flush=True)
                print('읽기 전용 · HOLD 해제 · 안정 조건은 실험 판정 임계값이 아닙니다.', flush=True)
            log_path = args.log
            if log_path is None and not args.replay:
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                log_path = Path(__file__).resolve().parents[1] / 'outputs/scale' / f'{stamp}.jsonl'
            if log_path is not None:
                log = ScaleLog(log_path, source=str(args.replay) if args.replay else 'hidraw',
                               device=None if args.replay else reader.device, stability=stability,
                               monotonic_s=reader.now())
                print(f'원시 로그: {log_path}', flush=True)
            if args.stable:
                stable_result = reader.read_stable(args.timeout, config=stability, on_sample=record_sample)
                print(f'안정 무게: {stable_result.weight_g:.3f} g · '
                      f'범위 {stable_result.spread_g:.3f} g · {stable_result.samples}표본', flush=True)
            else:
                duration = args.seconds if args.seconds is not None else (math.inf if args.replay else 10.)
                deadline = reader.now() + duration
                while reader.now() < deadline:
                    remaining = deadline - reader.now()
                    if remaining <= 0:
                        break
                    try:
                        sample = reader.read(min(args.read_timeout, remaining))
                    except ReplayFinished:
                        reason = 'replay_finished'
                        break
                    except ScaleTimeout:
                        if remaining < args.read_timeout and count:
                            break  # Requested observation interval has ended.
                        raise
                    record_sample(sample)
                if not valid_count:
                    raise ScaleError('유효한 무게 표본이 없습니다. 상태와 원시 로그를 확인하세요.')
            print(f'점검 종료: 수신 {count}표본 · 유효 무게 {valid_count}표본', flush=True)
    except KeyboardInterrupt:
        result, reason = 130, 'user_stop'
        print('\n저울 점검 중단', flush=True)
    except (ScaleError, OSError) as exc:
        result, reason = 1, 'error'
        print(f'저울 점검 실패: {exc}', file=sys.stderr, flush=True)
        if log is not None:
            log.write({'type': 'error', 'error_type': type(exc).__name__, 'message': str(exc),
                       'timestamp_utc': utc_now(), 'monotonic_s': reader.now(),
                       'raw_hex': getattr(exc, 'raw_hex', None)})
    finally:
        if log is not None:
            try:
                log.write({'type': 'end', 'reason': reason, 'exit_code': result, 'samples': count,
                           'timestamp_utc': utc_now(), 'monotonic_s': reader.now(),
                           'stable_weight': asdict(stable_result) if stable_result is not None else None})
            finally:
                log.close()
    return result


if __name__ == '__main__':
    raise SystemExit(main())
