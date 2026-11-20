#!/usr/bin/env python3
"""Measure M25 report timing, optionally testing HID idle rates and restoring them.

No robot connection. Default mode only reads HID input. --inspect-idle and
--idle-ms need USB control access (normally sudo), but never detach the driver.
--exclusive-usb temporarily detaches only the M25 interface, uses libusb for
both input and control, then restores the kernel driver on exit. SET_IDLE
changes duplicate-report timing, not necessarily physical sampling.

  python scripts/check_scale_rate.py --seconds 10
  sudo python3 scripts/check_scale_rate.py --exclusive-usb --seconds 10 --idle-ms 100 --idle-ms 20
"""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import signal
import statistics
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from efg.scale import DymoScale, ScaleError, ScaleTimeout, utc_now  # noqa: E402
from efg.scale_usb import DymoIdleControl, DymoUsbProbe  # noqa: E402


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('유한한 양수여야 합니다')
    return value


def idle_ms(value):
    try:
        value = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError('4의 배수인 정수 ms가 필요합니다') from None
    if not 0 <= value <= 1020 or value % 4:
        raise argparse.ArgumentTypeError('0~1020ms 범위의 4의 배수여야 합니다')
    return value


def _intervals(values):
    if not values:
        return None
    ordered = sorted(values)
    return dict(min=min(values), median=statistics.median(values),
                p95=ordered[math.ceil(.95 * len(ordered)) - 1], max=max(values))


def summarize(samples, elapsed_s):
    """Receipt intervals only: without external event timing these are not latency."""
    pairs = list(zip(samples, samples[1:]))
    intervals = [(b.monotonic_s - a.monotonic_s) * 1000 for a, b in pairs]
    valid_pairs = [(a, b) for a, b in pairs
                   if a.weight_g is not None and b.weight_g is not None
                   and (a.unit_code, a.exponent) == (b.unit_code, b.exponent)]
    changes = [(a, b) for a, b in valid_pairs if a.weight_g != b.weight_g]
    valid = [s for s in samples if s.weight_g is not None]
    return dict(reports=len(samples), valid_reports=len(valid),
                invalid_reports=len(samples) - len(valid), elapsed_s=elapsed_s,
                observed_report_hz=((len(samples) - 1) /
                                    (samples[-1].monotonic_s - samples[0].monotonic_s)
                                    if len(samples) > 1 else None),
                interval_ms=_intervals(intervals),
                identical_payload_pairs=sum(a.raw_hex == b.raw_hex for a, b in pairs),
                adjacent_pairs=len(pairs), weight_change_pairs=len(changes),
                interval_ms_when_weight_changes=_intervals(
                    [(b.monotonic_s - a.monotonic_s) * 1000 for a, b in changes]),
                distinct_weights_g=sorted({s.weight_g for s in valid}),
                statuses=dict(Counter(s.status.name for s in samples)),
                physical_response_latency_s=None)


def capture(reader, seconds, phase, emit):
    discarded = reader.discard_pending()
    start = reader.now()
    emit('phase_begin', phase=phase, discarded_reports=discarded, monotonic_s=start)
    print(f'[{phase}] {seconds:g}초 수집 중 — 무게 변화 시험 시 물체를 올렸다 내리세요.', flush=True)
    samples = []
    while reader.now() < start + seconds:
        remaining = start + seconds - reader.now()
        if remaining <= 0:
            break
        try:
            sample = reader.read(min(.25, remaining))
        except ScaleTimeout:
            continue
        samples.append(sample)
        emit('sample', **{k: v for k, v in sample.to_record().items() if k != 'type'}, phase=phase)
    summary = summarize(samples, reader.now() - start)
    emit('phase_result', phase=phase, summary=summary)
    interval = summary['interval_ms']
    timing = '간격 계산 불가' if interval is None else f"중앙 간격 {interval['median']:.2f}ms"
    print(f"[{phase}] 보고 {summary['reports']}개 · 유효 {summary['valid_reports']}개 · "
          f"{timing} · 무게 변화 {summary['weight_change_pairs']}회", flush=True)
    return dict(phase=phase, **summary)


def run_benchmark(reader, controller, seconds, requested_ms, emit):
    """The original idle value must be readable before any SET_IDLE is attempted."""
    original = controller.get_idle() if controller is not None else None
    if controller is not None:
        emit('original_idle', ticks=original, idle_ms=original * 4,
             usb_path=str(controller.usb_path), interface=controller.interface)
        print(f'기존 HID idle: {original * 4}ms (0은 변화 시 보고)', flush=True)
    results = []
    restore_required = False
    try:
        baseline = capture(reader, seconds, 'original', emit)
        results.append(baseline)
        if baseline['valid_reports'] == 0:
            raise ScaleError('유효 무게가 없습니다. 저울 전원/LCD/HOLD를 확인하세요.')
        if requested_ms and baseline['invalid_reports']:
            raise ScaleError('기준 구간에 유효하지 않은 무게가 있어 idle을 변경하지 않습니다. 저울 상태를 확인하세요.')
        for index, milliseconds in enumerate(requested_ms):
            # Mark before the transfer: a failed USB request may still have
            # reached the device. Always try to restore it in that case too.
            restore_required = True
            emit('idle_request', requested_ms=milliseconds)
            controller.set_idle(milliseconds // 4)
            readback = controller.get_idle()
            emit('idle_readback', requested_ms=milliseconds, readback_ms=readback * 4,
                 matches_request=readback * 4 == milliseconds)
            if readback * 4 != milliseconds:
                print(f'요청 {milliseconds}ms / 읽힌 설정 {readback * 4}ms: 요청 적용 미확인', flush=True)
            result = capture(reader, seconds, f'test{index + 1}_{milliseconds}ms', emit)
            result.update(requested_idle_ms=milliseconds, readback_idle_ms=readback * 4)
            results.append(result)
            if result['valid_reports'] == 0 or result['invalid_reports']:
                raise ScaleError('시험 중 유효하지 않은 무게가 있습니다. 원래 idle 설정으로 복원합니다.')
    finally:
        if restore_required:
            try:
                controller.set_idle(original)
                actual = controller.get_idle()
                if actual != original:
                    raise ScaleError(f'idle 복원 확인 실패: 원래 {original * 4}ms / 현재 {actual * 4}ms')
                emit('idle_restored', ticks=actual, idle_ms=actual * 4)
                print(f'원래 HID idle {actual * 4}ms 복원 확인', flush=True)
            except BaseException as exc:
                # Do not report success when restoration itself failed.
                emit('idle_restore_error', error_type=type(exc).__name__, message=str(exc))
                print('idle 복원 실패 — 원래 설정 복원을 확인하기 전 로봇 시험을 재개하지 마세요.',
                      file=sys.stderr, flush=True)
                raise
    if restore_required:
        restored = capture(reader, seconds, 'restored', emit)
        results.append(restored)
        if restored['valid_reports'] == 0:
            raise ScaleError('idle은 복원됐지만 유효 무게가 없습니다. 저울 전원을 확인하세요.')
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', help='DYMO /dev/hidrawN (생략 시 자동 탐색)')
    parser.add_argument('--seconds', type=positive, default=10., help='단계별 수집 시간')
    parser.add_argument('--inspect-idle', action='store_true', help='GET_IDLE만 읽고 원래 설정에서 수집')
    parser.add_argument('--exclusive-usb', action='store_true',
                        help='진단 동안 M25 HID 드라이버를 분리하고 종료 시 복구 (다른 저울 프로그램 정지 필요)')
    parser.add_argument('--idle-ms', type=idle_ms, action='append', default=[],
                        help='시험할 HID idle(ms), 반복 지정 가능. 마지막에 원래 값 복원')
    parser.add_argument('--outdir', type=Path, help='새 로그 폴더 (기존 폴더 사용 불가)')
    args = parser.parse_args(argv)
    if args.exclusive_usb and not (args.inspect_idle or args.idle_ms):
        parser.error('--exclusive-usb에는 --inspect-idle 또는 --idle-ms가 필요합니다')
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
    outdir = args.outdir or ROOT / 'outputs' / 'scale_rate' / stamp
    outdir.mkdir(parents=True, exist_ok=False)
    print(f'기록: {outdir}', flush=True)
    print('보고 빈도와 실제 무게 갱신 속도는 다릅니다. 자동 성공 판정 설정은 변경하지 않습니다.', flush=True)
    exit_code, phases, error = 0, [], None
    previous_term = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        with (outdir / 'events.jsonl').open('x', encoding='utf-8') as stream:
            def emit(kind, **data):
                record = {'type': kind, 'timestamp_utc': utc_now(), **data}
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                if kind == 'phase_result':
                    # Preserve completed phases even if a later test/restore
                    # fails before run_benchmark can return its whole result.
                    phases.append(dict(phase=data['phase'], **data['summary']))

            emit('session', requested_idle_ms=args.idle_ms, seconds_per_phase=args.seconds,
                 exclusive_usb=args.exclusive_usb,
                 physical_response_latency='not_measured_no_external_event_timestamps')
            try:
                if args.exclusive_usb:
                    print('M25 독점 진단: HID 드라이버를 잠시 분리하며 종료 시 복구합니다.', flush=True)
                    with DymoUsbProbe(args.device) as probe:
                        phases = run_benchmark(probe, probe, args.seconds, args.idle_ms, emit)
                    emit('exclusive_probe_closed',
                         note='Idle readback precedes driver reattachment; the driver may apply its own defaults.')
                    print('M25 독점 진단 종료 · USB 인터페이스 정리 완료', flush=True)
                else:
                    with DymoScale(args.device) as reader:
                        if args.inspect_idle or args.idle_ms:
                            with DymoIdleControl(reader.device.path) as controller:
                                phases = run_benchmark(reader, controller, args.seconds, args.idle_ms, emit)
                        else:
                            phases = run_benchmark(reader, None, args.seconds, [], emit)
            except KeyboardInterrupt:
                exit_code, error = 130, 'user_stop'
            except (ScaleError, OSError) as exc:
                exit_code, error = 1, str(exc)
                print(f'점검 실패: {exc}', file=sys.stderr, flush=True)
                emit('error', error_type=type(exc).__name__, message=str(exc))
            finally:
                emit('end', exit_code=exit_code, error=error)
    finally:
        signal.signal(signal.SIGTERM, previous_term)
    (outdir / 'summary.json').write_text(json.dumps(
        dict(exit_code=exit_code, error=error, phases=phases,
             physical_response_latency_s=None), ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8')
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
