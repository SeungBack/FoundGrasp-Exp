"""Report cadence experiments: synthetic clocks and controllers, never USB I/O."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from efg.scale import ScaleError, ScaleTimeout, decode_report
from scripts import check_scale_rate as rate


def sample(at, value=100, *, unit=2, exponent=0):
    raw = bytes([3, 4 if unit else 2, unit, exponent & 255]) + value.to_bytes(2, 'little')
    return decode_report(raw, monotonic_s=at, timestamp_utc='2026-11-20T00:00:00+00:00')


class Reader:
    """Advance exactly to a report's receipt time or the requested timeout."""
    def __init__(self, samples=()):
        self.samples = list(samples)
        self.clock = 0.
        self.discards = 0
        self.closed = False
        self.device = SimpleNamespace(path='/dev/hidraw-test')

    def now(self):
        return self.clock

    def discard_pending(self):
        self.discards += 1
        return 7

    def read(self, timeout):
        assert timeout > 0
        deadline = self.clock + timeout
        if self.samples and self.samples[0].monotonic_s <= deadline:
            result = self.samples.pop(0)
            self.clock = result.monotonic_s
            return result
        self.clock = deadline
        raise ScaleTimeout('synthetic silence')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True


class Controller:
    usb_path = Path('/dev/bus/usb/test')
    interface = 0

    def __init__(self, *, get_results=None, set_failure=None):
        self.ticks = 250
        self.calls = []
        self.get_results = iter(get_results) if get_results is not None else None
        self.set_failure = set_failure
        self.closed = False

    def get_idle(self):
        self.calls.append(('get',))
        result = next(self.get_results) if self.get_results is not None else self.ticks
        if isinstance(result, BaseException):
            raise result
        return result

    def set_idle(self, ticks):
        self.calls.append(('set', ticks))
        self.ticks = ticks
        if self.set_failure is not None:
            error, self.set_failure = self.set_failure, None
            raise error

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True


class ExclusiveProbe(Reader, Controller):
    """A single exclusive resource supplies reports and idle control."""
    def __init__(self, *, close_error=None):
        Reader.__init__(self)
        Controller.__init__(self)
        self.close_error = close_error
        self.entered = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *_):
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def recorder():
    events = []
    return events, lambda kind, **data: events.append(dict(type=kind, **data))


def fake_capture(monkeypatch, *, failure_phase=None, error=None, valid_reports=2, invalid_reports=0):
    calls = []

    def capture(reader, seconds, phase, emit):
        calls.append(phase)
        if phase == failure_phase:
            raise error
        result = dict(valid_reports=valid_reports, invalid_reports=invalid_reports)
        emit('phase_result', phase=phase, summary=result)
        return dict(phase=phase, **result)

    monkeypatch.setattr(rate, 'capture', capture)
    return calls


def test_invalid_baseline_blocks_idle_mutation_even_with_earlier_valid_weight(monkeypatch):
    fake_capture(monkeypatch, valid_reports=2, invalid_reports=1)
    controller = Controller()
    _, emit = recorder()
    with pytest.raises(ScaleError, match='idle을 변경하지 않습니다'):
        rate.run_benchmark(None, controller, 1, [100], emit)
    assert controller.calls == [('get',)]


def test_summary_separates_receipt_cadence_changes_units_and_invalid_reports():
    readings = [sample(0), sample(.1), sample(.5, 105), sample(.7, 0, unit=0),
                sample(1.7, 105), sample(2.7, 37, unit=11, exponent=-1),
                sample(2.9, 38, unit=11, exponent=-1)]
    result = rate.summarize(readings, 3)
    assert result['reports'] == 7
    assert result['valid_reports'] == 6
    assert result['invalid_reports'] == 1
    assert result['identical_payload_pairs'] == 1
    assert result['adjacent_pairs'] == 6
    assert result['weight_change_pairs'] == 2  # No bridging invalid samples or unit changes.
    assert result['interval_ms']['max'] == pytest.approx(1000)
    assert result['interval_ms_when_weight_changes']['min'] == pytest.approx(200)
    assert result['interval_ms_when_weight_changes']['max'] == pytest.approx(400)
    assert result['observed_report_hz'] == pytest.approx(6 / 2.9)
    assert result['physical_response_latency_s'] is None


@pytest.mark.parametrize('readings', [[], [sample(.1, 0, unit=0)],
                                     [sample(.1, 0, unit=0), sample(.2, 0, unit=0)]])
def test_invalid_or_absent_weight_cannot_claim_measurement_latency(readings):
    result = rate.summarize(readings, 1)
    assert result['valid_reports'] == 0
    assert result['weight_change_pairs'] == 0
    assert result['distinct_weights_g'] == []
    assert result['physical_response_latency_s'] is None


def test_capture_handles_silence_then_reports_and_stops_at_deadline():
    reader = Reader([sample(.3), sample(.45, 110), sample(2, 120)])
    events, emit = recorder()
    result = rate.capture(reader, .6, 'probe', emit)
    assert reader.now() == pytest.approx(.6)
    assert reader.discards == 1
    assert result['reports'] == 2
    assert result['weight_change_pairs'] == 1
    assert events[0]['discarded_reports'] == 7
    assert [e['type'] for e in events] == ['phase_begin', 'sample', 'sample', 'phase_result']
    assert all(e['phase'] == 'probe' for e in events)
    assert events[1]['raw_hex'] == sample(.3).raw_hex
    assert result['physical_response_latency_s'] is None


def test_capture_boundary_crossed_between_clock_reads_does_not_read_negative_timeout():
    reader = Reader()
    times = iter([0., .099, .101, .101])
    reader.now = lambda: next(times)
    reader.read = lambda *_: pytest.fail('Deadline has already elapsed')
    result = rate.capture(reader, .1, 'short', lambda *_a, **_k: None)
    assert result['reports'] == 0


def test_requested_rates_are_bracketed_by_get_original_and_verified_restore(monkeypatch):
    phases = fake_capture(monkeypatch)
    controller = Controller()
    events, emit = recorder()
    results = rate.run_benchmark(None, controller, .5, [100, 20], emit)
    assert controller.calls == [('get',), ('set', 25), ('get',), ('set', 5), ('get',),
                                ('set', 250), ('get',)]
    assert phases == ['original', 'test1_100ms', 'test2_20ms', 'restored']
    assert [r['phase'] for r in results] == phases
    assert results[1]['readback_idle_ms'] == 100
    assert next(e for e in events if e['type'] == 'idle_restored')['idle_ms'] == 1000


def test_unsupported_original_get_never_changes_setting_or_starts_capture(monkeypatch):
    phases = fake_capture(monkeypatch)
    controller = Controller(get_results=[ScaleError('GET_IDLE unsupported')])
    with pytest.raises(ScaleError, match='GET_IDLE unsupported'):
        rate.run_benchmark(None, controller, 1, [100], lambda *_a, **_k: None)
    assert controller.calls == [('get',)]
    assert phases == []


@pytest.mark.parametrize('error', [ScaleError('capture lost'), KeyboardInterrupt()])
def test_capture_failure_or_interrupt_restores_original(monkeypatch, error):
    phases = fake_capture(monkeypatch, failure_phase='test1_100ms', error=error)
    controller = Controller()
    events, emit = recorder()
    with pytest.raises(type(error)):
        rate.run_benchmark(None, controller, 1, [100, 20], emit)
    assert controller.calls == [('get',), ('set', 25), ('get',), ('set', 250), ('get',)]
    assert phases == ['original', 'test1_100ms']
    assert events[-1]['type'] == 'idle_restored'


@pytest.mark.parametrize('error', [ScaleError('SET timeout'), KeyboardInterrupt()])
def test_set_failure_still_restores_since_request_may_have_reached_device(monkeypatch, error):
    fake_capture(monkeypatch)
    controller = Controller(set_failure=error)
    events, emit = recorder()
    with pytest.raises(type(error)):
        rate.run_benchmark(None, controller, 1, [100], emit)
    assert controller.calls == [('get',), ('set', 25), ('set', 250), ('get',)]
    assert events[-1]['type'] == 'idle_restored'


def test_readback_failure_after_set_restores(monkeypatch):
    fake_capture(monkeypatch)
    controller = Controller(get_results=[250, ScaleError('readback lost'), 250])
    events, emit = recorder()
    with pytest.raises(ScaleError, match='readback lost'):
        rate.run_benchmark(None, controller, 1, [100], emit)
    assert controller.calls[-2:] == [('set', 250), ('get',)]
    assert events[-1]['type'] == 'idle_restored'


def test_restore_readback_mismatch_is_failure_not_success(monkeypatch, capsys):
    phases = fake_capture(monkeypatch)
    controller = Controller(get_results=[250, 25, 5])
    events, emit = recorder()
    with pytest.raises(ScaleError, match='복원 확인 실패'):
        rate.run_benchmark(None, controller, 1, [100], emit)
    assert phases == ['original', 'test1_100ms']
    assert events[-1]['type'] == 'idle_restore_error'
    assert not any(e['type'] == 'idle_restored' for e in events)
    assert 'idle 복원 실패' in capsys.readouterr().err


def test_unapplied_request_is_recorded_with_actual_readback(monkeypatch, capsys):
    fake_capture(monkeypatch)
    controller = Controller(get_results=[250, 250, 250])
    events, emit = recorder()
    result = rate.run_benchmark(None, controller, 1, [100], emit)
    assert result[1]['requested_idle_ms'] == 100
    assert result[1]['readback_idle_ms'] == 1000
    readback = next(e for e in events if e['type'] == 'idle_readback')
    assert readback['matches_request'] is False
    assert '요청 적용 미확인' in capsys.readouterr().out


def test_no_valid_baseline_prevents_any_set(monkeypatch):
    fake_capture(monkeypatch, valid_reports=0)
    controller = Controller()
    with pytest.raises(ScaleError, match='유효 무게가 없습니다'):
        rate.run_benchmark(None, controller, 1, [100], lambda *_a, **_k: None)
    assert controller.calls == [('get',)]


def test_main_read_only_mode_never_opens_control_and_persists_samples(tmp_path, monkeypatch):
    reader = Reader([sample(.1), sample(.2, 110)])
    monkeypatch.setattr(rate, 'DymoScale', lambda _device: reader)
    monkeypatch.setattr(rate, 'DymoIdleControl', lambda *_: pytest.fail('Control not requested'))
    monkeypatch.setattr(rate, 'DymoUsbProbe', lambda *_: pytest.fail('Exclusive USB not requested'))
    outdir = tmp_path / 'read_only'
    assert rate.main(['--seconds', '.3', '--outdir', str(outdir)]) == 0
    summary = json.loads((outdir / 'summary.json').read_text())
    events = [json.loads(line) for line in (outdir / 'events.jsonl').read_text().splitlines()]
    assert summary['phases'][0]['reports'] == 2
    assert summary['physical_response_latency_s'] is None
    assert events[-1]['type'] == 'end'
    assert events[-1]['exit_code'] == 0
    assert reader.closed


def test_main_interrupt_restores_and_records_nonzero_exit(tmp_path, monkeypatch):
    reader, controller = Reader(), Controller()
    monkeypatch.setattr(rate, 'DymoScale', lambda _device: reader)
    monkeypatch.setattr(rate, 'DymoIdleControl', lambda _device: controller)
    fake_capture(monkeypatch, failure_phase='test1_100ms', error=KeyboardInterrupt())
    outdir = tmp_path / 'interrupted'
    assert rate.main(['--idle-ms', '100', '--outdir', str(outdir)]) == 130
    events = [json.loads(line) for line in (outdir / 'events.jsonl').read_text().splitlines()]
    assert any(e['type'] == 'idle_restored' for e in events)
    assert events[-1]['exit_code'] == 130
    summary = json.loads((outdir / 'summary.json').read_text())
    assert summary['error'] == 'user_stop'
    assert [phase['phase'] for phase in summary['phases']] == ['original']
    assert reader.closed and controller.closed


def test_main_restore_failure_persists_completed_phases_and_fails(tmp_path, monkeypatch):
    reader = Reader()
    controller = Controller(get_results=[250, 25, 5])
    monkeypatch.setattr(rate, 'DymoScale', lambda _device: reader)
    monkeypatch.setattr(rate, 'DymoIdleControl', lambda _device: controller)
    fake_capture(monkeypatch)
    outdir = tmp_path / 'restore_failed'
    assert rate.main(['--idle-ms', '100', '--outdir', str(outdir)]) == 1
    summary = json.loads((outdir / 'summary.json').read_text())
    assert '복원 확인 실패' in summary['error']
    assert [phase['phase'] for phase in summary['phases']] == ['original', 'test1_100ms']
    assert reader.closed and controller.closed


def test_main_inspect_only_reads_idle_without_setting_it(tmp_path, monkeypatch):
    reader, controller = Reader(), Controller()
    monkeypatch.setattr(rate, 'DymoScale', lambda _device: reader)
    monkeypatch.setattr(rate, 'DymoIdleControl', lambda _device: controller)
    monkeypatch.setattr(rate, 'DymoUsbProbe', lambda *_: pytest.fail('Exclusive USB not requested'))
    fake_capture(monkeypatch)
    outdir = tmp_path / 'inspect'
    assert rate.main(['--inspect-idle', '--outdir', str(outdir)]) == 0
    assert controller.calls == [('get',)]
    summary = json.loads((outdir / 'summary.json').read_text())
    assert [phase['phase'] for phase in summary['phases']] == ['original']


def test_exclusive_requires_explicit_idle_operation_before_opening_any_device(tmp_path, monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail('Invalid arguments must not open hardware')

    for name in ('DymoScale', 'DymoIdleControl', 'DymoUsbProbe'):
        monkeypatch.setattr(rate, name, unexpected)
    outdir = tmp_path / 'invalid_exclusive'
    with pytest.raises(SystemExit) as exc:
        rate.main(['--exclusive-usb', '--outdir', str(outdir)])
    assert exc.value.code == 2
    assert not outdir.exists()


@pytest.mark.parametrize('operation', [['--inspect-idle'], ['--idle-ms', '100']])
def test_exclusive_uses_one_probe_for_reports_and_control(tmp_path, monkeypatch, operation):
    probe = ExclusiveProbe()
    opened = []

    def open_probe(device=None, **_kwargs):
        opened.append(device)
        return probe

    monkeypatch.setattr(rate, 'DymoUsbProbe', open_probe)
    monkeypatch.setattr(rate, 'DymoScale', lambda *_: pytest.fail('No concurrent hidraw reader'))
    monkeypatch.setattr(rate, 'DymoIdleControl', lambda *_: pytest.fail('No second control handle'))
    original_run = rate.run_benchmark

    def run(reader, controller, *args):
        assert reader is probe and controller is probe
        return original_run(reader, controller, *args)

    monkeypatch.setattr(rate, 'run_benchmark', run)
    fake_capture(monkeypatch)
    outdir = tmp_path / 'exclusive'
    assert rate.main(['--exclusive-usb', '--device', '/dev/hidraw-test',
                      '--outdir', str(outdir), *operation]) == 0
    assert opened == ['/dev/hidraw-test']
    assert probe.entered == 1 and probe.closed
    if operation == ['--inspect-idle']:
        assert probe.calls == [('get',)]
    else:
        assert probe.calls == [('get',), ('set', 25), ('get',), ('set', 250), ('get',)]


def test_exclusive_cleanup_failure_never_reports_success(tmp_path, monkeypatch):
    probe = ExclusiveProbe(close_error=ScaleError('kernel driver reattach failed'))
    monkeypatch.setattr(rate, 'DymoUsbProbe', lambda *_a, **_k: probe)
    monkeypatch.setattr(rate, 'DymoScale', lambda *_: pytest.fail('No hidraw reader in exclusive mode'))
    monkeypatch.setattr(rate, 'DymoIdleControl', lambda *_: pytest.fail('No second control handle'))
    fake_capture(monkeypatch)
    outdir = tmp_path / 'cleanup_failed'
    assert rate.main(['--exclusive-usb', '--idle-ms', '100', '--outdir', str(outdir)]) == 1
    summary = json.loads((outdir / 'summary.json').read_text())
    events = [json.loads(line) for line in (outdir / 'events.jsonl').read_text().splitlines()]
    assert summary['exit_code'] == 1
    assert summary['error'] == 'kernel driver reattach failed'
    assert [phase['phase'] for phase in summary['phases']] == ['original', 'test1_100ms', 'restored']
    assert events[-1]['exit_code'] == 1
    assert any(event['type'] == 'idle_restored' for event in events)
    assert probe.closed


def test_exclusive_interrupt_restores_before_closing_probe(tmp_path, monkeypatch):
    probe = ExclusiveProbe()
    close_calls = []
    original_exit = ExclusiveProbe.__exit__

    def exit_probe(self, *args):
        close_calls.append(list(self.calls))
        return original_exit(self, *args)

    monkeypatch.setattr(ExclusiveProbe, '__exit__', exit_probe)
    monkeypatch.setattr(rate, 'DymoUsbProbe', lambda *_a, **_k: probe)
    monkeypatch.setattr(rate, 'DymoScale', lambda *_: pytest.fail('No hidraw reader in exclusive mode'))
    fake_capture(monkeypatch, failure_phase='test1_100ms', error=KeyboardInterrupt())
    outdir = tmp_path / 'exclusive_interrupt'
    assert rate.main(['--exclusive-usb', '--idle-ms', '100', '--outdir', str(outdir)]) == 130
    assert close_calls == [[('get',), ('set', 25), ('get',), ('set', 250), ('get',)]]
    assert probe.closed
    summary = json.loads((outdir / 'summary.json').read_text())
    assert summary['exit_code'] == 130
    assert summary['error'] == 'user_stop'


@pytest.mark.parametrize('flags', [['--idle-ms', '1'], ['--idle-ms', '1024'],
                                 ['--seconds', 'nan'], ['--seconds', '0']])
def test_invalid_arguments_rejected_before_device_open(flags, monkeypatch):
    monkeypatch.setattr(rate, 'DymoScale', lambda *_: pytest.fail('Unexpected hardware open'))
    with pytest.raises(SystemExit) as exc:
        rate.main(flags)
    assert exc.value.code == 2
