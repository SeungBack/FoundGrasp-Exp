"""DYMO parser, time-dependent stability, transport errors, and replay contracts."""
import errno
import json
import os
import subprocess
import sys

import pytest

import efg.scale as scale
from efg.scale import (DymoScale, ReplayFinished, ReplayScale, ScaleDevice, ScaleError,
                       ScaleDisconnected, ScaleLog, ScalePermissionError, ScaleProtocolError,
                       ScaleStatus, ScaleTimeout, StabilityConfig, StabilityTracker,
                       decode_report, discover_scales)


def packet(value=100, status=4, unit=2, exponent=0):
    return bytes([3, status, unit, exponent & 255]) + value.to_bytes(2, 'little')


def reading(t=0., value=100, **kwargs):
    return decode_report(packet(value, **kwargs), monotonic_s=t,
                         timestamp_utc='2026-11-20T00:00:00+00:00')


def recording(path, samples, *, end=True, error=None, start=0.):
    log = ScaleLog(path, source='test', monotonic_s=start)
    for sample in samples:
        log.sample(sample)
    if error:
        log.write({'type': 'error', 'error_type': error, 'message': 'test device lost'})
    if end:
        log.write({'type': 'end', 'reason': 'completed'})
    log.close()
    return path


@pytest.mark.parametrize('unit,value,exponent,expected', [
    (2, 513, 0, 513.), (2, 123, -1, 12.3), (2, 12, 1, 120.),
    (1, 1000, 0, 1.), (3, 12, -2, 120.),
    (11, 10, -1, 28.349523125), (12, 1, 0, 453.59237),
])
def test_signed_exponent_units_and_little_endian(unit, value, exponent, expected):
    sample = reading(unit=unit, value=value, exponent=exponent)
    assert sample.weight_g == pytest.approx(expected)
    assert sample.raw_hex == packet(value, unit=unit, exponent=exponent).hex()


def test_status_semantics():
    assert reading(value=0, status=2).stable
    assert reading(status=4).stable
    assert not reading(status=3).stable
    under_zero = reading(status=5)
    assert under_zero.weight_g == -100.
    assert not under_zero.stable  # Operator must resolve tare/baseline before accepting it.
    for status in (1, 6, 7, 8):
        sample = reading(status=status)
        assert sample.weight_g is None
        assert not sample.stable
        assert int(sample.status) == status


def test_observed_constant_under_zero_reports_are_not_labelled_fluctuation(tmp_path):
    # Exact packet seen ten times in the 2026-12-02 baseline timeout.
    samples = [decode_report(bytes.fromhex('03050bff2a06'), monotonic_s=.2+i*1.008)
               for i in range(10)]
    samples += [reading(11., value=0, status=2), reading(12.008, value=0, status=2)]
    source = recording(tmp_path/'under_zero.jsonl', samples)
    with ReplayScale(source) as reader:
        with pytest.raises(ScaleTimeout) as exc:
            reader.read_stable(10., config=StabilityConfig(min_samples=2))
        assert 'UNDER_ZERO' in str(exc.value)
        assert '-4473.555 g' in str(exc.value)
        assert '10/10회' in str(exc.value)
        assert 'No stable weight' not in str(exc.value)
        # A later valid fresh window still succeeds; do not latch the old state.
        stable = reader.read_stable(3., config=StabilityConfig(min_samples=2))
        assert stable.weight_g == 0. and stable.samples == 2


def test_under_zero_transient_does_not_abort_a_recovered_window(tmp_path):
    source = recording(tmp_path/'recovery.jsonl', [reading(.2, status=5),
                        reading(1.2, value=0, status=2), reading(2.21, value=0, status=2)])
    with ReplayScale(source) as reader:
        result = reader.read_stable(3., config=StabilityConfig(min_samples=2))
    assert result.weight_g == 0. and result.samples == 2


@pytest.mark.parametrize('raw', [b'', b'\x03\x04', packet() + b'\0',
                                b'\x01' + packet()[1:], packet(status=0), packet(status=9),
                                packet(unit=5), packet(exponent=-128),
                                packet(value=2, status=2)])
def test_malformed_reports_never_become_zero(raw):
    with pytest.raises(ScaleProtocolError) as exc:
        decode_report(raw)
    assert exc.value.raw_hex == raw.hex()


@pytest.mark.parametrize('options', [dict(window_s=0), dict(window_s=float('nan')),
                                    dict(max_gap_s=float('inf')), dict(tolerance_g=-1),
                                    dict(tolerance_g=float('nan')), dict(min_samples=1),
                                    dict(min_samples=3.5), dict(min_samples=True)])
def test_invalid_stability_settings(options):
    with pytest.raises(ValueError):
        StabilityConfig(**options)


def test_stability_needs_duration_samples_and_small_range():
    tracker = StabilityTracker()
    assert tracker.add(reading(0, 100)) is None
    assert tracker.add(reading(.5, 102)) is None
    result = tracker.add(reading(1, 100))
    assert (result.weight_g, result.spread_g, result.samples) == (100., 2., 3)
    assert result.end_monotonic_s - result.start_monotonic_s == 1.


def test_receipt_window_accepts_saved_cycle2_timing_boundary():
    # Exact cycle 2 baseline packets from 20261203_133705_073481/scale_samples.jsonl:
    # equal valid 51.029 g reports received only 29.527 microseconds short of 1 s.
    tracker = StabilityTracker(StabilityConfig(min_samples=2))
    times = (167796.370994633, 167797.370965106)
    samples = [decode_report(bytes.fromhex('03040bff1200'), monotonic_s=t) for t in times]
    assert tracker.add(samples[0]) is None
    result = tracker.add(samples[1])
    assert result.weight_g == pytest.approx(51.029141625)
    assert result.samples == 2 and result.spread_g == 0
    assert (result.start_monotonic_s, result.end_monotonic_s) == times


@pytest.mark.parametrize('window,duration', [(1., .99), (.1, .0995), (10., 9.998)])
def test_receipt_window_tolerance_rejects_short_duration(window, duration):
    # Respect both limits: <= 1 ms and <= 0.1% of the configured window.
    tracker = StabilityTracker(StabilityConfig(window_s=window, min_samples=2,
                                               max_gap_s=window*2))
    assert tracker.add(reading(0)) is None
    assert tracker.add(reading(duration)) is None


@pytest.mark.parametrize('constraint', ['weight', 'gap', 'unit', 'invalid_unit',
                                      'moving', 'min_samples'])
def test_receipt_window_tolerance_preserves_other_validity_constraints(constraint):
    cfg = StabilityConfig(min_samples=3 if constraint=='min_samples' else 2,
                          max_gap_s=.9995 if constraint=='gap' else 1.5)
    tracker = StabilityTracker(cfg)
    assert tracker.add(reading(0)) is None
    options = {'weight': dict(value=103), 'unit': dict(unit=3, value=1, exponent=-1),
               'invalid_unit': dict(unit=0), 'moving': dict(status=3)}
    assert tracker.add(reading(.999970473, **options.get(constraint, {}))) is None


def test_one_hz_hardware_can_accumulate_minimum_sample_count():
    tracker = StabilityTracker()
    assert tracker.add(reading(0)) is None
    assert tracker.add(reading(1.008)) is None
    result = tracker.add(reading(2.016))
    assert result.weight_g == 100
    assert result.samples == 3


def test_observed_missing_unit_report_is_invalid_evidence_not_zero():
    tracker = StabilityTracker()
    tracker.add(reading(0))
    tracker.add(reading(.5))
    sample = decode_report(bytes.fromhex('030200000000'), monotonic_s=1.)
    assert sample.weight_g is None
    assert not sample.stable
    assert sample.invalid_reason == 'unit_unavailable'
    assert tracker.add(sample) is None
    assert tracker.add(reading(1.5)) is None
    assert tracker.add(reading(2)) is None
    assert tracker.add(reading(2.5)).weight_g == 100


@pytest.mark.parametrize('interruption', ['moving', 'overload', 'under_zero', 'jump', 'gap',
                                        'unit', 'resolution'])
def test_stability_restarts_after_invalid_or_discontinuous_data(interruption):
    tracker = StabilityTracker()
    tracker.add(reading(0))
    tracker.add(reading(.5))
    next_time = 1.
    values = {'moving': dict(status=3), 'overload': dict(status=6),
              'under_zero': dict(status=5), 'jump': dict(value=200),
              'gap': {}, 'unit': dict(unit=3, value=1, exponent=-1),
              'resolution': dict(value=1000, exponent=-1)}
    if interruption == 'gap':
        next_time = 2.1
    assert tracker.add(reading(next_time, **values[interruption])) is None
    assert tracker.add(reading(next_time + .1)) is None
    assert tracker.add(reading(next_time + .6)) is None
    assert tracker.add(reading(next_time + 1.2)) is not None


def test_duplicate_or_backward_timestamps_not_fresh():
    tracker = StabilityTracker()
    tracker.add(reading(1))
    for t in (1, .5):
        with pytest.raises(ScaleProtocolError):
            tracker.add(reading(t))


def test_replay_uses_original_time_and_raw_data(tmp_path):
    samples = [reading(t) for t in (0, .5, 1)]
    path = recording(tmp_path / 'scale.jsonl', samples)
    # Tampering with a convenience field must not alter decoded physical evidence.
    path.write_text(path.read_text().replace('"weight_g": 100.0', '"weight_g": 9999.0'))
    expected = StabilityTracker()
    for sample in samples:
        stable = expected.add(sample)
    with ReplayScale(path) as replay:
        seen = []
        assert replay.read_stable(2, on_sample=seen.append) == stable
        assert seen == samples
        assert replay.now() == 1.
        with pytest.raises(ReplayFinished):
            replay.read()


def test_replay_timeout_does_not_consume_future_sample(tmp_path):
    path = recording(tmp_path / 'scale.jsonl', [reading(0), reading(5)])
    with ReplayScale(path) as replay:
        assert replay.read().monotonic_s == 0
        with pytest.raises(ScaleTimeout):
            replay.read(2)
        assert replay.now() == 2
        assert replay.read(3).monotonic_s == 5


def test_initial_silence_and_stability_deadline(tmp_path):
    path = recording(tmp_path / 'scale.jsonl', [reading(t) for t in (5, 5.5, 6)])
    with ReplayScale(path) as replay:
        with pytest.raises(ScaleTimeout):
            replay.read_stable(2)
        assert replay.now() == 2


def test_continuous_motion_cannot_extend_deadline(tmp_path):
    path = recording(tmp_path / 'moving.jsonl', [reading(i / 10, status=3) for i in range(50)])
    with ReplayScale(path) as replay:
        with pytest.raises(ScaleTimeout):
            replay.read_stable(1)
        assert replay.now() == pytest.approx(1)


def test_single_sample_then_eof_is_not_stable(tmp_path):
    path = recording(tmp_path / 'scale.jsonl', [reading()])
    with ReplayScale(path) as replay:
        with pytest.raises(ReplayFinished):
            replay.read_stable()


def test_replay_defaults_to_recorded_stability_config(tmp_path):
    path = tmp_path / 'custom.jsonl'
    log = ScaleLog(path, source='test', monotonic_s=0.,
                   stability=StabilityConfig(window_s=2.))
    for t in (0., .5, 1., 1.5, 2.):
        log.sample(reading(t))
    log.write({'type': 'end'})
    log.close()
    with ReplayScale(path) as replay:
        assert replay.read_stable().end_monotonic_s == 2.
    result = subprocess.run([sys.executable, 'scripts/check_scale.py', '--replay', str(path),
                             '--stable'], capture_output=True, text=True)
    assert result.returncode == 0
    assert '5표본' in result.stdout


def test_recorded_disconnect_is_not_clean_eof(tmp_path):
    path = recording(tmp_path / 'scale.jsonl', [reading()], error='ScaleDisconnected')
    with ReplayScale(path) as replay:
        replay.read()
        with pytest.raises(ScaleDisconnected):
            replay.read()


def test_interrupted_recording_can_be_inspected_but_not_completed(tmp_path):
    path = recording(tmp_path / 'scale.jsonl', [reading()], end=False)
    with ReplayScale(path) as replay:
        assert not replay.complete
        replay.read()
        with pytest.raises(ScaleError, match='interrupted'):
            replay.read()


def test_interrupted_log_is_marked_even_when_early_stable_result_exists(tmp_path):
    path = recording(tmp_path / 'partial.jsonl', [reading(t) for t in (0, .5, 1)], end=False)
    with ReplayScale(path) as replay:
        assert replay.read_stable().weight_g == 100
        assert not replay.complete
    result = subprocess.run([sys.executable, 'scripts/check_scale.py', '--replay', str(path),
                             '--stable'], capture_output=True, text=True)
    assert '중단된 로그' in result.stderr


def test_nonfinite_json_and_backward_event_time_rejected(tmp_path):
    path = recording(tmp_path / 'scale.jsonl', [reading(0), reading(.5)])
    original = path.read_text()
    for text in (original.replace('"weight_g": 100.0', '"weight_g": NaN'),
                 original.replace('"type": "end"', '"type": "end", "monotonic_s": 0.1')):
        path.write_text(text)
        with pytest.raises(ScaleProtocolError):
            ReplayScale(path).open()


@pytest.mark.parametrize('damage', ['json', 'truncated', 'version', 'duplicate_time',
                                  'raw', 'timestamp', 'before_session', 'after_end'])
def test_corrupt_replay_rejected(tmp_path, damage):
    path = recording(tmp_path / 'scale.jsonl', [reading(0), reading(.5)])
    lines = path.read_text().splitlines(keepends=True)
    if damage == 'json':
        lines[1] = '{no json}\n'
    elif damage == 'truncated':
        lines[-1] = lines[-1].rstrip('\n')
    elif damage == 'after_end':
        lines.append(lines[1])
    else:
        index, field, value = {
            'version': (0, 'schema_version', 99),
            'duplicate_time': (2, 'monotonic_s', 0),
            'raw': (1, 'raw_hex', '0304'),
            'timestamp': (1, 'timestamp_utc', '2026-11-20'),
            'before_session': (0, 'monotonic_s', 2),
        }[damage]
        record = json.loads(lines[index])
        record[field] = value
        lines[index] = json.dumps(record) + '\n'
    path.write_text(''.join(lines))
    with pytest.raises(ScaleProtocolError):
        ReplayScale(path).open()


def test_log_never_overwrites_existing_file(tmp_path):
    path = recording(tmp_path / 'scale.jsonl', [])
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        ScaleLog(path, source='test')
    assert path.read_bytes() == original


def test_discovery_uses_identity_not_device_number_or_name(tmp_path):
    for number, identity in [(7, '0003:00000922:00008009'), (8, '0003:0000046D:0000C548')]:
        entry = tmp_path / f'hidraw{number}'
        (entry / 'device').mkdir(parents=True)
        (entry / 'dev').write_text(f'238:{number}')
        (entry / 'device/uevent').write_text(f'HID_ID={identity}\nHID_NAME=DYMO M25\n')
        (entry / 'device/report_descriptor').write_bytes(b'descriptor')
    devices = discover_scales(tmp_path)
    assert [d.path for d in devices] == ['/dev/hidraw7']
    assert devices[0].device_number == os.makedev(238, 7)


def fake_device(path='/dev/hidraw7'):
    return ScaleDevice(path, 'DYMO M25', '', '', 0x0922, 0x8009, os.makedev(238, 7), 'digest')


def test_ambiguous_and_wrong_explicit_device_never_opened(monkeypatch):
    monkeypatch.setattr(scale, 'discover_scales', lambda: [fake_device(), fake_device('/dev/hidraw9')])
    with pytest.raises(ScaleError, match='found 2'):
        DymoScale().open()
    with pytest.raises(ScaleError, match='found 0'):
        DymoScale('/dev/hidraw0').open()


def test_read_only_open_permission_error(monkeypatch):
    monkeypatch.setattr(scale, 'discover_scales', lambda: [fake_device()])
    def denied(path, flags):
        assert flags & os.O_ACCMODE == os.O_RDONLY
        assert flags & os.O_NONBLOCK
        raise PermissionError('test access denied')
    monkeypatch.setattr(os, 'open', denied)
    with pytest.raises(ScalePermissionError, match='setup_dymo_permissions'):
        DymoScale().open()


def test_live_transport_timeout_read_and_disconnect_without_hardware():
    read_fd, write_fd = os.pipe2(os.O_NONBLOCK)
    reader = DymoScale()
    reader._fd = read_fd
    try:
        with pytest.raises(ScaleTimeout):
            reader.read(.01)
        os.write(write_fd, packet(256))
        assert reader.read(.1).weight_g == 256
        os.close(write_fd)
        write_fd = None
        with pytest.raises(ScaleDisconnected):
            reader.read(.1)
    finally:
        reader.close()
        if write_fd is not None:
            os.close(write_fd)


@pytest.mark.parametrize('code', [errno.ENODEV, errno.EIO, errno.ENXIO])
def test_unplug_os_errors_are_distinct(monkeypatch, code):
    reader = DymoScale()
    reader._fd = 42
    def disconnected(*args):
        raise OSError(code, 'test unplug')
    monkeypatch.setattr(os, 'read', disconnected)
    with pytest.raises(ScaleDisconnected):
        reader._read_raw()


def test_read_stable_drains_old_queue(monkeypatch):
    reader = DymoScale()
    reader._fd = 42
    pending = iter([packet(), packet(), None])
    monkeypatch.setattr(reader, '_read_raw', lambda: next(pending))
    clock = [0.]
    monkeypatch.setattr(reader, 'now', lambda: clock[0])
    def silence(timeout_s):
        clock[0] += timeout_s
        raise ScaleTimeout('silent')
    monkeypatch.setattr(reader, 'read', silence)
    with pytest.raises(ScaleTimeout):
        reader.read_stable(2)
    assert clock[0] == 2


def test_drain_limit_cannot_accept_remaining_stale_reports(monkeypatch):
    reader = DymoScale()
    reader._fd = 42
    monkeypatch.setattr(reader, '_read_raw', lambda: packet())
    with pytest.raises(ScaleError, match='drain'):
        reader.read_stable()


def test_cli_replay_stable_and_exclusive_log(tmp_path):
    source = recording(tmp_path / 'source.jsonl', [reading(t) for t in (0, .5, 1)])
    output = tmp_path / 'copy.jsonl'
    command = [sys.executable, 'scripts/check_scale.py', '--replay', str(source),
               '--stable', '--log', str(output)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '안정 무게: 100.000 g' in result.stdout
    with ReplayScale(output) as replay:
        assert replay.read_stable().weight_g == 100.
    original = output.read_bytes()
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1
    assert output.read_bytes() == original


def test_cli_rejects_invalid_options_without_opening_hardware():
    for args in (['--seconds', 'nan'], ['--min-samples', '1'], ['--tolerance-g', '-1']):
        result = subprocess.run([sys.executable, 'scripts/check_scale.py', *args], capture_output=True)
        assert result.returncode == 2
