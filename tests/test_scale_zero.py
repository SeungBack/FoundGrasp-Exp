"""Automatic baseline zero recovery and HID output, entirely without hardware."""
from dataclasses import replace
import json
import os
import stat
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from efg.delivery import DeliveryPilot
from efg.scale import (_ScaleReader, ScaleDevice, ScaleError, ScaleProtocolError,
                       ScalePermissionError, ScaleTimeout, StabilityConfig, decode_report)
from efg import scale_zero as zero


NEGATIVE = bytes.fromhex('03050bff1200')  # Actual 2026-12-02 report: -51.029 g.
ZERO = bytes.fromhex('03020bff0000')
POSITIVE = bytes.fromhex('03040bff1200')


class Reader(_ScaleReader):
    def __init__(self, reports):
        self.reports = iter(reports)
        self.clock = 0.
        self.drains = 0
        self.request_zero = Mock(return_value={'request_hex': '0202', 'reset_hex': '0200'})

    def open(self):
        return self

    def close(self):
        pass

    def now(self):
        return self.clock

    def discard_pending(self):
        self.drains += 1

    def read(self, timeout_s):
        self.clock += min(1., timeout_s)
        raw = next(self.reports, None) if timeout_s >= 1. else None
        if raw is None:
            raise ScaleTimeout('synthetic silence')
        return decode_report(raw, monotonic_s=self.clock)


def pilot(tmp_path, reader, enabled=True, timeout=10.):
    return DeliveryPilot(dict(min_increase_g=1, timeout_s=timeout, threshold_rule='direct',
        positive_detection='first_increase', auto_zero_under_zero=enabled,
        stability=dict(window_s=1, min_samples=2, tolerance_g=2, max_gap_s=1.5)),
        tmp_path, reader=reader)


def test_negative_reports_trigger_once_then_only_fresh_zero_is_baseline(tmp_path):
    reader = Reader([NEGATIVE] * 3 + [ZERO] * 2 + [POSITIVE])
    with pilot(tmp_path, reader) as p:
        baseline = p.begin()
        assert baseline['weight_g'] == 0 and baseline['auto_zero_verified'] is True
        assert baseline['start_monotonic_s'] == 4.
        assert reader.drains == 2  # Fresh window after the command.
        reader.request_zero.assert_called_once_with()
        p.close_event('requested')
        p.close_event('acknowledged', True)
        result = p.finish('success')
        assert result['delivery_detected'] is True
        assert result['delta_g'] == pytest.approx(51.029141625)
    events = [json.loads(s) for s in (tmp_path/'delivery_events.jsonl').read_text().splitlines()]
    assert [e['type'] for e in events if e['type'].startswith('auto_zero')] == [
        'auto_zero_requested', 'auto_zero_command_returned', 'auto_zero_verified']
    samples = [json.loads(s) for s in (tmp_path/'scale_samples.jsonl').read_text().splitlines()]
    assert [s['weight_g'] for s in samples if s['type']=='sample'][:3] == [-51.029141625] * 3


@pytest.mark.parametrize('enabled,reports', [(False, [NEGATIVE]*10),
                                          (True, [ZERO]*2),
                                          (True, [NEGATIVE]*2+[ZERO]*2)])
def test_disabled_or_transient_negative_or_normal_reading_never_zero(tmp_path, enabled, reports):
    reader = Reader(reports)
    with pilot(tmp_path, reader, enabled) as p:
        if not enabled:
            with pytest.raises(ScaleTimeout):
                p.begin()
        else:
            p.begin()
    reader.request_zero.assert_not_called()


def test_device_ignoring_request_does_not_retry_or_extend_deadline(tmp_path):
    reader = Reader([NEGATIVE]*20)
    with pilot(tmp_path, reader) as p:
        with pytest.raises(ScaleTimeout):
            p.begin()
        assert reader.clock == 10.
        assert p.summary()['executed'] == 0
    reader.request_zero.assert_called_once()


def test_post_transfer_negative_never_rezeros_or_becomes_success(tmp_path):
    reader = Reader([ZERO]*2+[NEGATIVE]*10)
    with pilot(tmp_path, reader) as p:
        p.begin()
        p.close_event('requested')
        p.close_event('acknowledged', True)
        with pytest.raises(ScaleTimeout):
            p.finish('success')
        assert p.summary()['unresolved'] == 1
    reader.request_zero.assert_not_called()


@pytest.mark.parametrize('failure', ['permission', 'unsupported', 'positive_after', 'deadline'])
def test_recovery_failure_keeps_close_blocked(tmp_path, failure):
    reader = Reader([NEGATIVE]*3 + [POSITIVE if failure=='positive_after' else ZERO]*2)
    if failure in ('permission', 'unsupported'):
        reader.request_zero.side_effect = ScaleError(failure)
    with pilot(tmp_path, reader, timeout=3 if failure=='deadline' else 10) as p:
        with pytest.raises(ScaleError):
            p.begin()
        assert not p.pending and p.summary()['executed'] == 0
    if failure == 'deadline':
        reader.request_zero.assert_not_called()


@pytest.mark.parametrize('middle', [bytes.fromhex('03030bff1200'), ZERO,
                                    bytes.fromhex('030500001200'), POSITIVE])
def test_negative_window_resets_on_other_status_or_unit(middle):
    window = zero.UnderZeroWindow(StabilityConfig(min_samples=2))
    result = [window.add(decode_report(raw, monotonic_s=i))
              for i,raw in enumerate([NEGATIVE, NEGATIVE, middle, NEGATIVE, NEGATIVE, NEGATIVE])]
    assert not any(result[:-1]) and result[-1]


def test_negative_window_honors_longer_time_and_gap():
    window = zero.UnderZeroWindow(StabilityConfig(window_s=5, min_samples=2))
    assert not any(window.add(decode_report(NEGATIVE, monotonic_s=i)) for i in range(5))
    assert window.add(decode_report(NEGATIVE, monotonic_s=5))
    assert not window.add(decode_report(NEGATIVE, monotonic_s=8))


@pytest.fixture
def transport(monkeypatch):
    device = ScaleDevice('/dev/fake-dymo', 'DYMO', '', '', 0x0922, 0x8009,
                         os.makedev(240, 7), zero._DESCRIPTOR_SHA256)
    reader = zero.AutoZeroDymoScale()
    reader.device, reader._fd = device, 987601
    fd = 987602
    info = SimpleNamespace(st_mode=stat.S_IFCHR|0o660, st_rdev=device.device_number)
    writes = []
    original_open, original_close, original_stat, original_write = os.open, os.close, os.fstat, os.write
    opened = Mock(return_value=fd)
    closed = Mock()
    monkeypatch.setattr(zero, 'discover_scales', lambda: [device])
    monkeypatch.setattr(os, 'open', lambda path, *a, **k: opened(path,*a,**k)
                        if str(path)==device.path else original_open(path,*a,**k))
    monkeypatch.setattr(os, 'close', lambda n: closed(n) if n==fd else original_close(n))
    monkeypatch.setattr(os, 'fstat', lambda n: info if n in (fd,reader._fd) else original_stat(n))
    def write(n, data):
        if n != fd:
            return original_write(n, data)
        writes.append(data)
        return len(data)
    monkeypatch.setattr(os, 'write', write)
    control = {'flags': 0}
    def get_output(n, request, report, mutate):
        assert n==fd and request==zero._GET_OUTPUT_2 and mutate is True
        report[:] = bytes([2,control['flags']])
        return 2
    monkeypatch.setattr(zero.fcntl, 'ioctl', get_output)
    return SimpleNamespace(reader=reader,writes=writes,control=control,opened=opened,closed=closed)


@pytest.mark.parametrize('ezr', [0,1])
def test_control_pulses_zero_and_preserves_enforced_return(transport, ezr):
    p=transport
    p.control['flags']=ezr
    evidence=p.reader.request_zero()
    assert p.writes==[bytes([2,ezr|2]),bytes([2,ezr])]
    assert evidence['previous_flags']==ezr
    p.closed.assert_called_once()


@pytest.mark.parametrize('failure', ['descriptor','permission','unsupported','reserved','already_zeroing'])
def test_control_never_sends_blind_zero(transport,monkeypatch,failure):
    p=transport
    if failure=='descriptor':
        p.reader.device=replace(p.reader.device,descriptor_sha256='other')
    elif failure=='permission':
        p.opened.side_effect=PermissionError('denied')
    elif failure=='unsupported':
        monkeypatch.setattr(zero.fcntl,'ioctl',Mock(side_effect=OSError('not supported')))
    else:
        p.control['flags']=0x80 if failure=='reserved' else 2
    with pytest.raises(ScaleError):
        p.reader.request_zero()
    assert p.writes==[]
