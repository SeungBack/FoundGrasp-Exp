"""Passive close evidence must preserve the existing device/control sequence."""
import json
from types import SimpleNamespace

import pytest

import efg.gripper as gctl
from test_gripper import make_ctl


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    sleeps = []

    def sleep(duration):
        sleeps.append(duration)
        now[0] += duration

    monkeypatch.setattr(gctl, 'time', SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    return now, sleeps


def test_close_evidence_preserves_reads_commands_waits_and_return(monkeypatch, clock):
    runs = []
    for record in (False, True):
        clock[0][0] = 100.0
        clock[1].clear()
        ctl, fake = make_ctl(monkeypatch, pos=1000)
        fake.close_stop_at = 300
        reads = []
        original = fake.read_status

        def read():
            status = original()
            reads.append(status.finger_pos)
            return status

        monkeypatch.setattr(fake, 'read_status', read)
        calls = []
        metrics = {} if record else None
        result = ctl.grip(on_command=lambda *args: calls.append(args), metrics=metrics)
        runs.append((result, reads, fake.sent[:], clock[1][:], calls))
    assert runs[0] == runs[1]
    assert result == (True, 30.0)
    assert metrics['before']['finger_pos'] == 1000
    assert metrics['after']['logical_open_pct'] == 30
    assert metrics['after']['motor_cur'] == 100
    assert [event['event'] for event in metrics['events']] == ['requested', 'acknowledged', 'settled']
    assert metrics['events'][1]['accepted'] is True
    assert metrics['status_sample_count'] == len(reads)
    assert metrics['dropped_status_samples'] == 0
    assert metrics['status_samples'][-1]['host_monotonic_s'] <= metrics['settled_monotonic_s']
    json.dumps(metrics, allow_nan=False)


def test_close_interruption_keeps_original_exception_and_detaches_trace(monkeypatch, clock):
    ctl, fake = make_ctl(monkeypatch, pos=1000)
    fake.close_stop_at = 300
    stop_calls = []
    original_stop = fake.stop
    monkeypatch.setattr(fake, 'stop', lambda: (stop_calls.append(True), original_stop())[1])
    check_count = [0]

    def check():
        check_count[0] += 1
        if check_count[0] == 6:
            raise KeyboardInterrupt('requested stop')

    metrics = {}
    with pytest.raises(KeyboardInterrupt, match='requested stop'):
        ctl.grip(check=check, metrics=metrics)
    assert stop_calls == [True]
    assert metrics['events'][-1]['event'] == 'failed'
    assert metrics['events'][-1]['exception_type'] == 'KeyboardInterrupt'
    assert 'requested_monotonic_s' in metrics
    assert 'settled_monotonic_s' not in metrics
    assert metrics['after'] == metrics['status_samples'][-1]
    count = metrics['status_sample_count']
    ctl.status()
    assert metrics['status_sample_count'] == count
    assert ctl._close_metrics is None


def test_close_trace_is_bounded_and_keeps_initial_and_final_status(monkeypatch, clock):
    ctl, fake = make_ctl(monkeypatch, pos=1000)
    fake.close_stop_at = 300

    def existing_reads(**kwargs):
        for _ in range(300):
            status = ctl._read_status()
        return True, status

    monkeypatch.setattr(ctl, '_wait_settle', existing_reads)
    metrics = {}
    assert ctl.grip(metrics=metrics) == (True, 30.0)
    assert len(metrics['status_samples']) == metrics['status_sample_limit'] == 256
    assert metrics['dropped_status_samples'] == metrics['status_sample_count'] - 256
    assert metrics['dropped_status_samples'] > 0
    assert metrics['before']['logical_open_pct'] == 100
    assert metrics['after']['logical_open_pct'] == 30
    assert metrics['status_samples'][-1]['logical_open_pct'] == 30


def test_close_sends_after_one_fresh_status_read(monkeypatch, clock):
    ctl, fake = make_ctl(monkeypatch, pos=1000)
    fake.close_stop_at = 300
    reads = []
    original_read, original_send = fake.read_status, fake.grip_close
    def read():
        status = original_read()
        reads.append(status)
        return status
    def send():
        assert len(reads) == 1
        return original_send()
    monkeypatch.setattr(fake, 'read_status', read)
    monkeypatch.setattr(fake, 'grip_close', send)
    assert ctl.grip() == (True, 30.0)
    assert len(reads) > 3  # motion-start and settled-position checks still run
