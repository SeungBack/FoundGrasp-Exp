"""Offline tests for passive evidence, especially accepted-check/actual-fault gaps."""
import json
from types import SimpleNamespace

import pytest

from efg import motion_evidence
from efg.motion_command import MotionCommand, preflight_commands
from efg.motion_evidence import MotionEvidence, mark_motion_evidence, snapshot_motion_evidence


class Arm:
    def __init__(self):
        self.version_number = (2, 7, 1)
        self.default_is_radian = True
        self.tcp_load = [1.941, [6.8, 1.09, 47.9]]
        self.collision_sensitivity = 3
        self.realtime_joint_speeds = [0.] * 7
        self.joints_torque = [1.] * 7
        self.only_check_result = 0
        self.reads = []
        self.submitted = []
        self.registered = None
        self.released = []

    def get_allow_approx_motion(self):
        self.reads.append('approx')
        return 0, False

    def get_report_tau_or_i(self):
        self.reads.append('tau_mode')
        return 0, 0

    def register_report_callback(self, callback, **kwargs):
        self.registered = callback
        return True

    def release_report_callback(self, callback):
        self.released.append(callback)

    def set_position(self, *args, **kwargs):
        self.submitted.append((args, kwargs))
        return 0


def command(label='rise'):
    return MotionCommand('cartesian', (350, -49, 260, 3.04, .15, -.12),
                         653, 767, 10, label)


def report(index, error=0):
    return dict(joints=[index * .01] * 7, cartesian=[350, -49, 129, 3.04, .15, -.12],
                state=4 if error else 1, error_code=error, warn_code=0, cmdnum=0)


def attach(arm, **kwargs):
    recorder = MotionEvidence(arm, **kwargs)
    arm._efg_motion_evidence = recorder
    recorder.start()
    recorder.begin('cycle001')
    return recorder


def test_feedback_snapshot_separates_encoder_pose_from_reference_without_cache_mutation():
    arm = Arm()
    recorder = attach(arm)
    reference = [.2] * 7
    actual = [.1] * 7
    arm.angles = reference.copy()
    reads = []

    def feedback(**kwargs):
        assert kwargs == dict(is_radian=True, num=3)
        reads.append('feedback')
        return 0, [actual, [.01] * 7, [42.] * 7]

    def reference_joints(**kwargs):
        assert kwargs == dict(is_radian=True, is_real=False)
        reads.append('reference')
        return 0, reference

    def fk(joints, **kwargs):
        assert joints == actual
        assert kwargs == dict(input_is_radian=True, return_is_radian=True)
        reads.append('fk')
        return 0, [400., 200., 83., 3., 0., 0.]

    arm.get_joint_states = feedback
    arm.get_servo_angle = reference_joints
    arm.get_position = lambda **kwargs: (0, [400., 200., 75., 3., 0., 0.])
    arm.get_forward_kinematics = fk
    metrics = {}
    value = motion_evidence.record_feedback_snapshot(
        SimpleNamespace(arm=arm), 'after_gripper_close', record=metrics)
    assert 'unavailable' not in value
    assert value['controller_minus_feedback_xyz_mm'] == [0., 0., -8.]
    assert value['reference_minus_feedback_deg'] == pytest.approx([5.72957795] * 7)
    assert value['effort_native'] == [42.] * 7
    assert value['feedback_fk_tcp_mm_rad'][2] == 83.
    assert arm.angles == reference
    assert reads == ['feedback', 'reference', 'fk']
    assert arm.submitted == []
    assert metrics['joint_feedback'] == value
    event = recorder.snapshot()['events'][-1]
    assert event['event'] == 'joint_feedback'
    assert event['label'] == 'after_gripper_close'
    json.dumps(recorder.snapshot(), allow_nan=False)


@pytest.mark.parametrize('reply', [(1, [[0.] * 7] * 3),
                                    (0, [[0.] * 6] * 3),
                                    (0, [[float('nan')] * 7] * 3)])
def test_invalid_feedback_is_preserved_as_unavailable_without_reference_fallback(reply):
    arm = Arm()
    recorder = attach(arm)
    arm.get_joint_states = lambda **kwargs: reply
    value = motion_evidence.record_feedback_snapshot(SimpleNamespace(arm=arm), 'fault')
    assert 'unavailable' in value
    assert 'feedback_fk_tcp_mm_rad' not in value
    assert arm.submitted == []
    json.dumps(recorder.snapshot(), allow_nan=False)


def test_accepted_native_checks_and_later_c24_remain_distinct_without_added_queries(monkeypatch):
    now = [10.]
    monkeypatch.setattr(motion_evidence.time, 'monotonic', lambda: now[0])
    arm = Arm()
    recorder = attach(arm)
    robot = SimpleNamespace(arm=arm)
    commands = (command('retreat'), command('rise'), command('release'))
    preflight_commands(arm, commands)
    mark_motion_evidence(robot, 'phase', name='transfer')
    for cmd in commands:
        cmd.submit(arm)
    for index in range(4):
        now[0] += .02
        arm.registered(report(index, error=24 if index == 3 else 0))
    evidence = snapshot_motion_evidence(robot)
    assert arm.reads == ['approx', 'tau_mode']
    assert len(arm.submitted) == 6
    checks = [event for event in evidence['events'] if event['event'] == 'native_check']
    assert [event['only_check_type'] for event in checks] == [1, 3, 2]
    assert all(event['code'] == 0 and event['only_check_result'] == 0 for event in checks)
    assert evidence['summary']['error_codes'] == [24]
    assert evidence['summary']['report_error_codes'] == [24]
    assert evidence['summary']['query_error_codes'] == []
    assert evidence['samples'][-1]['phase'] == 'transfer'
    assert evidence['summary']['max_joint_interval_average_deg_s'][1] == pytest.approx(28.6478898)
    assert evidence['settings_begin']['values']['tcp_load'] == arm.tcp_load
    assert evidence['settings_begin']['values']['collision_sensitivity'] == 3
    assert evidence['settings_begin']['connection_readbacks']['get_allow_approx_motion']['reply'] == [0, False]
    json.dumps(evidence, allow_nan=False)

    # A short C31 may be queried before the next callback. Keep that actual
    # fault while excluding a preceding C24 native planning rejection.
    recorder.begin('cycle002')
    arm.only_check_result = 24
    recorder.native_command(command(), 1, now[0], 1)
    assert recorder.snapshot()['summary']['error_codes'] == []
    from efg.motion import log_controller_fault
    arm.get_c31_error_info = lambda: (0, [2, -26.413, 55.509])
    log_controller_fault(robot, [31, 0])
    queried = snapshot_motion_evidence(robot)
    assert queried['reports_seen'] == 0
    assert queried['summary']['error_codes'] == [31]
    assert queried['summary']['report_error_codes'] == []
    assert queried['summary']['query_error_codes'] == [31]
    assert arm.reads == ['approx', 'tau_mode']
    recorder.close()
    recorder.close()
    assert arm.released == [recorder._report]


def test_ring_overflow_and_success_reduction_are_explicit(monkeypatch):
    now = [1.]
    monkeypatch.setattr(motion_evidence.time, 'monotonic', lambda: now[0])
    arm = Arm()
    recorder = attach(arm, report_capacity=4, event_capacity=3)
    for index in range(10):
        now[0] += .01
        arm.registered(report(index))
        recorder.mark('close_status', index=index)
    evidence = recorder.snapshot(max_samples=2)
    assert evidence['reports_seen'] == 10
    assert evidence['reports_overwritten'] == 6
    assert evidence['events_overwritten'] == 8  # cycle_begin plus ten markers
    assert evidence['sample_selection'] == dict(
        method='uniform_index_including_endpoints', saved=2, available=4)
    assert [row['joints'][0] for row in evidence['samples']] == [.06, .09]
    assert len(recorder.snapshot()['samples']) == 4
    assert recorder.snapshot(include_samples=False)['samples'] == []


def test_logging_failure_preserves_native_return_and_transport_exception(monkeypatch):
    arm = Arm()
    recorder = attach(arm)
    monkeypatch.setattr(recorder, 'native_command', lambda *args: (_ for _ in ()).throw(ValueError('log only')))
    assert command().submit(arm) == 0
    def failed(*args, **kwargs):
        raise RuntimeError('original transport failure')
    arm.set_position = failed
    with pytest.raises(RuntimeError, match='original transport failure'):
        command().submit(arm)


def test_failed_readback_and_missing_report_fields_do_not_break_submission():
    arm = Arm()
    arm.get_allow_approx_motion = lambda: (_ for _ in ()).throw(RuntimeError('unsupported'))
    arm.realtime_joint_speeds = [float('nan')] * 7
    recorder = attach(arm)
    arm.registered({'state': 2})
    assert command().submit(arm) == 0
    evidence = recorder.snapshot()
    assert evidence['samples'][0]['joints'] is None
    assert evidence['samples'][0]['cached_joint_speed'] is None
    assert 'unsupported' in evidence['settings_begin']['connection_readbacks']['get_allow_approx_motion']['error']
    json.dumps(evidence, allow_nan=False)
