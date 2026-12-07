"""Main-loop replanning with simulated perception and robot I/O only."""
from types import SimpleNamespace
from unittest.mock import Mock
import json
import threading

import numpy as np
import pytest

from efg import demo, gripper as gripper_module
from efg.motion_command import PlanRejected
from efg.paths import import_grasp_group
from efg.delivery import DeliveryPilot
from efg.scale import ScaleTimeout, StabilityTracker, decode_report
from efg.transfer_plan import transfer_commands


@pytest.mark.parametrize('interrupt', [False, True, 'approach_rejected'])
def test_early_width_begins_after_selection_and_is_cancelled_before_cleanup(loop, interrupt, monkeypatch):
    s = loop
    s.cfg['gripper'] = {'pre_open_during_reporting': True}
    s.gripper.begin_pre_open.side_effect = lambda *a, **kw: s.events.append(('width_start',))
    s.gripper.pre_open.side_effect = lambda *a, **kw: s.events.append(('width_ready',)) or True
    s.gripper.cancel_pre_open.side_effect = lambda: s.events.append(('width_cancel',))
    s.gripper.disconnect.side_effect = lambda: s.events.append(('gripper_disconnect',))
    if interrupt is True:
        from efg.camera import CameraError
        def fail_after_width(*args, **kwargs):
            if ('width_start',) in s.events:
                raise CameraError('lost camera after width command')
        s.stream.set_marks.side_effect = fail_after_width
    elif interrupt == 'approach_rejected':
        monkeypatch.setattr(demo, 'approach_blended',
                            lambda *a, **kw: s.events.append(('approach_rejected',)) or False)
    demo.run(s.cfg, auto=True)
    events = [entry[0] for entry in s.events]
    assert events.index('selected') < events.index('width_start')
    assert events.index('width_cancel') < events.index('gripper_disconnect')
    if interrupt:
        assert 'width_ready' not in events and 'approach' not in events
        s.gripper.grip.assert_not_called()
        if interrupt == 'approach_rejected':
            assert events.index('approach_rejected') < events.index('width_cancel')
    else:
        assert events.index('width_start') < events.index('width_ready') < events.index('approach')


@pytest.fixture
def loop(monkeypatch, tmp_path):
    # Simulated devices must never contend with an operator's live experiment.
    # Keep the real lock implementation, scoped to this test's fake equipment.
    from efg import experiment_runner
    equipment_lease = experiment_runner.EquipmentLease
    monkeypatch.setattr(experiment_runner, 'EquipmentLease',
                        lambda: equipment_lease(tmp_path / 'fake-equipment.lock'))
    rows = np.zeros((2, 17))
    rows[:, 0] = [.9, .8]
    rows[:, 1:4] = [.04, .02, .02]
    rows[:, 4:13] = np.eye(3).reshape(9)
    rows[:, 13:16] = [[.3, 0., .1], [.45, 0., .1]]
    grasps = import_grasp_group()(rows)
    s = SimpleNamespace(now=0., frame_id=0, events=[], selections=[], detections=0,
                        sleep_calls=[], capture_times=[], home_times=[],
                        empty=False, reject_selection=False, stop_after=None, grasp_count=2)
    s.cfg = {
        '_config_path': 'offline.yaml', 'scan_roi_px': [0, 0, 2, 2],
        'calib': {'hand_eye': 'offline.yaml'},
        'detector': {'name': 'foundgrasp', 'warmup_runs': 0},
        'output': {'dir': str(tmp_path), 'save_cycles': False},
        'postprocess': {'roi_depth_mask': False},
        'selection': {'j7_limit_deg': [-89., 90.]},
        'robot': {'travel_speed_mm_s': 100., 'approach_speed_mm_s': 20.,
                  'lift_speed_mm_s': 100., 'approach_acc_mm_s2': 100.},
        'drop': {'joints_deg': [0.] * 7, 'joint_speed_deg_s': 120.},
        'retry': {'exclude_radius_m': .02, 'max_fail_streak': 3,
                  'max_inference_retries': 1, 'no_candidate_wait_s': .2},
    }
    s.stream = Mock(quit_requested=False)
    s.stop = Mock(requested=False)
    s.robot = Mock(T_flange_tcp=np.eye(4), R_home_tcp=np.eye(3))
    s.robot.arm.get_state.return_value = 0, 2
    s.robot.arm.get_cmdnum.return_value = 0, 0
    s.robot.arm.get_err_warn_code.return_value = 0, [0, 0]
    s.robot.arm.get_servo_angle.return_value = 0, [0.] * 7
    s.robot.arm.mode = 0
    s.robot.get_flange_pose.return_value = np.eye(4), None
    s.gripper = Mock()
    s.gripper.pre_open.return_value = True
    s.gripper.grip.return_value = True, 20.
    s.viz = Mock()
    s.detector = Mock(last_refiner_ms=None)
    s.detector.describe.return_value = 'offline detector'

    def advance(seconds):
        s.sleep_calls.append(seconds)
        s.now += seconds

    def snapshot(**kwargs):
        s.frame_id += 1
        s.capture_times.append(s.now)
        s.events.append(('capture', s.frame_id, kwargs.get('fresh', False)))
        return (np.full((2, 2, 3), s.frame_id, dtype=np.uint8),
                np.ones((2, 2), dtype=np.float32), np.eye(3))

    def detect(detector, rgb, *args, T_base_cam=None, camera_pose_source=None):
        np.testing.assert_array_equal(T_base_cam, np.eye(4))
        assert camera_pose_source == 'measured_robot_and_hand_eye'
        s.detections += 1
        s.events.append(('detect', int(rgb[0, 0, 0])))
        if s.stop_after == s.detections:
            s.stop.requested = True
        pool = grasps[:0 if s.empty else s.grasp_count]
        return SimpleNamespace(grasps=pool, detect_ms=1., post_ms=0., inference_ms=None,
                               counts=dict(detected=len(pool), score_ok=len(pool),
                                           width_ok=len(pool), collision_free=len(pool), roi=len(pool)))

    def select(pool, T_base_cam, cfg, robot=None, candidate_prepare=None):
        s.selections.append(pool.translations.copy())
        if s.reject_selection or not len(pool):
            return SimpleNamespace(selected=None, rejected=[(0, 'native C21')],
                                   summary=lambda: 'all routes rejected')
        grasp = pool[0]
        target = np.eye(4)
        target[:3, 3] = grasp.translation
        pre, lift = target.copy(), target.copy()
        pre[2, 3] += .1
        lift[2, 3] += .3
        selected = SimpleNamespace(index=0, score=grasp.score, width_m=.04,
                                   open_width_m=.04, tilt_deg=0., p_base=grasp.translation.copy(),
                                   reference_insertion_m=float(grasp.depth) if cfg['selection'].get('use_grasp_depth', True) else 0.,
                                   T_tcp_pre=pre, T_tcp_grasp=target, T_tcp_lift=lift)
        assert candidate_prepare is not None
        selected = candidate_prepare(selected)
        s.events.append(('selected', selected.p_base[0]))
        return SimpleNamespace(selected=selected, rejected=[])

    def prepare_pick(robot, selected, cfg, *, check, **kwargs):
        check()
        commands = (SimpleNamespace(radius=-1., speed=100.), SimpleNamespace(radius=-1., speed=20.))
        return SimpleNamespace(check_start=Mock(), approach_commands=commands,
                               transfer_route=SimpleNamespace(name='checked route',
                                                               upper=selected.T_tcp_lift),
                               j7_range_deg=(0., 0.), speed_scale=1.)

    def approach(robot, pre, target, cfg, *, prepare, check, **kwargs):
        check()
        assert prepare()
        s.events.append(('approach', target[0, 3]))
        return True

    def release(*args, **kwargs):
        s.events.append(('release',))
        s.stream.quit_requested = True
        return True

    s.stream.snapshot.side_effect = snapshot
    s.gripper.release.side_effect = release
    def home(*args):
        s.home_times.append(s.now)
        s.events.append(('home',))

    s.home = Mock(side_effect=home)
    def prepare_transfer(robot, pre, lift, robot_cfg, drop_cfg, **kwargs):
        start = pre.copy()
        start[2, 3] -= .1
        return SimpleNamespace(
            transfer_sign=1, speed_scale=1., pre=pre, upper=lift,
            continuous=False, single_ascent=False, route_name='configured',
            commands=transfer_commands(start, pre, lift, 0., robot_cfg, drop_cfg))

    s.prepare_transfer = Mock(side_effect=prepare_transfer)
    s.recovery = Mock(return_value=True)
    s.prompt = Mock(side_effect=AssertionError('automatic replanning must not prompt'))
    patches = {
        'CameraStream': Mock(return_value=s.stream), 'StopRequest': Mock(return_value=s.stop),
        'connect_robot': Mock(return_value=s.robot), 'RerunViz': Mock(return_value=s.viz),
        'build_detector': Mock(return_value=s.detector),
        'load_hand_eye': Mock(return_value=np.eye(4)), 'load_payload_check': Mock(return_value=None),
        'go_home': s.home, 'detect_frame': detect, 'select_grasp': select,
        'prepare_pick': prepare_pick, 'approach_blended': approach,
        'prepare_transfer': s.prepare_transfer, 'recover_unclosed_pick': s.recovery,
        'lift_and_transfer_blended': Mock(return_value=True),
        'gripper_segments_px': Mock(return_value=[]), 'wait_user': s.prompt,
        '_read_input': s.prompt,
    }
    for name, replacement in patches.items():
        monkeypatch.setattr(demo, name, replacement)
    monkeypatch.setattr(gripper_module, 'GripperCtl', Mock(return_value=s.gripper))
    monkeypatch.setattr(demo.time, 'monotonic', lambda: s.now)
    monkeypatch.setattr(demo.time, 'perf_counter', lambda: s.now)
    monkeypatch.setattr(demo.time, 'sleep', advance)
    return s


def test_visualization_receives_selected_candidate_and_remaining_pool(loop, monkeypatch):
    s = loop
    select = demo.select_grasp

    def reject_first(pool, *args, **kwargs):
        report = select(pool[1:], *args, **kwargs)
        report.selected.index = 1
        report.rejected = [(0, 'motion rejected')]
        return report

    monkeypatch.setattr(demo, 'select_grasp', reject_first)
    assert demo.run(s.cfg, auto=True)['success'] == 1
    shown, selected, _ = s.viz.log_selected.call_args.args
    assert len(shown) == 1
    assert selected.index == 1
    np.testing.assert_allclose(shown[0].translation, selected.p_base)
    assert shown[0].score == selected.score == .8
    assert ('approach', .45) in s.events


def test_late_rejection_returns_unclosed_then_excludes_point_and_reinfers(loop):
    s = loop
    accepted = s.prepare_transfer.side_effect
    attempts = [0]

    def prepare(*args, **kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            s.events.append(('plan_rejected',))
            raise PlanRejected('all alternative return routes rejected')
        return accepted(*args, **kwargs)

    def recover(*args, **kwargs):
        s.gripper.grip.assert_not_called()
        s.gripper.release.assert_not_called()
        kwargs['check']()
        s.events.append(('reverse_unclosed',))
        return True

    s.prepare_transfer.side_effect = prepare
    s.recovery.side_effect = recover
    stats = demo.run(s.cfg, auto=True)
    assert stats == dict(cycles=2, success=1, fail=0, empty=0)
    assert s.detections == 2
    np.testing.assert_allclose(s.selections[0][:, 0], [.3, .45])
    np.testing.assert_allclose(s.selections[1][:, 0], [.45])
    ordered = [event[0] for event in s.events if event[0] in (
        'detect', 'selected', 'approach', 'plan_rejected', 'reverse_unclosed', 'release')]
    assert ordered == ['detect', 'selected', 'approach', 'plan_rejected', 'reverse_unclosed',
                       'detect', 'selected', 'approach', 'release']
    frames = [event[1] for event in s.events if event[0] == 'detect']
    assert frames[1] > frames[0]
    captures = [event for event in s.events if event[0] == 'capture']
    assert captures[-1][2] is True  # explicit new frame after return to the scan pose
    assert s.home.call_count == 2  # startup + controlled exit; recovery already reached scan
    assert s.sleep_calls == pytest.approx([.3, .3])
    assert [call.args[2] for call in s.viz.log_outcome.call_args_list] == ['replan', 'success']
    s.gripper.grip.assert_called_once()
    s.recovery.assert_called_once()
    s.prompt.assert_not_called()


def test_rejected_point_expires_after_exhausted_retry_round_and_automatic_wait(loop):
    s = loop
    s.grasp_count = 1
    s.stop_after = 7  # bound the test even if a permanent blacklist prevents progress
    accepted = s.prepare_transfer.side_effect
    attempts = [0]

    def prepare(*args, **kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            raise PlanRejected('all return routes rejected at measured grasp')
        return accepted(*args, **kwargs)

    s.prepare_transfer.side_effect = prepare
    stats = demo.run(s.cfg, auto=True)
    assert stats == dict(cycles=3, success=1, fail=0, empty=0)
    assert s.detections == 4  # pick, two excluded-point attempts, pick after the wait
    assert [len(pool) for pool in s.selections] == [1, 0, 0, 1]
    assert s.selections[-1][0, 0] == pytest.approx(.3)
    assert s.now >= s.cfg['retry']['no_candidate_wait_s']
    assert [event for event in s.events if event[0] == 'capture'][-1][2] is True
    s.recovery.assert_called_once()
    s.gripper.grip.assert_called_once()
    s.prompt.assert_not_called()


def test_actual_fault_aborts_main_loop_without_reselection_or_exit_home(loop):
    s = loop

    def fault(*args, **kwargs):
        s.robot.arm.get_err_warn_code.return_value = 0, [31, 14]
        raise RuntimeError('latched controller C31')

    s.prepare_transfer.side_effect = fault
    assert demo.run(s.cfg, auto=True) == dict(cycles=1, success=0, fail=0, empty=0)
    assert s.detections == 1
    s.recovery.assert_not_called()
    s.gripper.grip.assert_not_called()
    s.gripper.release.assert_not_called()
    s.home.assert_called_once()  # initialization only; fault exit cannot move home
    s.robot.arm.clean_error.assert_not_called()
    assert s.robot.arm.get_err_warn_code.return_value == (0, [31, 14])
    s.robot.disconnect.assert_called_once()
    assert s.viz.log_outcome.call_args.args[2] == 'abort'


@pytest.mark.parametrize('policy,radius', [('reject', 0), ('report', 0), ('report', 20)])
def test_live_loop_passes_full_frame_geometry_check_and_records_it(loop, monkeypatch, capsys, policy, radius):
    from pathlib import Path
    from efg.config import load_config
    s = loop
    cfg = load_config()
    s.cfg['gripper'] = cfg['gripper']
    s.cfg['execution_collision'] = cfg['execution_collision']
    s.cfg['execution_collision']['insertion_policy'] = policy
    s.cfg['robot']['pregrasp_blend_radius_mm'] = radius
    checked = []
    info = dict(clear=policy == 'reject', gap_m=.04, sweep_m=.1, clearance_m=.003,
                voxel_size_m=.003, occupied_voxels=12 if policy == 'report' else 0,
                backoff_m=0., policy=policy, enforced=policy != 'report',
                configured_pregrasp_blend_radius_mm=radius, blended_entry_modeled=False)
    def geometry(c):
        checked.append(c.T_tcp_grasp.copy())
        c.execution_geometry = info.copy()
        return c
    fake = SimpleNamespace(prepare=geometry)
    factory = Mock(return_value=fake)
    monkeypatch.setattr(demo.ExecutionScene, 'from_frame', factory)
    original_select = demo.select_grasp
    def select(pool, T, cfg, robot=None, *, candidate_prepare, geometry_prepare):
        assert geometry_prepare == geometry
        return original_select(pool, T, cfg, robot,
                               candidate_prepare=lambda c: candidate_prepare(geometry_prepare(c)))
    monkeypatch.setattr(demo, 'select_grasp', select)
    stats = demo.run(s.cfg, auto=True)
    assert stats['success'] == 1 and checked
    args = factory.call_args.args
    assert args[0].shape == (2, 2)  # complete captured depth, not detection output
    files = list(Path(s.cfg['output']['dir']).rglob('*_execution_geometry.json'))
    assert len(files) == 1
    saved = json.loads(files[0].read_text())
    assert saved['selected']['check'] == info
    np.testing.assert_allclose(saved['selected']['T_base_tcp_grasp'], checked[0])
    output = capsys.readouterr().out
    assert ('점군 진단' in output) == (policy == 'report')
    assert ('실물 접근' in output) == (policy == 'reject')
    assert ('pre-grasp 연결 곡선은 미검사' in output) == (radius > 0)


@pytest.mark.parametrize('policy', ['reject', 'trim', None])
def test_enforced_blended_final_approach_is_rejected_before_robot_connection(loop, policy):
    from efg.config import load_config
    s = loop
    cfg = load_config()
    s.cfg['gripper'] = cfg['gripper']
    s.cfg['execution_collision'] = cfg['execution_collision']
    if policy is None:
        s.cfg['execution_collision'].pop('insertion_policy')
    else:
        s.cfg['execution_collision']['insertion_policy'] = policy
    s.cfg['robot']['pregrasp_blend_radius_mm'] = 20.
    with pytest.raises(ValueError, match='pregrasp_blend_radius_mm=0'):
        demo.run(s.cfg, auto=True)
    demo.connect_robot.assert_not_called()


@pytest.mark.parametrize('radius', [-1., float('nan'), float('inf')])
def test_report_rejects_invalid_blend_radius_before_robot_connection(loop, radius):
    from efg.config import load_config
    s = loop
    cfg = load_config()
    s.cfg['gripper'] = cfg['gripper']
    s.cfg['execution_collision'] = cfg['execution_collision']
    s.cfg['robot']['pregrasp_blend_radius_mm'] = radius
    with pytest.raises(ValueError, match='pregrasp_blend_radius_mm'):
        demo.run(s.cfg, auto=True)
    demo.connect_robot.assert_not_called()


def test_auto_floor_correction_reaches_planning_and_actual_approach(loop, monkeypatch, capsys):
    s = loop
    s.cfg['floor_limit'] = dict(enabled=True, source='plane', plane_z_m=0.,
                               clearance_m=.008, min_insertion_m=.010)
    s.cfg['selection'].update(approach_extra_m=.05, use_grasp_depth=False)
    select = demo.select_grasp
    prepare = demo.prepare_pick
    planned = []

    def low_candidate(pool, T_base_cam, cfg, robot=None, *, candidate_prepare, floor_map=None):
        assert floor_map is not None
        def correct(cand):
            cand.T_tcp_grasp[:3, :3] = np.diag([-1., 1., -1.])
            cand.T_tcp_grasp[2, 3] = .003647913
            cand.p_base = cand.T_tcp_grasp[:3, 3] - .05 * cand.T_tcp_grasp[:3, 2]
            cand.T_tcp_pre = cand.T_tcp_grasp.copy()
            cand.T_tcp_pre[2, 3] += .1
            cand.T_tcp_lift = cand.T_tcp_grasp.copy()
            cand.T_tcp_lift[2, 3] += .3
            return candidate_prepare(cand)
        return select(pool, T_base_cam, cfg, robot, candidate_prepare=correct)

    def checked(robot, cand, cfg, **kwargs):
        assert cand.T_tcp_grasp[2, 3] == pytest.approx(.008)
        planned.append(cand)
        return prepare(robot, cand, cfg, **kwargs)

    approach = Mock(wraps=demo.approach_blended)
    monkeypatch.setattr(demo, 'select_grasp', low_candidate)
    monkeypatch.setattr(demo, 'prepare_pick', checked)
    monkeypatch.setattr(demo, 'approach_blended', approach)
    assert demo.run(s.cfg, auto=True)['success'] == 1
    assert len(planned) == 1
    np.testing.assert_allclose(approach.call_args.args[1], planned[0].T_tcp_pre)
    np.testing.assert_allclose(approach.call_args.args[2], planned[0].T_tcp_grasp)
    assert s.prepare_transfer.call_args.args[1][2, 3] == pytest.approx(.108)
    output = capsys.readouterr().out
    assert '평면 바닥 base Z 0.0 mm' in output
    assert '삽입 4.4 mm 축소' in output
    s.prompt.assert_not_called()


@pytest.mark.parametrize('exhausted', ['detection', 'selection'])
def test_automatic_exhaustion_waits_and_retries_new_frames_without_prompt(loop, exhausted):
    s = loop
    s.empty = exhausted == 'detection'
    s.reject_selection = exhausted == 'selection'
    s.stop_after = 4  # two complete rounds, each with an initial + fresh retry
    stats = demo.run(s.cfg, auto=True)
    assert stats == dict(cycles=2, success=0, fail=0, empty=0)
    frames = [event[1] for event in s.events if event[0] == 'detect']
    assert len(frames) == 4 and len(set(frames)) == 4
    assert sum(event[2] for event in s.events if event[0] == 'capture') >= 2
    assert s.now >= 2 * .3 + s.cfg['retry']['no_candidate_wait_s']
    s.prompt.assert_not_called()
    s.gripper.pre_open.assert_not_called()
    s.gripper.grip.assert_not_called()
    s.recovery.assert_not_called()
    s.prepare_transfer.assert_not_called()


@pytest.fixture
def scale_loop(loop, monkeypatch):
    """Real pilot journal and controller loop; all device I/O stays simulated."""
    s = loop
    s.cfg['scale_pilot'] = {'enabled': True, 'min_increase_g': 5.}
    s.cfg['output']['save_cycles'] = True
    s.weights = [100, 120]
    s.pilot = None
    s.report_interval_s = 1.
    s.stop_after_pilot_trials = 1
    s.completed_pilot_trials = 0

    class Reader:
        reads = 0

        def open(self):
            return self

        def close(self):
            pass

        def now(self):
            return s.now

        def read_stable(self, timeout_s, *, config, on_sample):
            self.reads += 1
            value = s.weights.pop(0)
            if isinstance(value, Exception):
                raise value
            s.events.append(('weigh', value))
            tracker = StabilityTracker(config)
            for _ in range(10):
                s.now += s.report_interval_s
                raw = bytes([3, 4, 2, 0]) + value.to_bytes(2, 'little')
                sample = decode_report(raw, monotonic_s=s.now)
                on_sample(sample)
                stable = tracker.add(sample)
                if stable is not None:
                    return stable
            raise AssertionError('fixture did not reach a stable weight')

    s.reader = Reader()

    class Pilot(DeliveryPilot):
        def finish(self, *args, **kwargs):
            result = super().finish(*args, **kwargs)
            if result['execution'] != 'not_executed':
                s.completed_pilot_trials += 1
                if s.completed_pilot_trials >= s.stop_after_pilot_trials:
                    s.stream.quit_requested = True
            return result

    def pilot(settings, outdir):
        s.pilot = Pilot(settings, outdir, reader=s.reader)
        return s.pilot

    def grip(*, check, on_command, metrics=None):
        check()
        on_command('requested')
        s.events.append(('close_send',))
        on_command('acknowledged', True)
        return True, 20.

    s.gripper.grip.side_effect = grip
    s.gripper.release.side_effect = lambda *a, **k: (s.events.append(('release',)) or True)
    monkeypatch.setattr(demo, 'DeliveryPilot', pilot)
    for name in ('write_manifest', 'save_detection', 'draw_overlay', 'draw_score_grippers'):
        monkeypatch.setattr(demo, name, Mock())
    return s


@pytest.mark.parametrize('exception', [False, True])
def test_direct_cli_saves_motion_details_without_runner_even_on_exception(scale_loop, monkeypatch, exception):
    from pathlib import Path
    from efg.camera import CameraError
    s = scale_loop

    def approach(*args, metrics, **kwargs):
        metrics.update(failure_message='saved approach failure',
                       fault_snapshot={'error': 31, 'native_fault_info': [6, .143, 7.854]})
        if exception:
            raise CameraError('camera after command')
        return False

    monkeypatch.setattr(demo, 'approach_blended', approach)
    demo.run(s.cfg, auto=True)  # controller=None, simulated equipment
    files = list(Path(s.cfg['output']['dir']).rglob('*_motion.json'))
    assert len(files) == 1
    saved = json.loads(files[0].read_text())
    assert saved['approach_execution']['fault_snapshot']['error'] == 31
    assert saved['approach_execution']['arrived'] is False
    assert saved['outcome'] == ('exception' if exception else 'abort')
    s.gripper.grip.assert_not_called()


@pytest.mark.parametrize('retryable', [True, False])
def test_transfer_failure_preserves_full_reason_in_cycle_artifact(scale_loop, retryable):
    from pathlib import Path

    s = scale_loop
    reason = '상승 경로 준비 실패: IK 불가 (SDK code=10, TCP=[...]); 실측 관절=[...]'
    s.prepare_transfer.side_effect = PlanRejected(reason) if retryable else RuntimeError(reason)

    def recovered(*args, **kwargs):
        s.stream.quit_requested = True
        return True

    s.recovery.side_effect = recovered
    assert demo.run(s.cfg, auto=True)['success'] == 0
    paths = list(Path(s.cfg['output']['dir']).rglob('*_planning_failure.json'))
    assert len(paths) == 1
    saved = json.loads(paths[0].read_text())
    assert saved['reason'] == reason
    assert saved['retryable'] is retryable
    assert saved['stage'] == 'transfer_planning'
    assert len(saved['T_base_tcp_grasp']) == 4
    s.gripper.grip.assert_not_called()
    s.robot.arm.clean_error.assert_not_called()


def test_scale_loop_measures_after_home_and_counts_one_delivery(scale_loop):
    s = scale_loop
    stats = demo.run(s.cfg, auto=True)
    assert stats['success'] == 1  # transfer completed
    assert stats['delivery']['executed'] == stats['delivery']['detected'] == 1
    assert stats['delivery']['provisional_delivery_rate_pct'] == 100
    assert stats['delivery']['delivered_count'] is None
    order = [e[0] for e in s.events if e[0] in ('home', 'weigh', 'approach', 'close_send', 'release')]
    assert order == ['home', 'weigh', 'approach', 'close_send', 'release', 'home', 'weigh']
    records = [json.loads(line) for line in (s.pilot.outdir / 'delivery_events.jsonl').read_text().splitlines()]
    trial = next(r for r in records if r['type'] == 'trial_result')
    assert trial['metadata']['input_prefix'] == 'cycle001_attempt00'
    assert len(trial['metadata']['grasp_camera']) == 17
    assert trial['metadata']['T_base_tcp_grasp'][3] == [0., 0., 0., 1.]


@pytest.mark.parametrize('report_interval, window, extra_wait', [
    (1., 1., 0.),  # Normal pilot: two fresh reports already cover camera settling.
    (.05, .04, .2),  # A shorter configured measurement still waits the remainder.
])
def test_scale_post_weighing_counts_toward_camera_settling_but_not_next_baseline(
        scale_loop, report_interval, window, extra_wait):
    s = scale_loop
    s.cfg['scale_pilot']['stability'] = {'min_samples': 2, 'window_s': window}
    s.report_interval_s = report_interval
    s.stop_after_pilot_trials = 2
    s.weights = [100, 120, 135, 155]  # The new baseline must observe the changed load.

    stats = demo.run(s.cfg, auto=True)

    assert stats['delivery']['executed'] == stats['delivery']['detected'] == 2
    assert s.sleep_calls == pytest.approx([.3] + ([extra_wait] if extra_wait else []))
    assert s.capture_times[-1] - s.home_times[1] == pytest.approx(
        max(.3, 2 * report_interval))
    assert s.reader.reads == 4
    assert [e[1] for e in s.events if e[0] == 'weigh'] == [100, 120, 135, 155]
    records = [json.loads(line) for line in
               (s.pilot.outdir / 'delivery_events.jsonl').read_text().splitlines()]
    trials = [r for r in records if r['type'] == 'trial_result']
    assert [r['delta_g'] for r in trials] == [20., 20.]
    assert trials[1]['baseline']['start_monotonic_s'] > trials[0]['post']['end_monotonic_s']


def test_scale_baseline_error_prevents_approach_and_close(scale_loop):
    s = scale_loop
    s.weights = [ScaleTimeout('unstable baseline')]
    stats = demo.run(s.cfg, auto=True)
    assert stats['delivery']['executed'] == 0
    assert stats['delivery']['nonexecuted'] == 1
    s.gripper.grip.assert_not_called()
    assert not any(e[0] == 'approach' for e in s.events)
    s.home.assert_called_once()  # startup only


def test_scale_post_error_preserves_executed_attempt_and_control_success(scale_loop):
    s = scale_loop
    s.weights = [100, ScaleTimeout('unstable after release')]
    stats = demo.run(s.cfg, auto=True)
    assert stats['success'] == 1
    assert stats['delivery']['executed'] == stats['delivery']['unresolved'] == 1
    assert stats['delivery']['not_detected'] == 0
    assert stats['delivery']['provisional_delivery_rate_pct'] is None
    assert s.home.call_count == 2  # startup + post-release, no fault-exit move


def test_scale_close_ack_then_fault_does_not_home_or_measure_again(scale_loop, monkeypatch):
    s = scale_loop
    monkeypatch.setattr(demo, 'lift_and_transfer_blended', Mock(return_value=False))
    stats = demo.run(s.cfg, auto=True)
    assert stats['delivery']['executed'] == stats['delivery']['unresolved'] == 1
    assert s.reader.reads == 1
    s.home.assert_called_once()
    s.gripper.release.assert_not_called()


@pytest.mark.parametrize('transfer_ok', [True, False])
def test_passive_report_and_close_events_reach_cli_artifacts(scale_loop, monkeypatch, transfer_ok):
    from efg.motion_evidence import MotionEvidence
    s = scale_loop
    s.robot.arm.default_is_radian = True
    recorder = MotionEvidence(s.robot.arm)
    s.robot.arm._efg_motion_evidence = recorder

    def transfer(*args, **kwargs):
        recorder._report(dict(joints=[.1] * 7, cartesian=[350, -49, 129, 3.04, .15, -.12],
                              state=2 if transfer_ok else 4,
                              error_code=0 if transfer_ok else 24, warn_code=0, cmdnum=0))
        return transfer_ok

    monkeypatch.setattr(demo, 'lift_and_transfer_blended', transfer)
    stats = demo.run(s.cfg, auto=True)
    assert stats['success'] == int(transfer_ok)
    saved = json.loads((s.pilot.outdir / 'cycle001_attempt00_motion.json').read_text())
    evidence = saved['controller_evidence']
    assert evidence['summary']['error_codes'] == ([] if transfer_ok else [24])
    events = [event['event'] for event in evidence['events']]
    assert events.index('gripper_close_requested') < events.index('gripper_close_acknowledged')
    assert events[-1] == 'execution_end'
    last = json.loads((s.pilot.outdir / 'last_controller_evidence.json').read_text())
    assert last['samples'] == evidence['samples']
    if not transfer_ok:
        s.home.assert_called_once()
        s.gripper.release.assert_not_called()


def test_scale_replan_is_not_an_executed_grasp(scale_loop):
    s = scale_loop
    s.weights = [100, 100, 120]
    accepted = s.prepare_transfer.side_effect
    attempts = [0]

    def prepare(*args, **kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            raise PlanRejected('pre-close route rejected')
        return accepted(*args, **kwargs)

    s.prepare_transfer.side_effect = prepare
    stats = demo.run(s.cfg, auto=True)
    assert stats['delivery']['nonexecuted'] == 1
    assert stats['delivery']['executed'] == stats['delivery']['detected'] == 1
    assert s.reader.reads == 3
    assert s.sleep_calls == pytest.approx([.3, .3])
    s.gripper.grip.assert_called_once()


def test_scale_stop_after_release_preserves_pending_result(scale_loop):
    s = scale_loop

    def release(*args, **kwargs):
        s.stop.requested = True
        return True

    s.gripper.release.side_effect = release
    stats = demo.run(s.cfg, auto=True)
    assert stats['success'] == 1
    assert stats['delivery']['unresolved'] == 1
    assert s.reader.reads == 1


def test_scale_pending_trial_survives_another_device_cleanup_error(scale_loop):
    s = scale_loop
    s.gripper.grip.side_effect = lambda **kw: (kw['on_command']('requested') or
                                              (_ for _ in ()).throw(OSError('link lost')))
    s.viz.close.side_effect = RuntimeError('viewer cleanup failed')
    with pytest.raises(OSError, match='link lost'):
        demo.run(s.cfg, auto=True)
    summary = json.loads((s.pilot.outdir / 'delivery_summary.json').read_text())
    assert summary['execution_unknown'] == 1
    assert summary['executed'] == summary['nonexecuted'] == 0
    s.home.assert_called_once()
    s.detector.close.assert_called_once()
    s.stream.stop.assert_called_once()
    s.gripper.disconnect.assert_called_once()
    s.robot.disconnect.assert_called_once()


@pytest.mark.parametrize('failed_device', ['viewer', 'detector', 'camera', 'gripper'])
def test_device_cleanup_error_does_not_skip_remaining_disconnects(loop, failed_device):
    s = loop
    actions = {'viewer': s.viz.close, 'detector': s.detector.close,
               'camera': s.stream.stop, 'gripper': s.gripper.disconnect}
    actions[failed_device].side_effect = RuntimeError(f'{failed_device} cleanup failed')
    with pytest.raises(RuntimeError, match=f'{failed_device} cleanup failed'):
        demo.run(s.cfg, auto=True)
    for action in actions.values():
        action.assert_called_once()
    s.robot.disconnect.assert_called_once()
    s.stop.restore.assert_called_once()


def test_exit_home_failure_is_reported_after_all_devices_disconnect(loop):
    s = loop
    s.home.side_effect = [None, RuntimeError('home motion failed')]
    with pytest.raises(RuntimeError, match='home motion failed'):
        demo.run(s.cfg, auto=True)
    assert s.home.call_count == 2
    s.stream.stop.assert_called_once()
    s.gripper.disconnect.assert_called_once()
    s.robot.disconnect.assert_called_once()


def test_scale_invalid_threshold_fails_before_any_hardware(scale_loop):
    s = scale_loop
    s.cfg['scale_pilot']['min_increase_g'] = None
    with pytest.raises(ValueError, match='min_increase_g'):
        demo.run(s.cfg, auto=True)
    demo.CameraStream.assert_not_called()
    demo.connect_robot.assert_not_called()
    s.gripper.connect.assert_not_called()


@pytest.fixture
def overlap_scale_loop(scale_loop):
    """A private scale clock and event gates expose overlap without timed sleeps."""
    s = scale_loop
    s.cfg['scale_pilot']['overlap_measurements'] = True

    class Reader:
        def __init__(self):
            self.reads = 0
            self.clock = 0.
            self.lock = threading.Lock()
            self.active = False
            self.closed = False
            self.started = {i: threading.Event() for i in range(1, 9)}
            self.done = {i: threading.Event() for i in range(1, 9)}
            self.gates = {}

        def open(self):
            return self

        def now(self):
            with self.lock:
                return self.clock

        def close(self):
            with self.lock:
                assert not self.active, 'Scale reader closed while a worker was measuring'
                self.closed = True
            s.events.append(('reader_closed',))

        def read_stable(self, timeout_s, *, config, on_sample):
            with self.lock:
                assert not self.closed
                assert not self.active, 'Two scale measurements ran concurrently'
                self.active = True
                self.reads += 1
                index = self.reads
                value = s.weights.pop(0)
            s.events.append(('measure_start', index))
            self.started[index].set()
            try:
                gate = self.gates.get(index)
                if gate is not None:
                    assert gate.wait(3), f'Measurement {index} never overlapped its expected activity'
                if isinstance(value, Exception):
                    raise value
                tracker = StabilityTracker(config)
                for _ in range(10):
                    with self.lock:
                        self.clock += 1.
                        stamp = self.clock
                    raw = (value if isinstance(value, bytes)
                           else bytes([3, 4, 2, 0]) + value.to_bytes(2, 'little'))
                    reading = decode_report(raw, monotonic_s=stamp)
                    on_sample(reading)
                    stable = tracker.add(reading)
                    if stable is not None:
                        s.events.append(('measure_ready', index))
                        return stable
                raise AssertionError('fixture did not reach stable weight')
            finally:
                with self.lock:
                    self.active = False
                s.events.append(('measure_done', index))
                self.done[index].set()

    s.reader = Reader()
    yield s
    for gate in s.reader.gates.values():
        gate.set()


def _pilot_records(s):
    return [json.loads(line) for line in
            (s.pilot.outdir / 'delivery_events.jsonl').read_text().splitlines()]


def test_overlapped_cleanup_interrupt_still_closes_other_devices(overlap_scale_loop, monkeypatch):
    s = overlap_scale_loop
    close = demo.ScaleMeasurementWorker.close

    def interrupted_close(worker):
        close(worker)
        raise KeyboardInterrupt('interrupt after scale worker joined')

    monkeypatch.setattr(demo.ScaleMeasurementWorker, 'close', interrupted_close)
    with pytest.raises(KeyboardInterrupt, match='worker joined'):
        demo.run(s.cfg, auto=True)
    assert s.reader.closed and not s.reader.active
    s.stream.stop.assert_called_once()
    s.gripper.disconnect.assert_called_once()
    s.robot.disconnect.assert_called_once()
    s.stop.restore.assert_called_once()
    assert _pilot_records(s)[-1]['type'] == 'end'


def test_overlapped_baseline_runs_during_approach_but_finishes_before_close(
        overlap_scale_loop, monkeypatch):
    s = overlap_scale_loop
    gate = s.reader.gates[1] = threading.Event()
    original_approach, original_grip = demo.approach_blended, s.gripper.grip.side_effect
    main_thread = threading.current_thread()

    def check_camera_on_main():
        assert threading.current_thread() is main_thread, 'Camera guard ran in scale worker'

    def approach(*args, **kwargs):
        assert s.reader.started[1].wait(3)
        assert not s.reader.done[1].is_set()
        result = original_approach(*args, **kwargs)
        s.events.append(('approach_while_baseline_pending',))
        gate.set()
        return result

    def grip(**kwargs):
        assert s.reader.done[1].is_set()
        return original_grip(**kwargs)

    s.stream.raise_if_failed.side_effect = check_camera_on_main
    s.gripper.grip.side_effect = grip
    monkeypatch.setattr(demo, 'approach_blended', approach)
    stats = demo.run(s.cfg, auto=True)
    assert stats['delivery']['executed'] == stats['delivery']['detected'] == 1
    assert s.gripper.grip.call_count == 1
    names = [event[0] for event in s.events]
    assert names.index('approach_while_baseline_pending') < names.index('measure_ready')
    assert names.index('measure_ready') < names.index('close_send')
    assert names[-1] == 'reader_closed'
    assert s.reader.closed


@pytest.mark.parametrize('positive_detection', ['stable', 'first_increase'])
def test_overlapped_post_allows_next_inference_and_plan_before_fresh_baseline(
        overlap_scale_loop, monkeypatch, positive_detection):
    s = overlap_scale_loop
    s.cfg['scale_pilot']['positive_detection'] = positive_detection
    s.stop_after_pilot_trials = 2
    s.weights = [100, 120, 135, 155]
    gate = s.reader.gates[2] = threading.Event()
    original_select = demo.select_grasp

    def select(*args, **kwargs):
        if s.detections == 2:
            assert s.reader.started[2].wait(3)
            assert not s.reader.done[2].is_set()
            result = original_select(*args, **kwargs)
            s.events.append(('next_plan_while_post_pending',))
            gate.set()
            return result
        return original_select(*args, **kwargs)

    monkeypatch.setattr(demo, 'select_grasp', select)
    stats = demo.run(s.cfg, auto=True)
    assert stats['delivery']['executed'] == stats['delivery']['detected'] == 2
    assert s.reader.reads == 4
    assert s.gripper.grip.call_count == 2
    records = _pilot_records(s)
    trials = [record for record in records if record['type'] == 'trial_result']
    assert [trial['delta_g'] for trial in trials] == [20., 20.]
    assert [trial['baseline']['weight_g'] for trial in trials] == [100., 135.]
    first_result = records.index(trials[0])
    second_begin = next(i for i, r in enumerate(records)
                        if r['type'] == 'trial_begin' and r['trial_id'] == trials[1]['trial_id'])
    assert first_result < second_begin
    assert trials[1]['baseline']['start_monotonic_s'] > trials[0]['post']['end_monotonic_s']
    assert s.events.index(('next_plan_while_post_pending',)) < s.events.index(('measure_done', 2))
    assert s.events.index(('measure_done', 2)) < s.events.index(('measure_start', 3))
    assert s.reader.closed


def test_overlapped_direct_threshold_continues_after_zero_change_then_detects_one_ounce_step(
        overlap_scale_loop):
    s = overlap_scale_loop
    s.cfg['scale_pilot'].update(min_increase_g=1., threshold_rule='direct',
                                positive_detection='first_increase')
    s.stop_after_pilot_trials = 2
    s.weights = [bytes([3, 4, 11, 255]) + value.to_bytes(2, 'little')
                 for value in (32, 32, 32, 33)]

    stats = demo.run(s.cfg, auto=True)

    assert stats['success'] == 2  # Both transfers completed; only one delivered weight.
    assert stats['delivery']['executed'] == 2
    assert stats['delivery']['detected'] == stats['delivery']['not_detected'] == 1
    assert stats['delivery']['unresolved'] == 0
    assert stats['delivery']['provisional_delivery_rate_pct'] == 50
    assert s.gripper.grip.call_count == 2
    assert s.reader.reads == 4
    trials = [r for r in _pilot_records(s) if r['type'] == 'trial_result']
    assert [r['delivery_detected'] for r in trials] == [False, True]
    assert [r['reason'] for r in trials] == ['below_detection_threshold', 'increase_detected']
    assert [r['delta_g'] for r in trials] == pytest.approx([0., 2.8349523125])
    assert [r['post']['method'] for r in trials] == ['stable', 'first_increase']
    assert all(r['threshold_rule'] == 'direct' for r in trials)
    assert trials[1]['baseline']['start_monotonic_s'] > trials[0]['post']['end_monotonic_s']
    assert s.reader.closed


def test_overlapped_baseline_failure_after_approach_blocks_close(overlap_scale_loop, monkeypatch):
    s = overlap_scale_loop
    s.weights = [ScaleTimeout('unstable concurrent baseline')]
    gate = s.reader.gates[1] = threading.Event()
    original_approach = demo.approach_blended

    def approach(*args, **kwargs):
        assert s.reader.started[1].wait(3)
        assert not s.reader.done[1].is_set()
        result = original_approach(*args, **kwargs)
        gate.set()
        return result

    monkeypatch.setattr(demo, 'approach_blended', approach)
    stats = demo.run(s.cfg, auto=True)
    assert any(event[0] == 'approach' for event in s.events)
    s.gripper.grip.assert_not_called()
    assert stats['delivery']['executed'] == 0
    assert stats['delivery']['nonexecuted'] == 1
    assert s.reader.closed and s.reader.done[1].is_set()
    assert s.events.index(('measure_done', 1)) < s.events.index(('reader_closed',))


def test_overlapped_post_failure_blocks_next_close_after_inference(overlap_scale_loop, monkeypatch):
    s = overlap_scale_loop
    s.weights = [100, ScaleTimeout('unstable concurrent post')]
    gate = s.reader.gates[2] = threading.Event()
    original_select = demo.select_grasp

    def select(*args, **kwargs):
        if s.detections == 2:
            assert s.reader.started[2].wait(3)
            result = original_select(*args, **kwargs)
            gate.set()
            return result
        return original_select(*args, **kwargs)

    monkeypatch.setattr(demo, 'select_grasp', select)
    stats = demo.run(s.cfg, auto=True)
    assert s.detections == 2
    assert stats['success'] == 1
    assert stats['delivery']['executed'] == stats['delivery']['unresolved'] == 1
    assert s.gripper.grip.call_count == 1
    assert s.reader.reads == 2
    assert s.reader.closed and s.reader.done[2].is_set()


@pytest.mark.parametrize('missing', ['detection', 'selection'])
def test_overlapped_post_finishes_before_recording_next_nonexecuted_cycle(
        overlap_scale_loop, monkeypatch, missing):
    s = overlap_scale_loop
    s.stop_after_pilot_trials = 99
    s.stop_after = 3
    gate = s.reader.gates[2] = threading.Event()
    original_detect = demo.detect_frame

    def detect(*args, **kwargs):
        if s.detections == 1:
            assert s.reader.started[2].wait(3)
            assert not s.reader.done[2].is_set()
            s.empty = missing == 'detection'
            s.reject_selection = missing == 'selection'
            result = original_detect(*args, **kwargs)
            gate.set()
            return result
        return original_detect(*args, **kwargs)

    monkeypatch.setattr(demo, 'detect_frame', detect)
    stats = demo.run(s.cfg, auto=True)
    assert stats['delivery']['executed'] == stats['delivery']['detected'] == 1
    assert stats['delivery']['nonexecuted'] >= 1
    assert s.gripper.grip.call_count == 1
    records = _pilot_records(s)
    trials = [r for r in records if r['type'] == 'trial_result']
    assert trials[0]['execution'] == 'executed'
    assert all(trial['execution'] == 'not_executed' for trial in trials[1:])
    assert s.reader.closed


@pytest.mark.parametrize('other_cleanup_error', [False, True])
def test_overlapped_cleanup_joins_worker_before_reader_close(
        overlap_scale_loop, monkeypatch, other_cleanup_error):
    s = overlap_scale_loop
    gate = s.reader.gates[2] = threading.Event()
    original_detect = demo.detect_frame
    original_close = demo.ScaleMeasurementWorker.close

    def detect(*args, **kwargs):
        if s.detections == 1:
            assert s.reader.started[2].wait(3)
            assert not s.reader.done[2].is_set()
            raise demo.CameraError('camera stopped while post weight was pending')
        return original_detect(*args, **kwargs)

    def close(worker):
        assert s.reader.active
        s.events.append(('worker_join_start',))
        worker.cancel()
        gate.set()
        original_close(worker)
        assert s.reader.done[2].is_set()
        s.events.append(('worker_join_done',))

    monkeypatch.setattr(demo, 'detect_frame', detect)
    monkeypatch.setattr(demo.ScaleMeasurementWorker, 'close', close)
    if other_cleanup_error:
        s.viz.close.side_effect = RuntimeError('viewer teardown failed')
        with pytest.raises(RuntimeError, match='viewer teardown failed'):
            demo.run(s.cfg, auto=True)
    else:
        stats = demo.run(s.cfg, auto=True)
        assert stats['delivery']['executed'] == stats['delivery']['unresolved'] == 1
    summary = json.loads((s.pilot.outdir / 'delivery_summary.json').read_text())
    assert summary['executed'] == summary['unresolved'] == 1
    assert s.events.index(('worker_join_start',)) < s.events.index(('measure_done', 2))
    assert s.events.index(('measure_done', 2)) < s.events.index(('worker_join_done',))
    assert s.events.index(('worker_join_done',)) < s.events.index(('reader_closed',))
    assert s.reader.closed
    assert s.gripper.grip.call_count == 1


def test_stop_during_next_plan_does_not_close_or_start_new_trial(overlap_scale_loop, monkeypatch):
    s = overlap_scale_loop
    s.stop_after_pilot_trials = 99
    gate = s.reader.gates[2] = threading.Event()
    original_select = demo.select_grasp

    def select(*args, **kwargs):
        result = original_select(*args, **kwargs)
        if s.detections == 2:
            assert s.reader.started[2].wait(3)
            s.stop.requested = True
            gate.set()
        return result

    monkeypatch.setattr(demo, 'select_grasp', select)
    stats = demo.run(s.cfg, auto=True)
    assert stats['delivery']['executed'] == 1
    assert s.gripper.grip.call_count == 1
    assert s.reader.reads == 2
    assert len([r for r in _pilot_records(s) if r['type'] == 'trial_begin']) == 1
    assert s.reader.closed
