"""Console protocol/limits and real demo hooks with simulated devices only."""
import json
import os
from types import SimpleNamespace

import pytest

from efg.experiment_runner import ConsoleStop, EquipmentLease, EventWriter, RunnerController
from test_cycle_replanning import loop, scale_loop, overlap_scale_loop  # shared fake hardware fixtures
from efg import demo
from efg.scale import ScaleTimeout


def controller_for(tmp_path, cfg=None, **settings):
    cfg = cfg or {'detector': {'name': 'foundgrasp'}, 'scale_pilot': {'min_increase_g': 1}}
    cfg['_console'] = {'mode': 'continuous', **settings}
    events = []
    controller = RunnerController(cfg, tmp_path, lambda kind, **data: events.append((kind, data)))
    return controller, events


def final_trials(events):
    by_id = {data['id']: data for kind, data in events if kind == 'trial'}
    return list(by_id.values())


def delivery(trial_id=1, execution='executed', detected=True):
    return dict(trial_id=trial_id, metadata={'console_trial_id': trial_id},
                execution=execution, delivery_detected=detected, reason='test',
                baseline={'weight_g': 10}, post={'weight_g': 25}, delta_g=15)


def test_execution_requires_positive_ack_and_original_result_remains_separate(tmp_path):
    ctl, events = controller_for(tmp_path)
    ctl.begin()
    ctl.close_event('requested')
    assert ctl.trials[1]['executed'] is None
    ctl.close_event('acknowledged', False)
    ctl.delivery(delivery(execution='unknown', detected=True))
    assert ctl.trials[1]['status'] == 'unresolved'
    assert ctl.trials[1]['executed'] is None
    assert ctl.reason == 'review_required'
    assert ctl.executed_count == 0
    snapshots = [data for kind, data in events if kind == 'trial']
    assert snapshots[0]['executed'] is False
    assert snapshots[1]['executed'] is None
    assert snapshots[-1]['automatic']['status'] == 'unresolved'


def test_overlapped_delivery_is_attached_to_original_trial(tmp_path):
    ctl, _ = controller_for(tmp_path, confirm_failures=True)
    ctl.begin()
    ctl.close_event('requested')
    ctl.close_event('acknowledged', True)
    ctl.begin({'next_capture': True})
    ctl.delivery(delivery(detected=False))
    assert ctl.current_id == 2
    assert ctl.trials[1]['status'] == 'failure'
    assert ctl.trials[2]['status'] == 'pending'
    assert ctl.reason == 'failure_review_required'
    ctl.complete('nonexecuted', 'stopped_before_execution')
    assert ctl.reason == 'failure_review_required'
    assert ctl.executed_count == 1


def test_timing_is_live_and_remains_bound_to_trial_through_delayed_delivery(tmp_path, monkeypatch):
    from efg import timing

    now = [0.]
    monkeypatch.setattr(timing.time, 'perf_counter', lambda: now[0])
    monkeypatch.setattr(timing.time, 'monotonic', lambda: now[0])
    ctl, events = controller_for(tmp_path)
    first = ctl.begin()
    now[0] = .3
    ctl.timing_mark('접근(폭 조절 병행)')
    first_capture = [d for k, d in events if k == 'trial'][-1]
    assert first_capture['timing'] == {'캡처·안정화': .3}
    assert not first_capture['timing_complete']
    now[0] = 2.
    ctl.timing_detail('그리퍼 폭 조절 (접근과 병행)', .7)
    ctl.finish_timing(complete=True)
    now[0] = 3.
    second = ctl.begin()
    now[0] = 4.
    ctl.timing_detail('저울 사후 잔여 대기', .4, trial_id=first)
    ctl.delivery(delivery())
    assert ctl.trials[first]['timing_total_s'] == 2.
    assert ctl.trials[first]['timing_complete']
    assert ctl.trials[first]['duration'] == 4.
    assert ctl.trials[first]['timing_details']['저울 사후 잔여 대기'] == .4
    assert ctl.trials[second]['timing_details'] == {}
    assert sum(ctl.trials[first]['timing'].values()) == 2.
    assert first_capture['timing'] == {'캡처·안정화': .3}  # Durable snapshot.
    ctl.complete('nonexecuted', 'stop_before_execution')
    assert ctl.trials[second]['timing_total_s'] == 1.
    assert not ctl.trials[second]['timing_complete']


def test_simulated_timing_separates_release_from_later_measurement(tmp_path, monkeypatch):
    from efg import experiment_runner, timing

    now = [0.]
    monkeypatch.setattr(timing.time, 'perf_counter', lambda: now[0])
    monkeypatch.setattr(timing.time, 'monotonic', lambda: now[0])

    def wait(controller, seconds):
        now[0] += seconds
        return True

    monkeypatch.setattr(experiment_runner, '_wait', wait)
    ctl, _ = controller_for(tmp_path, mode='once', simulated_step_seconds=.1)
    experiment_runner.run_simulated(ctl)
    trial = ctl.trials[1]
    assert trial['timing_complete']
    assert trial['timing_scope'] == 'scan_to_release'
    assert trial['timing_total_s'] == pytest.approx(.7)
    assert trial['duration'] == pytest.approx(.8)
    assert trial['timing_details']['저울 사후 측정'] == pytest.approx(.1)
    assert trial['timing']['파지 닫힘'] == pytest.approx(.1)


def test_duplicate_delivery_replay_never_increments_limits(tmp_path):
    ctl, events = controller_for(tmp_path, limits={'max_consecutive_failures': 2})
    ctl.begin()
    ctl.delivery(delivery(detected=False))
    ctl.delivery(delivery(detected=False))
    assert ctl.reason is None
    ctl.begin()
    ctl.delivery(delivery(2, detected=False))
    assert ctl.reason == 'max_consecutive_failures'
    assert len([d for k, d in events if k == 'trial' and d['status'] == 'failure']) == 2


def test_graceful_stop_is_not_motion_abort_and_commands_are_latched(tmp_path):
    ctl, _ = controller_for(tmp_path)
    stop = ConsoleStop(SimpleNamespace(requested=False, restore=lambda: None), ctl)
    path = tmp_path / 'control.json'
    path.write_text(json.dumps({'stop_after_attempt': True}))
    assert stop.requested is False
    assert ctl.should_stop is True
    assert ctl.reason == 'stop_after_attempt'
    path.write_text('{}')
    assert ctl.should_stop is True
    path.write_text(json.dumps({'abort': True}))
    assert stop.requested is True
    assert ctl.should_stop is True
    assert ctl.reason == 'abort_requested'
    ctl.begin()
    ctl.close_event('requested')
    ctl.finalize_pending()
    assert ctl.reason == 'abort_requested'
    assert ctl.trials[1]['status'] == 'unresolved'


def test_abort_read_before_cleanup_preserves_stop_reason(tmp_path):
    ctl, _ = controller_for(tmp_path)
    ctl.begin()
    (tmp_path / 'control.json').write_text('{"abort": true}')
    assert ctl.abort_requested
    # The real loop can leave via its stop flag without reading should_stop.
    ctl.delivery(delivery(detected=None))
    assert ctl.reason == 'abort_requested'
    assert ctl.trials[1]['status'] == 'unresolved'


def test_parent_loss_requests_graceful_stop(tmp_path, monkeypatch):
    ctl, _ = controller_for(tmp_path, parent_pid=321)
    monkeypatch.setattr(os, 'getppid', lambda: 123)
    assert ctl.should_stop
    assert not ctl.abort_requested
    assert ctl.reason == 'parent_lost'


def test_journal_replay_captures_cleanup_measurement_errors(tmp_path):
    ctl, _ = controller_for(tmp_path)
    ctl.begin()
    ctl.output(tmp_path)
    record = delivery(detected=None)
    record['type'] = 'trial_result'
    (tmp_path / 'delivery_events.jsonl').write_text(json.dumps(record) + '\n{"partial"')
    ctl.sync_delivery_log()
    assert ctl.trials[1]['status'] == 'unresolved'
    assert ctl.trials[1]['executed'] is True
    assert ctl.reason == 'review_required'


def test_event_journal_is_exclusive_and_fsynced(tmp_path, monkeypatch):
    synced = []
    monkeypatch.setattr(os, 'fsync', lambda fd: synced.append(fd))
    path = tmp_path / 'events.jsonl'
    writer = EventWriter(path)
    writer.emit('state', phase='ready', message='준비')
    writer.emit('finished', reason='complete', fault=None)
    writer.close()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r['seq'] for r in records] == [1, 2]
    assert records[0]['data']['message'] == '준비'
    assert len(synced) == 2
    with pytest.raises(FileExistsError):
        EventWriter(path)


def test_equipment_lease_prevents_second_owner_and_releases(tmp_path):
    path = tmp_path / 'equipment.lock'
    with EquipmentLease(path):
        with pytest.raises(RuntimeError, match='장비를 사용 중'):
            with EquipmentLease(path):
                pytest.fail('second owner must not enter')
    with EquipmentLease(path):
        pass


def test_once_no_candidates_exits_without_retries_or_terminal_prompt(loop, tmp_path):
    s = loop
    s.empty = True
    ctl, events = controller_for(tmp_path, s.cfg, mode='once')
    demo.run(s.cfg, controller=ctl)
    assert s.detections == 1
    assert s.prompt.call_count == 0
    assert s.gripper.grip.call_count == 0
    assert final_trials(events)[0]['status'] == 'nocandidate'
    assert ctl.reason == 'single_attempt_complete'
    trial = final_trials(events)[0]
    assert not trial['timing_complete']
    assert trial['timing']['캡처·안정화'] == pytest.approx(.3)
    assert '접근(폭 조절 병행)' not in trial['timing']


def test_once_without_scale_finishes_one_pick_without_delivery_claim(loop, tmp_path):
    s = loop
    s.cfg['scale_pilot'] = {'enabled': False}
    # Keep the camera running: the once controller, not a UI quit, must stop it.
    s.gripper.release.side_effect = None
    s.gripper.release.return_value = True
    def grip(*, check, on_command):
        check()
        on_command('requested')
        on_command('acknowledged', True)
        return True, 20.
    s.gripper.grip.side_effect = grip
    ctl, events = controller_for(tmp_path, s.cfg, mode='once')
    demo.run(s.cfg, controller=ctl)
    assert s.detections == s.gripper.grip.call_count == 1
    assert s.prompt.call_count == 0
    trial = final_trials(events)[0]
    assert trial['status'] == 'unmeasured'
    assert trial['executed'] is True
    assert trial['delta'] is trial['postWeight'] is trial['baseline'] is None
    assert trial['threshold'] is None
    assert trial['metadata']['control_outcome'] == 'success'
    assert ctl.should_stop


@pytest.mark.parametrize('acknowledged,expected', [(True, 'unmeasured'), (False, 'unresolved')])
def test_no_scale_preserves_close_acknowledgement(tmp_path, acknowledged, expected):
    ctl, _ = controller_for(tmp_path, mode='once')
    ctl.begin()
    ctl.close_event('requested')
    ctl.close_event('acknowledged', acknowledged)
    ctl.without_scale('abort', 'motion failed')
    assert ctl.trials[1]['status'] == expected
    assert ctl.trials[1]['executed'] is (True if acknowledged else None)
    assert ctl.reason == ('single_attempt_complete' if acknowledged else 'review_required')


def test_retry_trials_do_not_inherit_previous_capture_or_inference_times(loop, tmp_path, monkeypatch):
    s = loop
    s.empty = True
    detect = demo.detect_frame

    def delayed_detect(*args, **kwargs):
        s.now += .2
        return detect(*args, **kwargs)

    monkeypatch.setattr(demo, 'detect_frame', delayed_detect)
    ctl, events = controller_for(tmp_path, s.cfg, limits={'max_no_candidates': 3})
    demo.run(s.cfg, controller=ctl)
    trials = final_trials(events)
    assert len(trials) == 3
    assert [t['timing']['추론·시각화'] for t in trials] == pytest.approx([.2, .2, .2])
    assert [t['timing']['캡처·안정화'] for t in trials] == pytest.approx([.3, 0., .3])
    assert all(not t['timing_complete'] for t in trials)


def test_hardware_loop_stage_timings_include_capture_but_exclude_post_release(
        scale_loop, tmp_path, monkeypatch):
    s = scale_loop
    s.stop_after_pilot_trials = 99
    s.cfg['scale_pilot']['stability'] = {'min_samples': 2, 'window_s': .5}
    ctl, events = controller_for(tmp_path, s.cfg, mode='once')
    original_detect, original_select = demo.detect_frame, demo.select_grasp
    original_approach = demo.approach_blended
    original_prepare, original_grip = s.prepare_transfer.side_effect, s.gripper.grip.side_effect
    original_release, original_home = s.gripper.release.side_effect, s.home.side_effect

    def delayed(operation, seconds):
        def call(*args, **kwargs):
            s.now += seconds
            return operation(*args, **kwargs)
        return call

    def approach(*args, metrics, **kwargs):
        s.now += 1.5
        metrics.update(before_queue_s=.4, after_queue_s=1.1, width_s=.3, confirm_s=.05)
        return original_approach(*args, metrics=metrics, **kwargs)

    monkeypatch.setattr(demo, 'detect_frame', delayed(original_detect, 2.))
    monkeypatch.setattr(demo, 'select_grasp', delayed(original_select, .4))
    monkeypatch.setattr(demo, 'approach_blended', approach)
    monkeypatch.setattr(demo, 'lift_and_transfer_blended', delayed(lambda *a, **k: True, 1.2))
    s.prepare_transfer.side_effect = delayed(original_prepare, .2)
    s.gripper.grip.side_effect = delayed(original_grip, .7)
    s.gripper.release.side_effect = delayed(original_release, .25)
    s.home.side_effect = delayed(original_home, .8)

    demo.run(s.cfg, controller=ctl)

    trial = final_trials(events)[0]
    assert trial['status'] == 'success' and trial['timing_complete']
    assert trial['timing']['캡처·안정화'] == pytest.approx(.3)
    assert trial['timing']['추론·시각화'] == pytest.approx(2.)
    assert trial['timing']['파지 선정·경로 계획'] == pytest.approx(.4)
    assert trial['timing']['접근(폭 조절 병행)'] == pytest.approx(1.5)
    assert trial['timing']['파지 닫힘'] == pytest.approx(.7)
    assert trial['timing']['개방'] == pytest.approx(.25)
    assert trial['timing_details']['그리퍼 폭 조절 (접근과 병행)'] == pytest.approx(.3)
    assert trial['timing_details']['놓은 뒤 홈 복귀'] == pytest.approx(.8)
    assert trial['timing_details']['저울 사후 측정'] == pytest.approx(2.)
    assert sum(trial['timing'].values()) == pytest.approx(trial['timing_total_s'])
    assert trial['duration'] - trial['timing_total_s'] == pytest.approx(2.8)
    live = [d for k, d in events if k == 'trial' and d['status'] == 'pending']
    assert any(d['timing'].get('파지 닫힘') == pytest.approx(.7) for d in live)


def test_overlapped_post_wait_is_not_inference_or_next_trials_measurement(
        overlap_scale_loop, tmp_path, monkeypatch):
    import threading

    s = overlap_scale_loop
    s.stop_after_pilot_trials = 99
    s.weights = [100, 120, 135, 155]
    gate = s.reader.gates[2] = threading.Event()
    ctl, events = controller_for(tmp_path, s.cfg, limits={'max_attempts': 2})
    original_wait = demo.ScaleMeasurementWorker.wait

    def wait(worker, check=None):
        if ctl.current_id == 2 and not gate.is_set():
            assert s.reader.started[2].wait(3)
            s.now += .65
            gate.set()
        return original_wait(worker, check=check)

    monkeypatch.setattr(demo.ScaleMeasurementWorker, 'wait', wait)
    demo.run(s.cfg, controller=ctl)

    first, second = final_trials(events)
    assert first['timing_complete'] and second['timing_complete']
    assert first['timing_details']['저울 사후 잔여 대기'] == pytest.approx(.65)
    assert second['timing_details']['저울 사후 잔여 대기'] == pytest.approx(0.)
    assert second['timing']['이전 도착 판정 대기'] == pytest.approx(.65)
    assert second['timing']['추론·시각화'] == pytest.approx(0.)
    assert second['timing']['파지 선정·경로 계획'] == pytest.approx(0.)


@pytest.mark.parametrize('overlap', [False, True])
def test_once_preserves_scale_result_and_never_starts_next_capture(scale_loop, tmp_path, overlap):
    s = scale_loop
    s.stop_after_pilot_trials = 99
    s.cfg['scale_pilot']['overlap_measurements'] = overlap
    ctl, events = controller_for(tmp_path, s.cfg, mode='once')
    stats = demo.run(s.cfg, controller=ctl)
    assert stats['delivery']['detected'] == 1
    assert s.detections == 1
    assert s.reader.reads == 2
    assert s.gripper.grip.call_count == 1
    assert final_trials(events)[0]['status'] == 'success'
    assert ctl.reason == 'single_attempt_complete'


def test_auto_control_completion_does_not_become_delivery_success(scale_loop, tmp_path):
    s = scale_loop
    s.stop_after_pilot_trials = 99
    s.weights = [100, 100]
    ctl, events = controller_for(tmp_path, s.cfg, mode='once')
    stats = demo.run(s.cfg, controller=ctl)
    assert stats['success'] == 1
    assert stats['delivery']['not_detected'] == 1
    assert final_trials(events)[0]['status'] == 'failure'
    assert final_trials(events)[0]['delta'] == 0


def test_graceful_stop_during_release_drains_post_measurement(scale_loop, tmp_path):
    s = scale_loop
    s.stop_after_pilot_trials = 99
    s.cfg['scale_pilot']['overlap_measurements'] = True
    ctl, events = controller_for(tmp_path, s.cfg)

    def release(*args, **kwargs):
        (tmp_path / 'control.json').write_text('{"stop_after_attempt": true}')
        return True

    s.gripper.release.side_effect = release
    stats = demo.run(s.cfg, controller=ctl)
    assert stats['delivery']['detected'] == 1
    assert s.reader.reads == 2
    assert s.detections == 1
    assert s.gripper.grip.call_count == 1
    assert final_trials(events)[0]['status'] == 'success'
    assert ctl.reason == 'stop_after_attempt'


def test_unresolved_scale_result_from_cleanup_is_reported(scale_loop, tmp_path):
    s = scale_loop
    s.weights = [100, ScaleTimeout('measurement unavailable')]
    ctl, events = controller_for(tmp_path, s.cfg)
    stats = demo.run(s.cfg, controller=ctl)
    assert stats['delivery']['unresolved'] == 1
    assert final_trials(events)[0]['status'] == 'unresolved'
    assert final_trials(events)[0]['executed'] is True
    assert ctl.fault['code'] == 'scale_error'
    assert s.gripper.grip.call_count == 1


@pytest.mark.parametrize('state,errors,queue,mode,read_error,expect_fault', [
    (2, [0, 0], 0, 0, None, False),
    (4, [0, 0], 0, 0, None, False),
    (4, [0, 14], 0, 0, None, False),
    (1, [0, 0], 0, 0, None, True),
    (4, [23, 0], 0, 0, None, True),
    (4, [0, 12], 0, 0, None, True),
    (4, [0, 0], 1, 0, None, True),
    (4, [0, 0], 0, 1, None, True),
    (4, [0, 0], 0, 0, RuntimeError('connection lost'), True),
    (True, [0, 0], 0, 0, None, True),
    (4, [0], 0, 0, None, True),
])
def test_abort_during_overlapped_post_requires_confirmed_stationary_robot(
        overlap_scale_loop, tmp_path, monkeypatch, state, errors, queue, mode,
        read_error, expect_fault):
    import threading

    s = overlap_scale_loop
    s.stop_after_pilot_trials = 99
    gate = s.reader.gates[2] = threading.Event()
    ctl, events = controller_for(tmp_path, s.cfg)
    detect, cancel = demo.detect_frame, demo.ScaleMeasurementWorker.cancel

    def abort_on_next_detection(*args, **kwargs):
        result = detect(*args, **kwargs)
        if s.detections == 2:
            assert s.reader.started[2].wait(3)
            (tmp_path / 'control.json').write_text('{"abort": true}')
            s.reads_before_abort = s.robot.arm.get_state.call_count
            s.robot.arm.get_state.return_value = 0, state
            s.robot.arm.get_state.side_effect = read_error
            s.robot.arm.get_cmdnum.return_value = 0, queue
            s.robot.arm.get_err_warn_code.return_value = 0, errors
            s.robot.arm.mode = mode
        return result

    def cancel_then_unblock(worker):
        cancel(worker)
        gate.set()

    monkeypatch.setattr(demo, 'detect_frame', abort_on_next_detection)
    monkeypatch.setattr(demo.ScaleMeasurementWorker, 'cancel', cancel_then_unblock)
    stats = demo.run(s.cfg, controller=ctl)
    ctl.finalize_pending()
    assert stats['delivery']['unresolved'] == 1
    assert ctl.reason == 'abort_requested'
    if expect_fault:
        assert ctl.fault['code'] == 'interrupted'
        expected_detail = 'connection lost' if read_error else '상태'
        assert expected_detail in ctl.fault['message']
    else:
        assert ctl.fault is None
    assert s.robot.arm.get_state.call_count > s.reads_before_abort
    s.robot.arm.clean_error.assert_not_called()
    s.robot.arm.clean_warn.assert_not_called()
    s.robot.arm.set_state.assert_not_called()
    assert s.robot.enable_motion.call_count == 1
    assert [t['executed'] for t in final_trials(events)] == [True, False]
    assert final_trials(events)[0]['status'] == 'unresolved'
    assert s.gripper.grip.call_count == 1
    assert s.reader.closed
    assert s.home.call_count == 2  # Startup and pre-measurement home only.


@pytest.mark.parametrize('overlap', [False, True])
def test_completed_ambiguous_delivery_needs_review_without_equipment_fault(
        scale_loop, tmp_path, overlap):
    s = scale_loop
    s.stop_after_pilot_trials = 99
    s.weights = [100, 105]  # The confidence band straddles the 5 g threshold.
    s.cfg['scale_pilot']['overlap_measurements'] = overlap
    ctl, events = controller_for(tmp_path, s.cfg)

    stats = demo.run(s.cfg, controller=ctl)
    ctl.finalize_pending()

    assert ctl.fault is None
    assert ctl.reason == 'review_required'
    assert stats['delivery']['unresolved'] == 1
    assert final_trials(events)[0]['reason'] == 'threshold_ambiguous'
    assert final_trials(events)[0]['status'] == 'unresolved'
    assert final_trials(events)[0]['executed'] is True
    assert final_trials(events)[0]['delta'] == 5
    assert s.gripper.grip.call_count == 1
    assert s.home.call_count == 2


@pytest.mark.parametrize('state', [2, 4])
def test_abort_during_planning_checks_stop_without_equipment_fault(
        loop, tmp_path, monkeypatch, state):
    s = loop
    ctl, events = controller_for(tmp_path, s.cfg)

    def cancel_plan(*args, check, **kwargs):
        (tmp_path / 'control.json').write_text('{"abort": true}')
        s.robot.arm.get_state.return_value = 0, state
        check()
        pytest.fail('A cancelled plan must not be sent to the robot')

    monkeypatch.setattr(demo, 'prepare_pick', cancel_plan)
    demo.run(s.cfg, controller=ctl)
    ctl.finalize_pending()

    assert ctl.fault is None
    assert ctl.reason == 'abort_requested'
    assert final_trials(events)[0]['executed'] is False
    s.gripper.grip.assert_not_called()
    s.robot.enable_motion.assert_not_called()
    s.robot.arm.set_state.assert_not_called()
    assert s.home.call_count == 1


def test_abort_after_release_keeps_unmeasured_delivery_without_fault_or_home(
        scale_loop, tmp_path):
    s = scale_loop
    ctl, events = controller_for(tmp_path, s.cfg)

    def release(*args, **kwargs):
        (tmp_path / 'control.json').write_text('{"abort": true}')
        s.robot.arm.get_state.return_value = 0, 4
        return True

    s.gripper.release.side_effect = release
    stats = demo.run(s.cfg, controller=ctl)
    ctl.finalize_pending()

    assert ctl.fault is None
    assert ctl.reason == 'abort_requested'
    assert stats['delivery']['unresolved'] == 1
    assert final_trials(events)[0]['reason'] == 'user_stop_before_post_measurement'
    assert final_trials(events)[0]['executed'] is True
    assert s.gripper.grip.call_count == 1
    assert s.reader.reads == 1
    assert s.home.call_count == 1


def test_abort_flag_does_not_hide_an_execution_failure(scale_loop, tmp_path, monkeypatch):
    s = scale_loop
    ctl, _ = controller_for(tmp_path, s.cfg)

    def failed_pick(*args, **kwargs):
        (tmp_path / 'control.json').write_text('{"abort": true}')
        return 'abort', '릴리즈 개방 실패'

    monkeypatch.setattr(demo, 'pick_and_place', failed_pick)
    demo.run(s.cfg, controller=ctl)

    assert ctl.fault['code'] == 'execution_aborted'
    assert ctl.fault['message'] == '릴리즈 개방 실패'
    assert s.home.call_count == 1


def test_late_scale_fault_after_confirmed_planning_stop_remains_equipment_fault(
        overlap_scale_loop, tmp_path, monkeypatch):
    import threading

    s = overlap_scale_loop
    s.stop_after_pilot_trials = 99
    s.weights = [100, ScaleTimeout('late post timeout')]
    gate = s.reader.gates[2] = threading.Event()
    ctl, events = controller_for(tmp_path, s.cfg)
    prepare, close = demo.prepare_pick, demo.ScaleMeasurementWorker.close

    def stop_in_second_plan(*args, check, **kwargs):
        if s.detections == 2:
            assert s.reader.started[2].wait(3)
            (tmp_path / 'control.json').write_text('{"abort": true}')
            check()
            pytest.fail('Cancelled planning must exit before cleanup')
        return prepare(*args, check=check, **kwargs)

    def release_late_failure(worker):
        gate.set()
        return close(worker)

    monkeypatch.setattr(demo, 'prepare_pick', stop_in_second_plan)
    monkeypatch.setattr(demo.ScaleMeasurementWorker, 'close', release_late_failure)
    demo.run(s.cfg, controller=ctl)
    ctl.finalize_pending()

    assert ctl.reason == 'abort_requested'
    assert ctl.fault['code'] == 'scale_error'
    assert ctl.fault['message'] == 'late post timeout'
    assert final_trials(events)[0]['status'] == 'unresolved'
    assert s.gripper.grip.call_count == 1
    assert s.reader.closed
    assert s.home.call_count == 2


def test_failure_confirmation_blocks_next_approach_even_when_vision_overlaps(scale_loop, tmp_path):
    s = scale_loop
    s.stop_after_pilot_trials = 99
    s.weights = [100, 100]
    s.cfg['scale_pilot']['overlap_measurements'] = True
    ctl, events = controller_for(tmp_path, s.cfg, confirm_failures=True)
    stats = demo.run(s.cfg, controller=ctl)
    assert stats['delivery']['not_detected'] == 1
    assert s.gripper.grip.call_count == 1
    assert sum(e[0] == 'approach' for e in s.events) == 1
    assert s.reader.reads == 2
    trials = final_trials(events)
    assert trials[0]['status'] == 'failure'
    assert all(t['executed'] is False for t in trials[1:])
    assert ctl.reason == 'failure_review_required'


def test_default_failure_continues_until_shared_attempt_limit(scale_loop, tmp_path):
    s = scale_loop
    s.stop_after_pilot_trials = 99
    s.weights = [100, 100, 100, 120]
    s.cfg['scale_pilot']['overlap_measurements'] = True
    ctl, events = controller_for(tmp_path, s.cfg, limits={'max_attempts': 2})
    stats = demo.run(s.cfg, controller=ctl)
    assert stats['delivery']['detected'] == stats['delivery']['not_detected'] == 1
    assert s.gripper.grip.call_count == 2
    assert s.reader.reads == 4
    executed = [t for t in final_trials(events) if t['executed']]
    assert [t['status'] for t in executed] == ['failure', 'success']
    assert ctl.reason == 'max_attempts'


def test_no_candidates_limit_counts_nonexecuted_outcomes_without_prompt(loop, tmp_path):
    s = loop
    s.empty = True
    ctl, events = controller_for(tmp_path, s.cfg, limits={'max_no_candidates': 2})
    demo.run(s.cfg, controller=ctl)
    assert s.detections == 2
    assert s.prompt.call_count == 0
    assert ctl.executed_count == 0
    assert ctl.reason == 'max_no_candidates'
    assert [t['status'] for t in final_trials(events)] == ['nocandidate', 'nocandidate']


def test_inference_mode_has_no_robot_connection_or_terminal_prompt(loop, tmp_path, monkeypatch):
    import numpy as np

    s = loop
    original_detect = demo.detect_frame
    original_select = demo.select_grasp

    def detect(*args, **kwargs):
        assert kwargs['camera_pose_source'] == 'configured_home_fk_assumption'
        kwargs['camera_pose_source'] = 'measured_robot_and_hand_eye'
        return original_detect(*args, **kwargs)

    def select(*args, **kwargs):
        assert kwargs['robot'] is None
        kwargs['candidate_prepare'] = lambda candidate: candidate
        return original_select(*args, **kwargs)

    monkeypatch.setattr(demo, 'detect_frame', detect)
    monkeypatch.setattr(demo, 'select_grasp', select)
    monkeypatch.setattr(demo, '_home_flange_pose', lambda cfg: (np.eye(4), np.zeros(7)))
    ctl, events = controller_for(tmp_path, s.cfg, mode='inference')
    demo.run(s.cfg, dry_run=True, controller=ctl)
    assert s.detections == 1
    demo.connect_robot.assert_not_called()
    s.gripper.grip.assert_not_called()
    s.prompt.assert_not_called()
    assert final_trials(events)[0]['status'] == 'inference'
    assert ctl.reason == 'inference_complete'


def test_planning_failure_is_distinct_and_shares_unavailable_streak_limit(tmp_path):
    ctl, _ = controller_for(tmp_path, limits={'max_no_candidates': 2})
    ctl.begin()
    first = delivery(execution='not_executed', detected=None)
    first['reason'] = 'no_detection_candidate'
    ctl.delivery(first)
    assert ctl.trials[1]['status'] == 'nocandidate'
    assert ctl.reason is None
    ctl.begin()
    second = delivery(2, execution='not_executed', detected=None)
    second['reason'] = 'no_feasible_plan'
    ctl.delivery(second)
    assert ctl.trials[2]['status'] == 'planning_failed'
    assert ctl.trials[2]['executed'] is False
    assert ctl.executed_count == 0
    assert ctl.reason == 'max_no_candidates'


def test_once_planning_failure_has_distinct_status_without_grasp(loop, tmp_path):
    s = loop
    s.reject_selection = True
    ctl, events = controller_for(tmp_path, s.cfg, mode='once')
    demo.run(s.cfg, controller=ctl)
    assert s.detections == 1
    assert s.prompt.call_count == 0
    assert s.gripper.grip.call_count == 0
    assert final_trials(events)[0]['status'] == 'planning_failed'
    assert final_trials(events)[0]['executed'] is False
    assert ctl.reason == 'single_attempt_complete'
