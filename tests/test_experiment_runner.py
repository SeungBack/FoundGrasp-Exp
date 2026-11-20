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
