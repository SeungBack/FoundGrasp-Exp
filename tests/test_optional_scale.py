"""Optional observations never turn a measured/unknown arrival into a stop."""
import threading

import pytest

from efg import demo
from efg.delivery import DeliveryPilot
from efg.delivery_async import ScaleMeasurementWorker, ScaleMeasurementCancelled
from efg.scale import ScaleError, ScaleTimeout
from test_delivery import FakeReader, stable, execute
from test_experiment_runner import controller_for, delivery
from test_cycle_replanning import loop, scale_loop, overlap_scale_loop


@pytest.mark.parametrize('phase', ['open', 'baseline', 'post'])
def test_optional_scale_fault_preserves_execution_and_next_trial(tmp_path, phase):
    reader = FakeReader([ScaleTimeout('bad baseline')] if phase == 'baseline'
                        else [stable(100), ScaleError('disconnected')])
    if phase == 'open':
        def fail():
            raise ScaleError('device not found')
        reader.open = fail
    with DeliveryPilot({'min_increase_g': 1, 'required': False}, tmp_path, reader=reader) as p:
        for cycle in (1, 2):
            p.begin({'cycle': cycle})
            execute(p)
            result = p.finish('success')
            assert result['execution'] == 'executed'
            assert result['delivery_detected'] is None
        assert p.summary()['unresolved'] == 2
        assert p.summary()['detected'] == 0
        assert p.unavailable_reason


@pytest.mark.parametrize('detected', [None, False])
def test_optional_delivery_bypasses_review_and_scale_failure_limit_only(tmp_path, detected):
    cfg = {'scale_pilot': {'required': False}}
    ctl, _ = controller_for(tmp_path, cfg, confirm_failures=True,
                            limits={'max_attempts': 2, 'max_consecutive_failures': 1})
    for trial_id in (1, 2):
        ctl.begin()
        ctl.delivery(delivery(trial_id, detected=detected))
        assert ctl.trials[trial_id]['status'] == ('unresolved' if detected is None else 'failure')
        assert ctl.trials[trial_id]['observation_only']
        assert ctl.reason == (None if trial_id == 1 else 'max_attempts')


@pytest.mark.parametrize('cancel', [False, True])
def test_unfinished_baseline_can_be_skipped_but_user_cancel_propagates(tmp_path, cancel):
    class Reader(FakeReader):
        interruptible_stable_read = True
        started = threading.Event()
        def read_stable(self, timeout_s, *, config, on_sample, check):
            self.started.set()
            while True:
                check()
                threading.Event().wait(.005)

    reader = Reader([])
    with DeliveryPilot({'min_increase_g': 1, 'required': False}, tmp_path, reader=reader) as p:
        worker = ScaleMeasurementWorker(p)
        try:
            worker.submit_begin({})
            assert reader.started.wait(1.)
            if cancel:
                worker.cancel()
                with pytest.raises(ScaleMeasurementCancelled):
                    worker.wait()
            else:
                worker.skip_unfinished()
                assert worker.wait() is None
                execute(p)
                assert p.finish('success')['reason'] == 'baseline_unavailable'
                assert p.unavailable_reason is None  # Next observation is allowed.
        finally:
            worker.close()


def test_missing_scale_runs_two_full_demo_cycles(overlap_scale_loop, tmp_path):
    s = overlap_scale_loop
    s.cfg['scale_pilot']['required'] = False
    s.stop_after_pilot_trials = 99
    def missing():
        raise ScaleError('device not found')
    s.reader.open = missing
    ctl, _ = controller_for(tmp_path, s.cfg, limits={'max_attempts': 2, 'max_consecutive_failures': 1})
    stats = demo.run(s.cfg, auto=True, controller=ctl)
    assert stats['success'] == 2
    assert s.gripper.grip.call_count == s.gripper.release.call_count == 2
    assert s.pilot.summary()['unresolved'] == 2
    assert ctl.fault is None and ctl.reason == 'max_attempts'


def test_optional_scale_does_not_hide_motion_abort(overlap_scale_loop, tmp_path):
    s = overlap_scale_loop
    s.cfg['scale_pilot']['required'] = False
    s.stop_after_pilot_trials = 99
    demo.lift_and_transfer_blended.return_value = False
    ctl, _ = controller_for(tmp_path, s.cfg, limits={'max_attempts': 2})
    stats = demo.run(s.cfg, auto=True, controller=ctl)
    assert stats['success'] == 0
    assert ctl.fault['code'] == 'execution_aborted'
    assert s.gripper.grip.call_count == 1
    s.gripper.release.assert_not_called()


def test_interruptible_reader_keeps_stability_across_short_idle_polls(tmp_path):
    from efg.scale import ReplayScale
    from test_scale import recording, reading
    path = recording(tmp_path / 'samples.jsonl', [reading(t) for t in (0, 1, 2)])
    polls = []
    with ReplayScale(path) as reader:
        result = reader.read_stable(3, check=lambda: polls.append(reader.now()))
    assert result.weight_g == 100 and result.samples == 3
    assert len(polls) > 30


@pytest.mark.parametrize('robot_fault', [False, True])
def test_optional_scale_does_not_block_equipment_check_or_hide_robot_fault(monkeypatch, robot_fault):
    from contextlib import nullcontext
    from efg import console_health as health
    monkeypatch.setattr(health, 'EquipmentLease', nullcontext)
    for name in ('probe_robot', 'probe_gripper', 'probe_camera'):
        monkeypatch.setattr(health, name, lambda cfg: {})
    def fail(cfg):
        raise RuntimeError('unavailable')
    monkeypatch.setattr(health, 'probe_scale', fail)
    if robot_fault:
        monkeypatch.setattr(health, 'probe_robot', fail)
    assert health.check_equipment({'scale_pilot': {'required': False}}, 'hardware')['ok'] is not robot_fault


def test_console_and_simulation_apply_same_optional_scale_policy(tmp_path):
    from efg.experiment_console import ConsoleService
    from efg.experiment_runner import run_simulated
    ctl, _ = controller_for(tmp_path, {'scale_pilot': {'required': False}},
                            scenario='scale_error', simulated_step_seconds=0,
                            limits={'max_attempts': 2})
    run_simulated(ctl)
    assert ctl.fault is None and ctl.executed_count == 2
    assert ConsoleService._pending({'trials': list(ctl.trials.values()),
                                       'config': {'confirm_failures': True}}) == []
