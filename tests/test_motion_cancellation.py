"""Cancellation is distinct from a controller or camera failure."""
import pytest

from efg import demo
from efg.motion_command import MotionCancelled, PlanRejected
from efg.experiment_runner import RunnerController
from test_pick_recovery import scene, execute, physical
from test_cycle_replanning import loop


@pytest.mark.parametrize('after_send', [False, True])
def test_recovery_preserves_cancellation_and_stops_already_sent_motion(scene, after_send):
    s = scene
    def check():
        if not after_send or physical(s):
            raise MotionCancelled('user stop')
    with pytest.raises(MotionCancelled, match='user stop'):
        execute(s, check=check)
    assert len(physical(s)) == int(after_send)
    assert s.robot.stop_motion.call_count == int(after_send)
    s.arm.clean_error.assert_not_called()


def test_main_loop_classifies_stop_during_recovery_as_user_cancellation(loop, tmp_path):
    s = loop
    s.prepare_transfer.side_effect = PlanRejected('no feasible return')
    def cancel(*args, check, **kwargs):
        s.stop.requested = True
        s.robot.stop_motion()
        check()
    s.recovery.side_effect = cancel
    s.cfg['_console'] = {'mode': 'continuous'}
    ctl = RunnerController(s.cfg, tmp_path, lambda *a, **kw: None)
    stats = demo.run(s.cfg, auto=True, controller=ctl)
    assert stats['success'] == 0 and s.detections == 1
    assert ctl.reason == 'user_stop' and ctl.fault is None
    assert s.home.call_count == 1  # Startup only, no unplanned home after stop.
    s.gripper.grip.assert_not_called()
