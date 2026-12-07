from types import SimpleNamespace
from unittest.mock import Mock
import time

import numpy as np
import pytest

from scripts.recalibrate_camera import CalibrationRobot


@pytest.fixture
def robot():
    r = object.__new__(CalibrationRobot)
    r.arm = SimpleNamespace(
        get_err_warn_code=Mock(return_value=(0, [0, 0])),
        get_state=Mock(return_value=(0, 2)), get_cmdnum=Mock(return_value=(0, 0)),
        set_position=Mock(return_value=0), clean_error=Mock(), clean_warn=Mock(), mode=0)
    r.T_flange_tcp = np.eye(4)
    r._target = np.eye(4)
    r._target[2, 3] = .5
    r._sent_at = time.monotonic() - 4
    r.get_tcp_pose = Mock(return_value=(r._target.copy(), [0]*6))
    return r


@pytest.mark.parametrize('code,state', [(31, 5), (0, 4)])
def test_fault_is_not_arrival_or_automatically_cleared(robot, code, state):
    robot.arm.get_err_warn_code.return_value = 0, [code, 0]
    robot.arm.get_state.return_value = 0, state
    with pytest.raises(RuntimeError):
        robot.is_moving()
    robot.arm.clean_error.assert_not_called()
    robot.arm.clean_warn.assert_not_called()


def test_stationary_but_wrong_position_is_failure(robot):
    actual = robot._target.copy()
    actual[0, 3] = .03
    robot.get_tcp_pose.return_value = actual, [0]*6
    with pytest.raises(RuntimeError, match='목표 미도착'):
        robot.is_moving()


def test_arrival_requires_empty_queue(robot):
    assert robot.is_moving() is False
    robot.arm.get_cmdnum.return_value = 0, 1
    assert robot.is_moving() is True


def test_motion_rejection_does_not_clear_fault_or_retry(robot):
    robot.arm.set_position.return_value = 1
    with pytest.raises(RuntimeError, match='이동 거부'):
        robot.move_flange_async(robot._target)
    assert robot.arm.set_position.call_count == 1
    robot.arm.clean_error.assert_not_called()


def test_low_target_never_sent(robot):
    target = robot._target.copy()
    target[2, 3] = .1
    with pytest.raises(RuntimeError, match='하한'):
        robot.move_flange_async(target)
    robot.arm.set_position.assert_not_called()


def test_no_automatic_reactivation_after_stop(robot):
    with pytest.raises(RuntimeError, match='재활성화'):
        robot.resume_after_stop()
    robot.arm.clean_error.assert_not_called()


def test_validation_uses_training_reference_only():
    from scripts.evaluate_recalibration import validation
    flange = [np.eye(4) for _ in range(3)]
    board = [np.eye(4) for _ in range(3)]
    board[2][0, 3] = .01
    report = validation(flange, board, np.eye(4), [0, 1], [2])
    assert report['held_out_translation_rms_mm'] == pytest.approx(10.)


def test_depth_plane_check_accounts_for_native_depth_origin(tmp_path):
    from scripts.evaluate_recalibration import depth_check
    (tmp_path/'depth').mkdir()
    shape = (300, 400)
    np.savez(tmp_path/'depth/sample_000.npz',
             aligned_raw_z16=np.full(shape, 590, np.uint16),
             aligned_filtered_z16=np.full(shape, 580, np.uint16),
             raw_units=.001, filtered_units=.001)
    T = np.eye(4)
    T[2, 3] = .6
    K = np.array([[200., 0., 200.], [0., 200., 100.], [0., 0., 1.]])
    result = depth_check(tmp_path, [{'index': 0}], [SimpleNamespace(T_cam_board=T)],
                         K, np.zeros(5), dict(square_len_m=.041, squares_x=5, squares_y=7),
                         {'depth_to_color': {'rotation': np.eye(3).ravel().tolist(),
                                             'translation': [0, 0, .01]}})[0]
    assert result['aligned_raw_z16']['valid_patches'] > 100
    assert result['aligned_raw_z16']['median_measured_minus_rgb_mm'] == pytest.approx(0., abs=1e-8)
    assert result['aligned_filtered_z16']['median_measured_minus_rgb_mm'] == pytest.approx(-10.)
