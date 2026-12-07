"""Startup must preserve controller faults and wait for the real tool frame."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock

import pytest

from efg import motion, robot as robot_module
from efg.robot_status import RobotSetupError, controller_fault_detail


@pytest.fixture
def sdk(monkeypatch):
    clock = [0.]
    low = SimpleNamespace(clean_error=Mock(), clean_warn=Mock(), _first_report_over=False)
    arm = Mock(connected=True, mode=0)
    arm._arm = low
    arm.get_err_warn_code.return_value = 0, [0, 0]
    arm.get_state.return_value = 0, 2
    arm.get_cmdnum.return_value = 0, 0
    arm.get_servo_debug_msg.return_value = 1, [
        {"servo_id": 8, "status": 1, "code": 33, "title": "Gripper"},
        {"servo_id": 2, "status": 1, "code": 34, "title": "Motor Overload"},
    ]
    original_clear = low.clean_error, low.clean_warn
    def connect():
        # The installed SDK tries to clear a warning during version detection.
        low.clean_warn()
        low.clean_error()
    arm.connect.side_effect = connect
    report = PropertyMock(return_value=[0, 0, 203, 0, 0, 0])
    type(arm).tcp_offset = report
    def sleep(dt):
        clock[0] += dt
        if clock[0] >= .06:
            low._first_report_over = True
    monkeypatch.setattr(robot_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(robot_module.time, "sleep", sleep)
    factory = Mock(return_value=arm)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", SimpleNamespace(XArmAPI=factory))
    yield SimpleNamespace(arm=arm, low=low, report=report, clock=clock, factory=factory)
    for clear in original_clear:
        clear.assert_not_called()
    for name in ("motion_enable", "set_state", "set_mode", "set_position", "set_servo_angle",
                 "set_tcp_offset", "set_tcp_load", "save_conf", "clean_error", "clean_warn"):
        getattr(arm, name).assert_not_called()


def test_startup_uses_first_report_not_sdk_initial_zero_offset(sdk):
    def read():
        assert sdk.low._first_report_over is True
        return [0, 0, 203, 0, 0, 0]
    sdk.report.side_effect = read
    robot = motion.connect_robot({"robot": {"ip": "unused", "tcp_offset_mm_deg": [0, 0, 203, 0, 0, 0]}})
    sdk.factory.assert_called_once_with("unused", is_radian=True, do_not_open=True)
    assert sdk.clock[0] >= .06
    assert robot.T_flange_tcp[2, 3] == .203
    assert robot.tcp_offset == [0, 0, 203, 0, 0, 0]
    sdk.arm.disconnect.assert_not_called()


@pytest.mark.parametrize("when", ["connected", "first_report"])
def test_servo_overload_is_reported_before_using_offset_or_configuring_payload(sdk, when):
    if when == "connected":
        sdk.arm.get_err_warn_code.return_value = 0, [12, 0]
    else:
        sdk.arm.get_err_warn_code.side_effect = [(0, [0, 0]), (0, [12, 0])]
    with pytest.raises(RobotSetupError, match="C12.*2번 관절.*S34 모터 과부하"):
        motion.connect_robot({"robot": {"ip": "unused", "tcp_offset_mm_deg": [0, 0, 203, 0, 0, 0],
                                        "tcp_payload": {"weight_kg": 1.9}}})
    sdk.arm.disconnect.assert_called_once()
    sdk.report.assert_not_called()


def test_report_timeout_does_not_accept_zero_cache(sdk, monkeypatch):
    monkeypatch.setattr(robot_module.time, "sleep", lambda dt: sdk.clock.__setitem__(0, sdk.clock[0] + dt))
    sdk.report.return_value = [0] * 6
    with pytest.raises(RobotSetupError, match="초기 보고 시간 초과"):
        robot_module.XArm7("unused")
    sdk.arm.disconnect.assert_called_once()
    sdk.report.assert_not_called()


def test_disconnect_during_report_wait_closes_connection(sdk, monkeypatch):
    monkeypatch.setattr(robot_module.time, "sleep", lambda dt: setattr(sdk.arm, "connected", False))
    with pytest.raises(RobotSetupError, match="연결이 끊겼습니다"):
        robot_module.XArm7("unused")
    sdk.arm.disconnect.assert_called_once()
    sdk.report.assert_not_called()


@pytest.mark.parametrize("failure", ["unsupported_sdk", "connect", "bad_offset", "error_read", "interrupt"])
def test_partial_startup_failure_closes_connection(sdk, failure):
    if failure == "unsupported_sdk":
        del sdk.low._first_report_over
    elif failure == "connect":
        sdk.arm.connect.side_effect = OSError("network")
    elif failure == "bad_offset":
        sdk.report.return_value = [float("nan")] * 6
    elif failure == "error_read":
        sdk.arm.get_err_warn_code.return_value = -1, None
    else:
        sdk.arm.connect.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt if failure == "interrupt" else RobotSetupError):
        robot_module.XArm7("unused")
    sdk.arm.disconnect.assert_called_once()


def test_servo_diagnostic_failure_never_masks_controller_fault(sdk):
    sdk.arm.get_err_warn_code.return_value = 0, [12, 0]
    sdk.arm.get_servo_debug_msg.side_effect = OSError("network")
    sdk.arm.disconnect.side_effect = OSError("already closed")
    with pytest.raises(RobotSetupError, match="C12.*2번 관절.*상세 조회 실패"):
        robot_module.XArm7("unused")


@pytest.mark.parametrize("reply", [(-1, []), (0, []), (0, None), (0, [{"servo_id": 2}])])
def test_unreadable_servo_detail_preserves_joint_identity(sdk, reply):
    sdk.arm.get_servo_debug_msg.return_value = reply
    detail = controller_fault_detail(sdk.arm, 12)
    assert "C12" in detail and "2번 관절" in detail and "상세 조회 실패" in detail
    assert "S34" not in detail


def test_failed_servo_status_is_not_presented_as_confirmed_overload(sdk):
    sdk.arm.get_servo_debug_msg.return_value = 0, [{"servo_id": 2, "status": 3, "code": 34}]
    detail = controller_fault_detail(sdk.arm, 12)
    assert "상세 미확정" in detail and "모터 과부하" not in detail
