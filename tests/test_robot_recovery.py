"""Only an explicitly confirmed C31 can be reset, without enabling motion."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from efg import robot_recovery as recovery
from efg.robot_status import RobotSetupError


@pytest.fixture
def rig(monkeypatch):
    clock = [0.]
    arm = Mock(connected=True, mode=0)
    arm.get_state.return_value = 0, 4
    arm.get_cmdnum.return_value = 0, 0
    arm.get_err_warn_code.return_value = 0, [31, 0]
    arm.get_servo_debug_msg.return_value = 1, [
        {"servo_id": 2, "status": 1, "code": 34}]
    arm.set_state.return_value = 0
    def clear():
        arm.get_err_warn_code.return_value = 0, [0, 0]
        return 0
    reset = Mock(side_effect=clear)
    warning_reset = Mock()
    arm._arm = SimpleNamespace(clean_error=reset, clean_warn=warning_reset,
                               _first_report_over=False)
    def connect():
        arm._arm.clean_warn()
        arm._arm.clean_error()
        arm._arm._first_report_over = True
    arm.connect.side_effect = connect
    factory = Mock(return_value=arm)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", SimpleNamespace(XArmAPI=factory))
    monkeypatch.setattr(recovery, "EquipmentLease", nullcontext)
    monkeypatch.setattr(recovery.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(recovery.time, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt))
    yield SimpleNamespace(arm=arm, reset=reset, warning_reset=warning_reset, clock=clock,
                          factory=factory, cfg={"robot": {"ip": "unused"}}, confirm=Mock(return_value=True))
    warning_reset.assert_not_called()
    for name in ("motion_enable", "set_mode", "set_position", "set_servo_angle", "set_tcp_offset",
                 "set_tcp_load", "save_conf", "clean_error", "clean_warn", "set_collision_sensitivity"):
        getattr(arm, name).assert_not_called()
    assert all(call.args == (4,) and not call.kwargs for call in arm.set_state.call_args_list)
    arm.disconnect.assert_called_once()


def test_c31_clears_exactly_once_and_leaves_stopped(rig):
    assert recovery.recover_c31(rig.cfg, confirm=rig.confirm) is True
    rig.factory.assert_called_once_with("unused", is_radian=True, do_not_open=True)
    rig.reset.assert_called_once_with()
    rig.confirm.assert_called_once_with()
    rig.arm.set_state.assert_called_once_with(4)
    assert rig.clock[0] >= 1.4


@pytest.mark.parametrize("answer", [False, None, "yes", 1])
def test_no_explicit_confirmation_sends_no_commands(rig, answer):
    assert recovery.recover_c31(rig.cfg, confirm=lambda: answer) is False
    rig.reset.assert_not_called()
    rig.arm.set_state.assert_not_called()


def test_already_clear_sends_no_commands(rig):
    rig.arm.get_err_warn_code.return_value = 0, [0, 0]
    assert recovery.recover_c31(rig.cfg, confirm=rig.confirm) is False
    rig.confirm.assert_not_called()
    rig.reset.assert_not_called()
    rig.arm.set_state.assert_not_called()


@pytest.mark.parametrize("change", ["other_error", "warning", "moving", "ready", "paused", "queue",
                                    "mode", "bad_read", "bad_codes"])
@pytest.mark.parametrize("after_confirmation", [False, True])
def test_bad_or_changed_state_prevents_any_reset(rig, change, after_confirmation):
    def change_state():
        if change == "other_error":
            rig.arm.get_err_warn_code.return_value = 0, [12, 0]
        elif change == "warning":
            rig.arm.get_err_warn_code.return_value = 0, [31, 14]
        elif change in ("moving", "ready", "paused"):
            rig.arm.get_state.return_value = 0, {"moving": 1, "ready": 0, "paused": 3}[change]
        elif change == "queue":
            rig.arm.get_cmdnum.return_value = 0, 1
        elif change == "mode":
            rig.arm.mode = 1
        elif change == "bad_read":
            rig.arm.get_state.return_value = -1, 4
        elif change == "bad_codes":
            rig.arm.get_err_warn_code.return_value = 0, [31]
        return True
    if after_confirmation:
        rig.confirm.side_effect = change_state
    else:
        change_state()
    with pytest.raises(RobotSetupError):
        recovery.recover_c31(rig.cfg, confirm=rig.confirm)
    rig.reset.assert_not_called()
    rig.arm.set_state.assert_not_called()


def test_error_cleared_by_someone_else_during_confirmation_is_not_reset_again(rig):
    def changed():
        rig.arm.get_err_warn_code.return_value = 0, [0, 0]
        return True
    with pytest.raises(RobotSetupError, match="오류 상태 변경"):
        recovery.recover_c31(rig.cfg, confirm=changed)
    rig.reset.assert_not_called()
    rig.arm.set_state.assert_not_called()


@pytest.mark.parametrize("failure", ["rejected", "repeat_c31", "other_error", "ready", "lost", "interrupt"])
def test_failed_reset_is_never_retried_or_followed_by_motion(rig, failure):
    def failed_clear():
        if failure == "rejected":
            return 1
        if failure == "repeat_c31":
            return 0
        if failure == "other_error":
            rig.arm.get_err_warn_code.return_value = 0, [12, 0]
        elif failure == "ready":
            rig.arm.get_err_warn_code.return_value = 0, [0, 0]
            rig.arm.get_state.return_value = 0, 0
        elif failure == "lost":
            rig.arm.get_err_warn_code.side_effect = OSError("lost")
        elif failure == "interrupt":
            raise KeyboardInterrupt
        return 0
    rig.reset.side_effect = failed_clear
    with pytest.raises(KeyboardInterrupt if failure == "interrupt" else RobotSetupError):
        recovery.recover_c31(rig.cfg, confirm=rig.confirm)
    rig.reset.assert_called_once()
    assert rig.arm.set_state.call_count == 2


def test_relatching_error_during_observation_is_failure(rig):
    def clear():
        cleared_at = rig.clock[0]
        rig.arm.get_err_warn_code.side_effect = lambda: (
            0, [31 if rig.clock[0] - cleared_at >= .1 else 0, 0])
        return 0
    rig.reset.side_effect = clear
    with pytest.raises(RobotSetupError, match="C31"):
        recovery.recover_c31(rig.cfg, confirm=rig.confirm)
    rig.reset.assert_called_once()


def test_stop_rejection_prevents_reset(rig):
    rig.arm.set_state.return_value = 1
    with pytest.raises(RobotSetupError, match="STOP 명령 실패"):
        recovery.recover_c31(rig.cfg, confirm=rig.confirm)
    rig.reset.assert_not_called()


def test_disconnect_error_does_not_hide_primary_error(rig):
    rig.arm.get_err_warn_code.return_value = 0, [12, 0]
    rig.arm.disconnect.side_effect = OSError("closed")
    with pytest.raises(RobotSetupError, match="C12.*S34"):
        recovery.recover_c31(rig.cfg, confirm=rig.confirm)
    rig.reset.assert_not_called()


@pytest.mark.parametrize("answer", ["", "y", "yes", "해제"])
def test_console_confirmation_requires_named_action(monkeypatch, answer):
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    assert recovery.confirm_recovery() is (answer == "해제")


def test_eof_is_not_confirmation(monkeypatch):
    monkeypatch.setattr("builtins.input", Mock(side_effect=EOFError))
    assert recovery.confirm_recovery() is False


@pytest.mark.parametrize("result", [True, False])
def test_recovery_cli_never_imports_or_runs_experiment(monkeypatch, result):
    import run
    monkeypatch.setattr(sys, "argv", ["run.py", "--recover-c31"])
    monkeypatch.setattr(run, "config_from_args", lambda args: {"robot": {"ip": "unused"}})
    monkeypatch.setitem(sys.modules, "efg.demo", None)
    recover = Mock(return_value=result)
    monkeypatch.setattr(recovery, "recover_c31", recover)
    run.main()
    recover.assert_called_once()


@pytest.mark.parametrize("flag", ["--dry-run", "--gui", "--confirm"])
def test_recovery_cli_cannot_be_combined_with_run_modes(monkeypatch, flag):
    import run
    monkeypatch.setattr(sys, "argv", ["run.py", "--recover-c31", flag])
    recover = Mock()
    monkeypatch.setattr(recovery, "recover_c31", recover)
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2
    recover.assert_not_called()
