"""Read-only probes must never hide a controller warning or move a device."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest

from efg import console_health as health


def test_disabled_scale_is_not_probed(monkeypatch):
    monkeypatch.setattr(health, 'EquipmentLease', nullcontext)
    for name in ('probe_robot', 'probe_gripper', 'probe_camera'):
        monkeypatch.setattr(health, name, lambda cfg: {'message': 'ok'})
    def forbidden(cfg):
        pytest.fail('disabled scale must not be opened')
    monkeypatch.setattr(health, 'probe_scale', forbidden)
    result = health.check_equipment({'scale_pilot': {'enabled': False}}, 'hardware')
    assert result['ok']
    assert result['equipment']['scale']['status'] == 'unused'


@pytest.mark.parametrize("error_code,warn_code,expected", [
    (0, 8, "로봇 경고 8"),
    (0, 14, "로봇 경고 14: 요청한 자세·명령의 해를 찾지 못함"),
    (14, 0, "로봇 오류 14"),
    (14, 14, "로봇 오류 14"),
    (31, 0, "C31 충돌 감지에 따른 보호 정지"),
])
def test_robot_connect_does_not_clear_sdk_warning(monkeypatch, error_code, warn_code, expected):
    calls = []

    class Arm:
        def __init__(self, ip, **kwargs):
            assert kwargs["do_not_open"] is True
            self._arm = SimpleNamespace(
                clean_warn=lambda: calls.append("WRITE:clean_warn"),
                clean_error=lambda: calls.append("WRITE:clean_error"))

        def connect(self):
            calls.append("connect")
            # Mirror the installed SDK's hidden automatic warning clear.
            self._arm.clean_warn()

        def get_err_warn_code(self):
            return 0, [error_code, warn_code]

        def disconnect(self):
            calls.append("disconnect")

    monkeypatch.setitem(sys.modules, "xarm.wrapper", SimpleNamespace(XArmAPI=Arm))
    with pytest.raises(RuntimeError, match=expected) as caught:
        health.probe_robot({"robot": {"ip": "unused"}})
    if error_code == 31:
        assert "도착 판정 기록과 장비 상태 확인은 로봇 오류를 해제하지 않습니다" in str(caught.value)
    assert calls == ["connect", "disconnect"]


def test_robot_probe_reports_servo_overload_without_clearing(monkeypatch):
    calls = acknowledgement_arm(monkeypatch, reports=[(0, [12, 0])])
    def servo_detail(self, **kwargs):
        calls.append("read_servo")
        return 1, [{"servo_id": 2, "status": 1, "code": 34, "title": "Motor Overload"}]
    monkeypatch.setattr(sys.modules["xarm.wrapper"].XArmAPI, "get_servo_debug_msg", servo_detail, raising=False)
    with pytest.raises(RuntimeError, match="C12.*2번 관절.*S34 모터 과부하"):
        health.probe_robot({"robot": {"ip": "unused"}})
    assert calls == ["connect", "read_codes", "read_servo", "disconnect"]


def test_gripper_probe_only_connects_without_initialization_and_reads(monkeypatch):
    calls = []

    class Gripper:
        def __init__(self, port, slave_id):
            pass

        def connect(self, initialize=True):
            assert initialize is False
            calls.append("open_serial")
            return True

        def read_status(self):
            calls.append("read_status")
            return SimpleNamespace(fault=False, initialized=False, motor_vel=0)

        def disconnect(self):
            calls.append("close_serial")

    monkeypatch.setitem(sys.modules, "koras_gripper_wrapper", SimpleNamespace(KorasGripper=Gripper))
    health.probe_gripper({"gripper": {"port": "unused", "slave_id": 1}})
    assert calls == ["open_serial", "read_status", "close_serial"]


@pytest.mark.parametrize("state,queue,mode", [
    ((0, value), (0, 0), 0) for value in (0, 1, 3, 5, 6)
] + [
    ((0, 2), (0, 1), 0),
    ((0, 2), (0, 0), 1),
    ((0, 4), (0, 1), 0),
    ((0, 4), (0, 0), 1),
    ((-1, 4), (0, 0), 0),
    ((0, 4), (-1, 0), 0),
    ((0, 4), (0, 0), False),
])
def test_robot_probe_requires_stopped_empty_queue(monkeypatch, state, queue, mode):
    calls = acknowledgement_arm(monkeypatch, reports=[(0, [0, 0])],
                                state=state, queue=queue, mode=mode)
    with pytest.raises(RuntimeError, match="빈 명령 큐"):
        health.probe_robot({"robot": {"ip": "unused"}})
    assert not any(call.startswith("WRITE:") for call in calls)
    assert calls[-1] == "disconnect"


@pytest.mark.parametrize("state", [2, 4])
def test_robot_idle_or_stop_probe_is_read_only_and_preserves_state(monkeypatch, state):
    calls = acknowledgement_arm(monkeypatch, reports=[(0, [0, 0])], state=(0, state))
    result = health.probe_robot({"robot": {"ip": "unused"}})
    assert result["state"] == state
    assert result["pending"] == result["mode"] == 0
    assert result["error_code"] == result["warn_code"] == 0
    assert calls == ["connect", "read_codes", "read_state", "read_queue", "disconnect"]
    if state == 4:
        assert "STOP 상태" in result["message"]
        assert "시작 시 활성화" in result["message"]


@pytest.mark.parametrize("report", [(0, [3, 0]), (0, [0, 14]), (-1, [0, 0])])
def test_robot_stop_does_not_bypass_errors_warnings_or_failed_reads(monkeypatch, report):
    calls = acknowledgement_arm(monkeypatch, reports=[report], state=(0, 4))
    with pytest.raises(RuntimeError):
        health.probe_robot({"robot": {"ip": "unused"}})
    assert not any(call.startswith("WRITE:") for call in calls)
    assert calls[-1] == "disconnect"


def test_stopped_robot_passes_equipment_check_without_activation(monkeypatch):
    calls = acknowledgement_arm(monkeypatch, reports=[(0, [0, 0])], state=(0, 4))
    monkeypatch.setattr(health, "EquipmentLease", nullcontext)
    for name in ("probe_gripper", "probe_camera", "probe_scale"):
        monkeypatch.setattr(health, name, lambda cfg: {"message": "read OK"})
    result = health.check_equipment({"robot": {"ip": "unused"}}, "hardware")
    assert result["ok"] is True
    assert result["equipment"]["robot"]["status"] == "checked"
    assert result["equipment"]["robot"]["state"] == 4
    assert not any(call.startswith("WRITE:") for call in calls)


def test_camera_failure_still_closes_capture_process(monkeypatch):
    calls = []

    class Camera:
        def __init__(self, cfg, live):
            assert live is False

        def start(self):
            calls.append("start")

        def snapshot(self, **kwargs):
            raise RuntimeError("no fresh frame")

        def stop(self):
            calls.append("stop")

    monkeypatch.setitem(sys.modules, "efg.camera_process", SimpleNamespace(ProcessCameraStream=Camera))
    with pytest.raises(RuntimeError, match="no fresh frame"):
        health.probe_camera({})
    assert calls == ["start", "stop"]


def test_probe_failure_cannot_clear_equipment_fault(monkeypatch):
    monkeypatch.setattr(health, "EquipmentLease", nullcontext)
    for name in ("probe_robot", "probe_camera", "probe_gripper"):
        monkeypatch.setattr(health, name, lambda cfg: {"message": "read OK"})

    def failed(cfg):
        raise RuntimeError("scale powered off")

    monkeypatch.setattr(health, "probe_scale", failed)
    result = health.check_equipment({}, "hardware")
    assert result["ok"] is False
    assert result["equipment"]["scale"]["status"] == "error"
    assert result["equipment"]["robot"]["status"] == "checked"


def test_warning_is_reported_separately_without_clearing_recovery_gate(monkeypatch):
    monkeypatch.setattr(health, "EquipmentLease", nullcontext)
    for name in ("probe_scale", "probe_camera", "probe_gripper"):
        monkeypatch.setattr(health, name, lambda cfg: {"message": "read OK"})

    def warning(cfg):
        raise health.RobotWarning(14)

    monkeypatch.setattr(health, "probe_robot", warning)
    result = health.check_equipment({}, "hardware")
    assert result["ok"] is False
    robot = result["equipment"]["robot"]
    assert robot["status"] == "warning"
    assert robot["error_code"] == 0
    assert robot["warn_code"] == 14
    assert "경고 14 확인·해제" in robot["message"]
    assert result["equipment"]["camera"]["status"] == "checked"


def test_inference_probe_only_uses_camera(monkeypatch):
    monkeypatch.setattr(health, "EquipmentLease", nullcontext)

    def forbidden(cfg):
        raise AssertionError("inference must not touch this device")

    for name in ("probe_robot", "probe_gripper", "probe_scale"):
        monkeypatch.setattr(health, name, forbidden)
    monkeypatch.setattr(health, "probe_camera", lambda cfg: {"message": "fresh frame"})
    result = health.check_equipment({"_console": {"mode": "inference"}}, "hardware")
    assert result["ok"] is True
    assert result["equipment"]["robot"]["status"] == "unused"


def test_simulated_check_does_not_acquire_devices(monkeypatch):
    def forbidden():
        raise AssertionError("simulation must never acquire devices")

    monkeypatch.setattr(health, "EquipmentLease", forbidden)
    result = health.check_equipment({}, "simulated")
    assert result["ok"] is True
    assert all(item["status"] == "simulated" for item in result["equipment"].values())


def acknowledgement_arm(monkeypatch, *, reports=None, state=(0, 2), states=None,
                        queue=(0, 0), mode=0, clear_code=0):
    """SDK double: connecting attempts hidden cleanup, just like SDK 1.18.4."""
    calls = []
    reports = list(reports or [(0, [0, 14]), (0, [0, 14]), (0, [0, 0])])
    states = list(states or [state])
    clock = iter([0, 1])
    monkeypatch.setattr(health.time, "monotonic", lambda: next(clock))

    class Arm:
        def __init__(self, *args, **kwargs):
            assert kwargs["do_not_open"] is True
            self.mode = mode
            self._arm = SimpleNamespace(clean_warn=self.clear_warning,
                                        clean_error=lambda: calls.append("WRITE:clean_error"))

        def clear_warning(self):
            calls.append("WRITE:clean_warn")
            if isinstance(clear_code, Exception):
                raise clear_code
            return clear_code

        def connect(self):
            calls.append("connect")
            self._arm.clean_warn()
            self._arm.clean_error()

        def get_err_warn_code(self):
            calls.append("read_codes")
            return reports.pop(0) if len(reports) > 1 else reports[0]

        def get_state(self):
            calls.append("read_state")
            return states.pop(0) if len(states) > 1 else states[0]

        def get_cmdnum(self):
            calls.append("read_queue")
            return queue

        def set_state(self, *args, **kwargs):
            calls.append("WRITE:set_state")
            return 0

        def set_mode(self, *args, **kwargs):
            calls.append("WRITE:set_mode")
            return 0

        def motion_enable(self, *args, **kwargs):
            calls.append("WRITE:motion_enable")
            return 0

        def disconnect(self):
            calls.append("disconnect")

    monkeypatch.setitem(sys.modules, "xarm.wrapper", SimpleNamespace(XArmAPI=Arm))
    return calls


def acknowledgement_config():
    return {"robot": {"ip": "unused"}, "_console": {"acknowledge_robot_warning": 14}}


@pytest.mark.parametrize("state", [2, 4])
def test_explicit_acknowledgement_clears_only_warning_after_idle_and_reread(monkeypatch, state):
    calls = acknowledgement_arm(monkeypatch, state=(0, state))
    result = health.probe_robot(acknowledgement_config())
    assert calls == ["connect", "read_codes", "read_state", "read_queue", "read_codes",
                     "WRITE:clean_warn", "read_codes", "read_state", "read_queue", "disconnect"]
    assert result["error_code"] == result["warn_code"] == 0
    assert result["state"] == state
    assert result["pending"] == result["mode"] == 0
    if state == 4:
        assert "STOP 상태" in result["message"]
        assert "시작 시 활성화" in result["message"]
    assert result["warning_acknowledgement"] == {
        "requested_code": 14, "before": {"error_code": 0, "warn_code": 14},
        "clear_called": True, "clear_return_code": 0,
        "after": {"error_code": 0, "warn_code": 0},
    }


def test_warning_already_cleared_does_not_send_write(monkeypatch):
    calls = acknowledgement_arm(monkeypatch, reports=[(0, [0, 0])])
    result = health.probe_robot(acknowledgement_config())
    assert not any(call.startswith("WRITE:") for call in calls)
    assert result["warning_acknowledgement"]["clear_called"] is False
    assert result["warning_acknowledgement"]["before"] == {"error_code": 0, "warn_code": 0}
    assert "이미 해제됨" in result["message"]


def test_warning_cleared_between_reads_does_not_send_write(monkeypatch):
    calls = acknowledgement_arm(monkeypatch, reports=[(0, [0, 14]), (0, [0, 0])])
    result = health.probe_robot(acknowledgement_config())
    assert not any(call.startswith("WRITE:") for call in calls)
    assert result["warning_acknowledgement"]["clear_called"] is False
    assert result["warning_acknowledgement"]["before"]["warn_code"] == 14
    assert result["warning_acknowledgement"]["after"]["warn_code"] == 0


@pytest.mark.parametrize("reports", [
    [(0, [0, 13])],
    [(0, [3, 14])],
    [(-1, [0, 14])],
    [(0, [0])],
    [(0, [False, 14])],
    [(0, [0, 14]), (0, [0, 13])],
    [(0, [0, 14]), (0, [3, 14])],
    [(0, [0, 14]), (-1, [0, 14])],
])
def test_acknowledgement_rejects_other_warning_error_or_bad_read_without_write(monkeypatch, reports):
    calls = acknowledgement_arm(monkeypatch, reports=reports)
    with pytest.raises(RuntimeError) as failure:
        health.probe_robot(acknowledgement_config())
    assert not any(call.startswith("WRITE:") for call in calls)
    assert calls[-1] == "disconnect"
    assert failure.value.warning_acknowledgement["clear_called"] is False


@pytest.mark.parametrize("state,queue,mode", [
    ((0, 0), (0, 0), 0),
    ((0, 1), (0, 0), 0),
    ((0, 3), (0, 0), 0),
    ((0, 5), (0, 0), 0),
    ((0, 6), (0, 0), 0),
    ((0, 2), (0, 1), 0),
    ((0, 2), (0, 0), 1),
    ((-1, 2), (0, 0), 0),
    ((0, 2), (-1, 0), 0),
    ((0, 2), (0, 0), False),
    ((0, 4), (0, 1), 0),
    ((0, 4), (0, 0), 1),
    ((-1, 4), (0, 0), 0),
    ((0, 4), (-1, 0), 0),
])
def test_acknowledgement_requires_successful_stopped_mode_and_empty_queue(monkeypatch, state, queue, mode):
    calls = acknowledgement_arm(monkeypatch, state=state, queue=queue, mode=mode)
    with pytest.raises(RuntimeError, match="빈 명령 큐"):
        health.probe_robot(acknowledgement_config())
    assert not any(call.startswith("WRITE:") for call in calls)


@pytest.mark.parametrize("moving_state", [0, 1])
def test_acknowledgement_rejects_motion_after_clearing_warning(monkeypatch, moving_state):
    calls = acknowledgement_arm(monkeypatch, states=[(0, 4), (0, moving_state)])
    with pytest.raises(RuntimeError, match="빈 명령 큐") as failure:
        health.probe_robot(acknowledgement_config())
    assert [call for call in calls if call.startswith("WRITE:")] == ["WRITE:clean_warn"]
    assert failure.value.warning_acknowledgement["clear_called"] is True
    assert calls[-1] == "disconnect"


@pytest.mark.parametrize("clear_code,post_report", [
    (-1, (0, [0, 0])),
    (0, (0, [0, 14])),
    (0, (0, [0, 13])),
    (0, (0, [3, 0])),
    (0, (-1, [0, 0])),
])
def test_acknowledgement_requires_clear_return_and_fresh_clean_codes(monkeypatch, clear_code, post_report):
    calls = acknowledgement_arm(monkeypatch, clear_code=clear_code,
                                reports=[(0, [0, 14]), (0, [0, 14]), post_report])
    with pytest.raises(RuntimeError) as failure:
        health.probe_robot(acknowledgement_config())
    assert calls.count("WRITE:clean_warn") == 1
    assert "WRITE:clean_error" not in calls
    audit = failure.value.warning_acknowledgement
    assert audit["clear_called"] is True
    assert audit["clear_return_code"] == clear_code
    assert calls[-1] == "disconnect"


def test_failed_clear_rpc_records_unknown_result_without_retry(monkeypatch):
    calls = acknowledgement_arm(monkeypatch, clear_code=RuntimeError("connection lost"))
    with pytest.raises(RuntimeError, match="connection lost") as failure:
        health.probe_robot(acknowledgement_config())
    assert calls.count("WRITE:clean_warn") == 1
    assert calls[-1] == "disconnect"
    audit = failure.value.warning_acknowledgement
    assert audit["clear_called"] is True
    assert audit["clear_return_code"] is None
    assert audit["after"] is None


@pytest.mark.parametrize("requested", [True, False, 0, 13, 15, "14", 14.0])
def test_only_explicit_integer_warning_14_is_accepted(monkeypatch, requested):
    calls = acknowledgement_arm(monkeypatch)
    cfg = acknowledgement_config()
    cfg["_console"]["acknowledge_robot_warning"] = requested
    with pytest.raises(ValueError, match="경고 14만"):
        health.probe_robot(cfg)
    assert calls == []


@pytest.mark.parametrize("reports,status", [
    ([(0, [0, 14]), (0, [0, 14]), (0, [0, 0])], "checked"),
    ([(0, [0, 14]), (0, [0, 13])], "warning"),
    ([(0, [3, 14])], "error"),
])
def test_equipment_result_preserves_acknowledgement_audit(monkeypatch, reports, status):
    acknowledgement_arm(monkeypatch, reports=reports)
    monkeypatch.setattr(health, "EquipmentLease", nullcontext)
    for name in ("probe_gripper", "probe_camera", "probe_scale"):
        monkeypatch.setattr(health, name, lambda cfg: {"message": "read OK"})
    result = health.check_equipment(acknowledgement_config(), "hardware")
    assert result["ok"] is (status == "checked")
    robot = result["equipment"]["robot"]
    assert robot["status"] == status
    assert robot["warning_acknowledgement"]["requested_code"] == 14
