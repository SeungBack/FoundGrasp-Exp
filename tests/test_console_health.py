"""Read-only probes must never hide a controller warning or move a device."""
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest

from efg import console_health as health


def test_robot_connect_does_not_clear_sdk_warning(monkeypatch):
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
            return 0, [0, 8]

        def disconnect(self):
            calls.append("disconnect")

    monkeypatch.setitem(sys.modules, "xarm.wrapper", SimpleNamespace(XArmAPI=Arm))
    with pytest.raises(RuntimeError, match="오류/경고"):
        health.probe_robot({"robot": {"ip": "unused"}})
    assert calls == ["connect", "disconnect"]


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


@pytest.mark.parametrize("state,pending,mode", [(0, 0, 0), (2, 1, 0), (2, 0, 1)])
def test_robot_probe_requires_stopped_empty_queue(monkeypatch, state, pending, mode):
    class Arm:
        def __init__(self, *args, **kwargs):
            self._arm = SimpleNamespace(clean_warn=lambda: None, clean_error=lambda: None)
            self.mode = mode

        def connect(self):
            pass

        def get_err_warn_code(self):
            return 0, [0, 0]

        def get_state(self):
            return 0, state

        def get_cmdnum(self):
            return 0, pending

        def disconnect(self):
            pass

    monkeypatch.setitem(sys.modules, "xarm.wrapper", SimpleNamespace(XArmAPI=Arm))
    with pytest.raises(RuntimeError, match="빈 명령 큐"):
        health.probe_robot({"robot": {"ip": "unused"}})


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
