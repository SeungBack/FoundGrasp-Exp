"""Equipment checks; warning 14 clears only on an explicit acknowledgement.

Normal checks are read-only. No path enables motion or clears robot errors.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .experiment_console import atomic_json
from .experiment_runner import EquipmentLease
from .robot_status import controller_fault_detail


class RobotWarning(RuntimeError):
    """A controller warning still requires review, but is not a robot error."""

    def __init__(self, code):
        self.warn_code = code
        # xArm SDK ControllerWarnCodeMap / doc/api/xarm_api_code.md.
        meaning = {
            11: "명령 대기열이 가득 참", 12: "명령 인자 오류",
            13: "지원하지 않는 명령", 14: "요청한 자세·명령의 해를 찾지 못함",
            15: "Modbus 명령 대기열이 가득 참",
        }.get(code, "컨트롤러 경고")
        action = ("아래 ‘경고 14 확인·해제’를 누르면 정지 상태를 확인한 뒤 경고를 해제합니다."
                  if code == 14 else
                  "xArm Studio에서 경고를 확인·해제한 뒤 장비 상태 확인을 다시 누르세요.")
        super().__init__(f"로봇 경고 {code}: {meaning} (로봇 오류 0). {action}")


def probe_robot(cfg):
    # Use a dedicated read-only connection, with explicit warning acknowledgement.
    from xarm.wrapper import XArmAPI
    requested = cfg.get("_console", {}).get("acknowledge_robot_warning")
    if requested is not None and (type(requested) is not int or requested != 14):
        raise ValueError("명시적으로 확인한 로봇 경고 14만 해제할 수 있습니다")
    acknowledgement = ({"requested_code": 14, "before": None, "clear_called": False,
                        "clear_return_code": None, "after": None}
                       if requested == 14 else None)
    arm = XArmAPI(cfg["robot"]["ip"], is_radian=True, do_not_open=True)

    def read_codes():
        code, errors = arm.get_err_warn_code()
        if (type(code) is not int or code != 0 or not isinstance(errors, (list, tuple))
                or len(errors) != 2 or any(type(value) is not int for value in errors)):
            raise RuntimeError(f"로봇 오류/경고 조회 실패: code={code}, values={errors}")
        return {"error_code": errors[0], "warn_code": errors[1]}

    def require_codes(codes, allowed_warning):
        if codes["error_code"]:
            if codes["error_code"] == 31:
                raise RuntimeError(
                    f"로봇 오류 31 (경고 {codes['warn_code']}) · C31 충돌 감지에 따른 보호 정지. "
                    "xArm Studio에서 정지 원인을 확인하세요. "
                    "도착 판정 기록과 장비 상태 확인은 로봇 오류를 해제하지 않습니다.")
            raise RuntimeError(controller_fault_detail(arm, codes["error_code"], codes["warn_code"])
                               + " · xArm Studio에서 확인하세요")
        if codes["warn_code"] not in (0, allowed_warning):
            raise RobotWarning(codes["warn_code"])

    def require_stopped():
        state_code, state = arm.get_state()
        queue_code, pending = arm.get_cmdnum()
        mode = arm.mode
        if (type(state_code) is not int or state_code != 0 or type(queue_code) is not int
                or queue_code != 0 or type(state) is not int or state not in (2, 4)
                or type(pending) is not int or pending != 0 or type(mode) is not int or mode != 0):
            raise RuntimeError(f"로봇 정지·빈 명령 큐를 확인하세요: state={state}, pending={pending}, mode={mode}")
        # STOP (4) is also used by XArm7.stop_motion(). Health checks preserve
        # that state; only the normal startup path may enable motion again.
        return {"state": state, "pending": pending, "mode": mode}

    try:
        # SDK 1.18.4 _check_version(is_first=True) calls clean_warn while
        # connecting. Suppress that write on this isolated read-only instance;
        # get_err_warn_code must report the original warning to the operator.
        # Fail before connecting if this SDK interface is no longer available.
        underlying = arm._arm
        if not callable(getattr(underlying, "clean_warn", None)) or not callable(getattr(underlying, "clean_error", None)):
            raise RuntimeError("SDK 읽기 전용 연결을 지원하지 않습니다. xArm SDK 인터페이스를 확인하세요")
        clear_warning = underlying.clean_warn
        underlying.clean_warn = lambda *args, **kwargs: 0
        underlying.clean_error = lambda *args, **kwargs: 0
        arm.connect()
        deadline = time.monotonic() + .2
        while True:
            codes = read_codes()
            if acknowledgement is not None:
                if acknowledgement["before"] is None:
                    acknowledgement["before"] = codes.copy()
                acknowledgement["after"] = codes.copy()
            allowed_warning = 14 if acknowledgement is not None else 0
            require_codes(codes, allowed_warning)
            stopped = require_stopped()
            if time.monotonic() >= deadline:
                break
            time.sleep(.05)
        if acknowledgement is not None:
            # Read warnings again after the idle checks, immediately before the
            # only permitted write. A new error/different warning is not covered
            # by the operator's acknowledgement and must never be cleared.
            codes = read_codes()
            acknowledgement["after"] = codes.copy()
            require_codes(codes, 14)
            if codes["warn_code"] == 14:
                acknowledgement["clear_called"] = True
                acknowledgement["after"] = None
                result = clear_warning()
                acknowledgement["clear_return_code"] = result
                codes = read_codes()
                acknowledgement["after"] = codes.copy()
                if type(result) is not int or result != 0:
                    raise RuntimeError(f"로봇 경고 14 해제 명령 실패: code={result}")
                require_codes(codes, 0)
                stopped = require_stopped()
            message = ("경고 14 확인·해제 완료"
                       if acknowledgement["clear_called"] else
                       "경고가 이미 해제됨")
        else:
            message = "오류 없음"
        state_message = ("STOP 상태·빈 명령 큐 확인 · 시작 시 활성화"
                         if stopped["state"] == 4 else "정지·빈 명령 큐 확인")
        result = {"message": f"{message} · {state_message} (이동·오류 해제 없음)",
                  **codes, **stopped}
        if acknowledgement is not None:
            result["warning_acknowledgement"] = acknowledgement
        return result
    except Exception as exc:
        if acknowledgement is not None:
            exc.warning_acknowledgement = acknowledgement
        raise
    finally:
        arm.disconnect()


def probe_gripper(cfg):
    from .paths import KORAS_ROOT, add_vendor_paths
    add_vendor_paths(KORAS_ROOT)
    from koras_gripper_wrapper import KorasGripper
    grip = KorasGripper(cfg["gripper"]["port"], slave_id=int(cfg["gripper"]["slave_id"]))
    try:
        if not grip.connect(initialize=False):
            raise RuntimeError("그리퍼 직렬 포트를 열 수 없습니다")
        status = grip.read_status()
        if status is None:
            raise RuntimeError("그리퍼 상태 응답 없음")
        if status.fault or status.initialized or status.motor_vel != 0:
            raise RuntimeError("그리퍼 fault·초기화·이동 상태를 확인하세요")
        return {"message": "상태 읽기 정상 · 개폐 방향·힘 검증은 시작 시 수행"}
    finally:
        grip.disconnect()


def probe_camera(cfg):
    from .camera_process import ProcessCameraStream
    camera = ProcessCameraStream(cfg, live=False)
    try:
        camera.start()
        rgb, _, _ = camera.snapshot(timeout=10, fresh=True)
        return {"message": f"새 RGB-D 수신 {rgb.shape[1]}×{rgb.shape[0]}"}
    finally:
        camera.stop()


def probe_scale(cfg):
    from .scale import DymoScale, StabilityConfig
    settings = cfg.get("scale_pilot", {})
    with DymoScale(settings.get("device")) as scale:
        scale.discard_pending()
        weight = scale.read_stable(timeout_s=settings.get("timeout_s", 10),
                                   config=StabilityConfig(**settings.get("stability", {})))
        return {"message": f"새 안정 무게 {weight.weight_g:g} g 확인", "weight_g": weight.weight_g}


def check_equipment(cfg, backend):
    devices = ("robot", "gripper", "camera", "scale")
    if backend == "simulated":
        return {"ok": True, "backend": backend, "equipment": {
            k: {"status": "simulated", "message": "모의 점검 완료 · 실제 장비 미연결", "checked_at": datetime.now(timezone.utc).isoformat()}
            for k in devices}}
    result = {"ok": True, "backend": backend, "equipment": {}}
    inference = cfg.get("_console", {}).get("mode") == "inference"
    try:
        with EquipmentLease():
            for device, probe in zip(devices, (probe_robot, probe_gripper, probe_camera, probe_scale)):
                if device == "scale" and cfg.get("scale_pilot", {}).get("enabled") is False:
                    result["equipment"][device] = {"status": "unused", "message": "저울 사용 꺼짐"}
                    continue
                if inference and device != "camera":
                    result["equipment"][device] = {"status": "unused", "message": "추론만 실행 시 사용하지 않음"}
                    continue
                try:
                    values = probe(cfg)
                    result["equipment"][device] = {"status": "checked", **values,
                        "checked_at": datetime.now(timezone.utc).isoformat()}
                except RobotWarning as exc:
                    result["ok"] = False
                    result["equipment"][device] = {"status": "warning", "message": str(exc),
                                                    "error_code": 0, "warn_code": exc.warn_code}
                    if hasattr(exc, "warning_acknowledgement"):
                        result["equipment"][device]["warning_acknowledgement"] = exc.warning_acknowledgement
                except Exception as exc:
                    if not (device == 'scale' and
                            cfg.get('scale_pilot', {}).get('required', True) is False):
                        result["ok"] = False
                    result["equipment"][device] = {"status": "error", "message": str(exc)}
                    if hasattr(exc, "warning_acknowledgement"):
                        result["equipment"][device]["warning_acknowledgement"] = exc.warning_acknowledgement
    except Exception as exc:
        result["ok"] = False
        result["equipment"] = {k: {"status": "error", "message": str(exc)} for k in devices}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--backend", choices=("hardware", "simulated"), required=True)
    args = parser.parse_args()
    cfg = json.loads((args.directory / "config.json").read_text())
    result = check_equipment(cfg, args.backend)
    atomic_json(args.directory / "result.json", result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
