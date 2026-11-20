"""Read-only equipment checks for the console; no enable/reset/motion commands."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .experiment_console import atomic_json
from .experiment_runner import EquipmentLease


def probe_robot(cfg):
    # Do not instantiate XArm7: its constructor clears controller errors.
    from xarm.wrapper import XArmAPI
    arm = XArmAPI(cfg["robot"]["ip"], is_radian=True, do_not_open=True)
    try:
        # SDK 1.18.4 _check_version(is_first=True) calls clean_warn while
        # connecting. Suppress that write on this isolated read-only instance;
        # get_err_warn_code must report the original warning to the operator.
        # Fail before connecting if this SDK interface is no longer available.
        underlying = arm._arm
        if not callable(getattr(underlying, "clean_warn", None)) or not callable(getattr(underlying, "clean_error", None)):
            raise RuntimeError("SDK 읽기 전용 연결을 지원하지 않습니다. xArm SDK 인터페이스를 확인하세요")
        underlying.clean_warn = lambda *args, **kwargs: 0
        underlying.clean_error = lambda *args, **kwargs: 0
        arm.connect()
        deadline = time.monotonic() + .2
        while True:
            code, errors = arm.get_err_warn_code()
            if code != 0 or not errors or any(errors):
                raise RuntimeError(f"로봇 오류/경고: code={code}, values={errors} · 제어기에서 확인하세요")
            state_code, state = arm.get_state()
            queue_code, pending = arm.get_cmdnum()
            if state_code or queue_code or state != 2 or pending != 0 or arm.mode != 0:
                raise RuntimeError(f"로봇 정지·빈 명령 큐를 확인하세요: state={state}, pending={pending}, mode={arm.mode}")
            if time.monotonic() >= deadline:
                break
            time.sleep(.05)
        return {"message": "오류 없음 · 정지·빈 명령 큐 확인 (이동·오류 해제 없음)"}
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
                if inference and device != "camera":
                    result["equipment"][device] = {"status": "unused", "message": "추론만 실행 시 사용하지 않음"}
                    continue
                try:
                    values = probe(cfg)
                    result["equipment"][device] = {"status": "checked", **values,
                        "checked_at": datetime.now(timezone.utc).isoformat()}
                except Exception as exc:
                    result["ok"] = False
                    result["equipment"][device] = {"status": "error", "message": str(exc)}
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
