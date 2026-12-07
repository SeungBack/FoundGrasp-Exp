"""파지-이적재 데모 루프 — run.py 가 호출한다.

  홈(스캔 자세) → 캡처 → 검출(detector.name) → 공유 후처리(폭 한계·충돌필터·정렬)
  → ROI 필터 → 선정(순위 순, IK·J7·카메라 상향·하강 제한)
  → pre-grasp 이동 중 그리퍼 폭 조절 → 완료 확인 → 접근 → 파지
  → 이송: Cartesian 연결 또는 상방 정지 후 조인트 이송 → 릴리즈 정지 확인 → 놓기 → 반복
  → 실패: pre-grasp 복귀 → 홈 → 재스캔 (직전 실패 지점 반경 제외)
  ROI 내 후보 0개 → 대기, 사용자 입력(Enter 재개 / q 종료).
  제어된 종료(Ctrl+C 1회·q·취소) 시 홈 복귀. 이동 실패 abort는 그 자리 정지.

입력·검출·공유 필터는 perception.detect_frame으로 오프라인 검사와 공유한다.
기본 검출기는 FoundGrasp이며 공통 실행 설정은 configs/base.yaml.
"""
from dataclasses import asdict
import json
import re
import select
import signal
import sys
import threading
import time

import cv2
import numpy as np

from .camera import CameraError
from .camera_process import ProcessCameraStream as CameraStream
from .config import get, require
from . import console
from .detectors import build_detector
from .delivery import DeliveryPilot
from .delivery_async import ScaleMeasurementCancelled, ScaleMeasurementWorker
from .floor import load_floor_surface, clamp_to_floor
from .execution_geometry import ExecutionScene, FingerGeometry
from .escape_geometry import inspect_axis_extension
from .motion import (connect_robot, go_home, move_tcp, approach_blended,
                     lift_and_transfer_blended, log_controller_fault, recover_unclosed_pick,
                     capture_motion_fault)
from .motion_command import MotionCancelled, PlanRejected
from .motion_evidence import (begin_motion_evidence, mark_motion_evidence,
                              snapshot_motion_evidence, record_feedback_snapshot)
from .pick_plan import prepare_pick
from .transfer_plan import (prepare_transfer, transfer_waypoint, _require_stopped,
                            cartesian_transfer_radius)
from .payload import load_payload_check
from .perception import detect_frame, infer_grasps
from .postprocess import mask_depth_to_roi, uses_standalone_foundgrasp
from .recording import write_manifest, save_detection
from .roi import draw_overlay, exclude_near, project_px
from .se3 import inv_se3, pose_delta
from .selection import candidate_j7_limits, select_grasp
from .scale import ScaleError
from .transforms import load_hand_eye, camera_lateral_dir_tcp
from .timing import CycleTiming, TaktStats
from .viz import draw_score_grippers, gripper_segments_px
from .viz_rerun import RerunViz

GRIPPER_OPEN_TIMEOUT_S = 15.0  # pre-open 병행 실행 대기 한도


class _PlanningStopped(MotionCancelled):
    """Known cancellation, preserved through motion stop and worker cleanup."""


class _DeliveryReviewRequired(RuntimeError):
    """Completed scale measurements need an operator's delivery judgement."""


def _confirm_cancelled_motion_stopped(robot):
    """Read current controller state; never clear a fault or resume motion."""
    state_code, state = robot.arm.get_state()
    queue_code, pending = robot.arm.get_cmdnum()
    error_code, errors = robot.arm.get_err_warn_code()
    mode = robot.arm.mode
    if (any(type(value) is not int or value != 0
            for value in (state_code, queue_code, error_code))
            or any(type(value) is not int for value in (state, pending, mode))
            or not isinstance(errors, (tuple, list)) or len(errors) != 2
            or any(type(value) is not int for value in errors)):
        raise RuntimeError('로봇 정지 상태 읽기 실패')
    if state not in (2, 4) or pending != 0 or mode != 0 or errors[0] != 0 or errors[1] not in (0, 14):
        raise RuntimeError(f'로봇 정지 상태 미확인: state={state}, pending={pending}, '
                           f'mode={mode}, error={errors[0]}, warning={errors[1]}')
    return f'로봇 정지 확인: state={state}, pending={pending}, mode={mode}'


def _read_input(prompt, stream=None):
    """터미널 입력 대기 중에도 카메라 실패를 확인한다 (Linux 실행 환경)."""
    if stream is None:
        return input(prompt)
    print(prompt, end="", flush=True)
    while True:
        stream.raise_if_failed()
        ready, _, _ = select.select([sys.stdin], [], [], 0.1)
        if ready:
            answer = sys.stdin.readline()
            stream.raise_if_failed()
            if not answer:
                raise EOFError("터미널 입력 종료")
            return answer.rstrip("\n")


def confirm(msg, auto, stream=None):
    if stream is not None:
        stream.raise_if_failed()
    if auto:
        return True
    return _read_input(f"{msg} [y/N] ", stream).strip().lower() == "y"


def wait_user(stream, msg):
    """대기 후 사용자 입력. 반환: True=재개, False=종료."""
    stream.set_status("WAITING FOR USER (terminal)")
    ans = _read_input(f"{msg} [Enter=재개 / q=종료] ", stream).strip().lower()
    return ans != "q"


def wait_to_rescan(stream, stop, cfg, auto, message):
    """No feasible plan is an idle scene, not a controller fault."""
    if not auto:
        return wait_user(stream, message)
    delay = float(cfg.get("retry", {}).get("no_candidate_wait_s", 2.))
    if not np.isfinite(delay) or delay <= 0:
        raise ValueError("retry.no_candidate_wait_s는 유한한 양수여야 합니다")
    console.row("대기", f"실행 후보 없음 · {delay:g}초 후 자동 재스캔 (Ctrl+C=종료)")
    stream.set_status("NO FEASIBLE PLAN - waiting to rescan")
    deadline = time.monotonic() + delay
    while time.monotonic() < deadline:
        stream.raise_if_failed()
        if stop.requested or stream.quit_requested:
            return False
        time.sleep(min(.1, max(0., deadline - time.monotonic())))
    return not (stop.requested or stream.quit_requested)


def _abort_detail(robot, reason):
    """Attach the latched controller error to the console's stop reason."""
    try:
        code, errors = robot.arm.get_err_warn_code()
        if (code == 0 and isinstance(errors, (tuple, list)) and len(errors) == 2
                and type(errors[0]) is int and errors[0] > 0):
            detail = f"로봇 오류 {errors[0]}"
            if errors[0] == 31:
                detail += " · C31 충돌 감지에 따른 보호 정지"
            return f"{reason} · {detail}"
    except Exception:
        pass  # A diagnostic read must not replace the original abort reason.
    return reason


def _payload_verdict(robot, payload):
    """릴리즈 직전 페이로드 확인. 반환 (물체 있음 여부, 출력용 문구).

    판정 불가(자세 불일치·읽기 실패)는 통과 처리한다 — 실행 중인 데모를
    확인 수단의 문제로 중단시키지 않는다 (경고는 남긴다).
    """
    try:
        has, val = payload.measure(robot)
    except RuntimeError as e:
        print(f"  경고: 페이로드 확인 실패 ({e}) — 성공으로 간주")
        return True, None
    if has is None:
        print(f"  경고: 릴리즈 자세가 기준값 측정 자세와 다름 "
              f"(최대 {val:.2f}° > 허용) — 페이로드 확인 생략. "
              "릴리즈 자세를 다시 티칭했다면 scripts/calib_payload.py 재실행")
        return True, None
    return has, (f"Δ{val:+.3f} Nm (임계 {payload.min_delta_nm:.3f})")


def pick_and_place(robot, gripper, sel, cfg, auto, payload=None,
                   grip_check=True, stream=None, viz=None, stop=None, timing=None,
                   on_close_command=None, before_close=None, check_observation=None,
                   on_phase=None, planning_failure=None, on_motion=None, escape_scene=None):
    """파지 → 릴리즈. 반환: ("success"|"fail"|"abort", 사유).

    fail: 파지 실패 (pre-grasp 복귀 완료 또는 릴리즈 자세, 재시도 가능).
    abort: 이동 실패/사용자 취소 — 충돌 가능성이 있으므로 그 자리에 정지.
    grip_check=False: 판정으로 분기하지 않고 이송한다. 핑거 위치는 상세 출력에서 확인.
    """
    def phase(name):
        mark_motion_evidence(robot, 'phase', name=name)
        if on_phase is not None:
            on_phase(name)
        if timing is not None:
            labels = {
                "Pre-grasp / adjusting width / approach": "접근(폭 조절 병행)",
                "Closing gripper": "파지 닫힘",
                "Waiting for baseline": "닫기 전 저울 대기",
                "Retreat / rise / stop / transfer": "복귀·상승",
                "Retreat / rise / transfer": "복귀·상승·이송",
                "Joint transfer": "조인트 이송",
                "Preparing joint transfer": "이송 계획",
                "At release pose": "릴리즈 준비",
                "Releasing": "개방",
                "Pre-grasp / opening": "pre-grasp(폭 조절 병행)",
                "Waiting for approach confirmation": "사용자 확인",
                "Approaching": "접근",
                "Preparing transfer": "상승 계획",
                "Returning for replanning": "재계획 복귀",
                "Reopening / retracting": "실패 후 복귀",
            }
            timing.mark(labels.get(name, name))
        if viz is not None:
            viz.log_stage(name)

    r = cfg["robot"]
    d = cfg["drop"]
    if check_observation is not None:
        check_observation()
    if stream is not None:
        stream.raise_if_failed()

    prepared_pick = getattr(sel, "pick_plan", None)
    transfer_sign = getattr(sel, "transfer_sign", 1)
    if prepared_pick is not None:
        prepared_pick.check_start(robot)
    else:
        # Manual/direct calls retain the endpoint guard. Automatic demo picks
        # arrive with a complete native-checked plan, including alternative lifts.
        T_transfer, _ = transfer_waypoint(
            sel.T_tcp_pre, sel.T_tcp_lift, d, robot.R_home_tcp, closing_sign=transfer_sign)
        if not robot.check_flange_ik(T_transfer @ inv_se3(robot.T_flange_tcp)):
            print(f"  상승 경유점 사전 IK 실패: TCP {np.round(T_transfer[:3, 3] * 1000, 1).tolist()} mm")
            return "abort", "상승 경유점 사전 IK"
        if cfg.get("selection", {}).get("ik_check_per_candidate", False):
            lo, hi = candidate_j7_limits(cfg["selection"])
            for T in (sel.T_tcp_pre, sel.T_tcp_grasp, T_transfer):
                joints = robot.flange_ik_joints_deg(T @ inv_se3(robot.T_flange_tcp))
                if (joints is None or len(joints) != 7 or not np.isfinite(joints).all()
                        or not lo <= joints[6] <= hi):
                    return "abort", "선정 경로 사전 IK/J7 재검사"
    # 기본 모드에서는 pre-grasp 이동 중 폭 조절, 완료 확인 후 최종 접근한다.
    # 최초 활성화 후에는 준비 상태만 확인하며 재활성화 대기를 반복하지 않는다.
    robot.enable_motion()
    if stream is not None:
        stream.raise_if_failed()
    if auto:
        def check_approach():
            if stream is not None:
                stream.raise_if_failed()
            if stop is not None and stop.requested:
                raise _PlanningStopped("사용자 정지 요청")
            if check_observation is not None:
                check_observation()

        def check_preopen():
            # Width adjustment blocks the host while pre-grasp is moving.
            # Monitor that interval too, without requiring an empty motion queue.
            check_approach()
            if prepared_pick is None:
                return
            state_code, state = robot.arm.get_state()
            error_code, errors = robot.arm.get_err_warn_code()
            if (state_code or error_code or state not in (0, 1, 2)
                    or not isinstance(errors, (tuple, list)) or not errors or errors[0]
                    or robot.arm.mode != 0):
                if error_code == 0 and isinstance(errors, (tuple, list)) and len(errors) == 2 and errors[0]:
                    capture_motion_fault(robot, '접근 중 폭 조절', approach_metrics)
                raise RuntimeError(f"접근 중 폭 조절: 로봇 오류/정지 "
                                   f"(state={state}, error={errors}, mode={robot.arm.mode})")
            joint_code, raw_joints = robot.arm.get_servo_angle(is_radian=False)
            try:
                joints = np.asarray(raw_joints, dtype=float)
            except (TypeError, ValueError) as exc:
                raise RuntimeError("접근 중 폭 조절: 실제 관절 판독 오류") from exc
            if joint_code or joints.shape != (7,) or not np.isfinite(joints).all():
                raise RuntimeError("접근 중 폭 조절: 실제 관절 판독 오류")
            lo, hi = cfg["selection"].get("j7_limit_deg", [-89., 90.])
            if not lo <= joints[6] <= hi:
                raise RuntimeError(f"접근 중 폭 조절: 실측 J7 {joints[6]:.2f}° 제한 초과")

        phase("Pre-grasp / adjusting width / approach")
        approach_metrics = {}
        width_metrics = {}
        width_options = ({'metrics': width_metrics}
                         if get(cfg, 'gripper.pre_open_during_reporting', False) else {})
        planned = {} if prepared_pick is None else dict(
            commands=prepared_pick.approach_commands,
            j7_limits=cfg["selection"].get("j7_limit_deg", [-89., 90.]))
        if prepared_pick is not None:
            pre_command, grasp_command = prepared_pick.approach_commands
            transition = 'pre-grasp 감속·정지 후 접근' if pre_command.radius < 0 else '연결 접근'
            console.row("접근 명령", f"pre-grasp {pre_command.speed:g} → grasp {grasp_command.speed:g} mm/s · {transition}")
        approached = False
        try:
            approached = approach_blended(
                robot, sel.T_tcp_pre, sel.T_tcp_grasp, r, check=check_approach,
                prepare=lambda: gripper.pre_open(
                    sel.open_width_m, check=check_preopen, **width_options),
                metrics=approach_metrics, **planned)
        finally:
            if on_motion is not None:
                on_motion(approach_execution=dict(approach_metrics, width=width_metrics,
                                                 arrived=approached,
                                                 joint_rate_screen=list(getattr(
                                                     prepared_pick, 'approach_joint_rate_screen', ()))))
        if not approached:
            message = approach_metrics.get('failure_message')
            return "abort", "연속 접근 이동" + (f': {message}' if message else '')
        if timing is not None and approach_metrics:
            for key, label in (
                    ('before_queue_s', '접근 최종 명령 전'),
                    ('after_queue_s', '접근 최종 명령 후'),
                    ('width_s', '그리퍼 폭 조절 (접근과 병행)'),
                    ('confirm_s', '접근 도착 정지 확인')):
                if key in approach_metrics:
                    timing.detail(label, approach_metrics[key])
            timing.notes.append(
                f"접근 분해: 최종 명령 전 {approach_metrics['before_queue_s']:.2f}s · "
                f"명령 후 도착 확인 {approach_metrics['after_queue_s']:.2f}s")
            timing.notes.append(
                f"폭 조절 {approach_metrics['width_s']:.2f}s는 이동과 병행 (위 시간에 포함)")
            timing.notes.append(
                f"파지점 도착 후 정지 확인 {approach_metrics['confirm_s']:.2f}s (접근에 포함)")
            if width_metrics.get('early_command'):
                timing.notes.append(
                    f"폭 명령 선행 {width_metrics['early_lead_s']:.2f}s · "
                    '후보 확정 후 기록과 병행, 최종 접근 전 폭 도착 확인')
    else:
        res = {}
        t0 = time.monotonic()

        def _open():
            res["ok"] = gripper.pre_open(sel.open_width_m)
            res["t"] = time.monotonic() - t0

        phase("Pre-grasp / opening")
        opener = threading.Thread(target=_open, daemon=True)
        opener.start()
        moved = move_tcp(robot, sel.T_tcp_pre, r["travel_speed_mm_s"],
                         acc_mm_s2=r.get("travel_acc_mm_s2", r.get("approach_acc_mm_s2", 500)))
        t_move = time.monotonic() - t0
        opener.join(timeout=GRIPPER_OPEN_TIMEOUT_S)
        console.detail(f"병행: 이동 {t_move:.2f}s / 개방 {res.get('t', float('nan')):.2f}s")
        if opener.is_alive() or not res.get("ok"):
            return "abort", "그리퍼 개방"
        if not moved:
            return "abort", "pre-grasp 이동"
        phase("Waiting for approach confirmation")
        if not confirm("  그립 지점으로 접근할까요?", auto, stream=stream):
            return "abort", "사용자 취소"
        if stream is not None:
            stream.raise_if_failed()

        phase("Approaching")
        # Each command owns its acceleration; pre-grasp's faster setting must
        # not leak into the final approach through the SDK's parameter cache.
        ok_move = move_tcp(robot, sel.T_tcp_grasp, r["approach_speed_mm_s"],
                           acc_mm_s2=r.get("approach_acc_mm_s2", 500))
        if not ok_move:
            return "abort", "접근 이동"

    if auto:
        check_approach()

    def check_transfer():
        if stream is not None:
            stream.raise_if_failed()
        if stop is not None and stop.requested:
            raise _PlanningStopped("사용자 정지 요청")
        if check_observation is not None:
            check_observation()

    # Home-state IK is only a candidate screen. Finalize the return route at
    # the measured grasp state, before holding an object; execute that same plan.
    phase("Preparing transfer")
    camera_up = cfg.get("selection", {}).get("camera_up") or {}
    direction = (camera_lateral_dir_tcp(cfg, robot)
                 if camera_up.get("prefer", False) else None)
    constraint = None if direction is None else (
        direction, -np.sin(np.radians(float(camera_up.get("max_down_deg", 20.)))))
    try:
        preferred = ({} if prepared_pick is None else
                     {"preferred_route": prepared_pick.transfer_route})
        plan = prepare_transfer(
            robot, sel.T_tcp_pre, sel.T_tcp_lift, r, d, transfer_sign=transfer_sign,
            j7_limits=cfg.get("selection", {}).get("j7_limit_deg", [-89., 90.]),
            escape_workspace=cfg.get('selection', {}),
            escape_check=(None if escape_scene is None else
                          lambda route: inspect_axis_extension(escape_scene, route, sel.open_width_m)),
            # The 10-degree candidate reserve is a pre-approach screen, not a
            # second physical limit. Recheck the entire return route against
            # the hard limit from the measured grasp state, even if reserve
            # was consumed by the controller's redundant IK branch.
            camera_up=constraint, allow_symmetry=True, check=check_transfer, **preferred)
    except (CameraError, ScaleError, MotionCancelled):
        raise
    except PlanRejected as exc:
        print(f"[계획 기각] {exc}")
        if planning_failure is not None:
            planning_failure.update(reason=str(exc), retryable=True)
        if on_motion is not None:
            on_motion(transfer_rejection=dict(
                reason=str(exc), retryable=True,
                rejected_routes=list(getattr(exc, 'rejections', ())),
                planning_diagnostics=getattr(exc, 'planning_diagnostics', {})))
        if prepared_pick is None:
            return "abort", "상승 경로 준비"
        phase("Returning for replanning")
        console.row("재계획", "이송 대안 소진 · 그리퍼 개방 상태로 접근 경로 복귀 검사")
        check_transfer()
        recovery_metrics = {}
        try:
            recovered = recover_unclosed_pick(
                robot, prepared_pick, r, check=check_transfer,
                j7_limits=cfg["selection"].get("j7_limit_deg", [-89., 90.]),
                metrics=recovery_metrics)
        finally:
            if on_motion is not None:
                on_motion(recovery_execution=recovery_metrics)
        if recovered:
            return "replan", "경로 기각 · 스캔 위치 복귀 완료"
        return "abort", "재계획 복귀 실패"
    except RuntimeError as exc:
        print(f"[robot] {exc}")
        if planning_failure is not None:
            planning_failure.update(reason=str(exc), retryable=False)
        predicted = getattr(sel, "j7_range_deg", None)
        if predicted is not None:
            console.row("선정 시 IK", f"예상 J7 {predicted[0]:.1f}~{predicted[1]:.1f}° · "
                        "실측 파지 자세에서의 재검사와 다를 수 있음")
        return "abort", "상승 경로 준비"
    if plan.transfer_sign != transfer_sign:
        console.row("상승 계획", f"실측 자세에서 대칭 방향 변경 {transfer_sign:+d} → {plan.transfer_sign:+d}")
    if on_motion is not None:
        on_motion(transfer_plan=dict(
            route=getattr(plan, 'route_name', 'configured'), continuous=plan.continuous,
            single_ascent=plan.single_ascent,
            planning_diagnostics=getattr(plan, 'planning_diagnostics', {}),
            phase_choice=getattr(plan, 'phase_choice', None),
            rejected_routes=list(getattr(plan, 'rejections', ())),
            joint_rate_screen=list(getattr(plan, 'joint_rate_screen', ())),
            escape_scene_check=getattr(plan, 'escape_evidence', None),
            commands=[asdict(command) for command in plan.commands],
            units='Cartesian target mm/rad, speed mm/s, acceleration mm/s²; joint deg/deg/s/deg/s²',
            meaning='Native-accepted command limits, not measured velocity or contact clearance'))
    for rate in getattr(plan, 'joint_rate_screen', ()):
        if rate['speed_scale'] < 1:
            console.row('관절 속도 계획', f"{rate['label']} · J{rate['limiting_joint']} 표본 추정 "
                        f"{rate['nominal_peak_deg_s']:.1f}°/s · "
                        f"구간 명령 상한 {rate['speed_scale']:.0%} (실측 속도 아님)")
    limits = []
    for command in plan.commands:
        unit = '°' if command.kind == 'joint' else 'mm'
        limits.append(f"{command.label} {command.speed:g}{unit}/s "
                      f"(가속도 {command.acceleration:g}{unit}/s²)")
    console.row("상승 계획", (
        "속도 검사에 걸린 연결 구간만 감속 · " if plan.speed_scale < 1 else ""
    ) + " · ".join(limits))
    if d.get('cartesian_transfer_blend_radius_mm', 0):
        console.row('이송 방식', 'Cartesian 연결 · 릴리즈에서 정지'
                    if plan.commands[-1].kind == 'cartesian'
                    else '정지 후 조인트 이송 · Cartesian 대안 미채택')
    choice = getattr(plan, 'phase_choice', None)
    if choice:
        labels = {'continuous_cartesian': '연속 이송', 'stopped_joint': '상공 정지 후 관절 이송'}
        estimates = ' / '.join(
            f"{labels[key]} {value['total_s']:.2f}s"
            for key, value in choice['estimates'].items())
        console.row('이송 비교', f"{estimates} · 계산 추정 · {labels[choice['selected']]} 선택")
    if getattr(plan, "route_name", "configured") != "configured":
        console.row("상승 경로", f"{plan.route_name} · 이송 시작 Z {plan.upper[2, 3] * 1000:.0f} mm")
    if plan.single_ascent:
        console.row('상승 연결', '파지점 → 이송 높이 단일 명령 · pre-grasp 속도 전환 제거 · '
                    '첫 가속도 상한 유지, 첫 구간 고정 속도 상한 해제')
    elif plan.commands and plan.commands[0].radius > 0:
        connection = (f'첫 후퇴 연결 반경 {plan.commands[0].radius:g} mm · '
                      f'이송 시작 Z {plan.upper[2, 3] * 1000:.0f} mm · '
                      + ('상승 뒤 조인트 이송 전 정지 유지' if not plan.continuous
                         else 'Cartesian 릴리즈까지 연결' if plan.commands[-1].kind == 'cartesian'
                         else '조인트 이송까지 연결'))
        console.row('후퇴 연결', connection)
        if viz is not None:
            transfer_mode = ('stop before joint transfer' if not plan.continuous
                             else 'blend through Cartesian release'
                             if plan.commands[-1].kind == 'cartesian'
                             else 'blend into joint transfer')
            viz.log_text(f'Retreat blend radius {plan.commands[0].radius:g} mm; '
                         f'transfer start Z {plan.upper[2, 3] * 1000:.0f} mm; {transfer_mode}')
    if timing is not None:
        angle = pose_delta(plan.pre, plan.upper)[1]
        direction = {'grasp': '파지 방향 유지', 'upright': '가까운 수직',
                     'home': '홈'}[d.get('lift_orientation', 'upright')]
        if getattr(plan, "route_name", "configured") != "configured":
            direction = plan.route_name
        if plan.transfer_sign == -1:
            direction += '의 180° 대칭'
        timing.notes.append(f"상승 방향 {direction} · TCP 자세 전환 {angle:.1f}° · "
                            f"이송 시작 Z {plan.upper[2, 3] * 1000:.0f} mm")

    close_metrics = {}

    def check_close():
        check_transfer()
        state_code, state = robot.arm.get_state()
        error_code, errors = robot.arm.get_err_warn_code()
        queue_code, pending = robot.arm.get_cmdnum()
        if (state_code or error_code or queue_code or errors[0]
                or state != 2 or pending != 0 or robot.arm.mode != 0):
            close_metrics['detected_state'] = dict(state=state, pending=pending,
                                                   errors_reply=repr((error_code, errors)))
            raise RuntimeError(
                f"파지 닫힘 중 로봇 오류/정지 상태 변경 — 상승하지 않습니다 "
                f"(state={state}, error/warn={errors}, pending={pending}, "
                f"read_codes={[state_code, error_code, queue_code]})")

    phase("Waiting for baseline" if before_close is not None else "Closing gripper")
    try:
        check_close()
        if before_close is not None:
            before_close(check=check_close)
            check_close()
            phase("Closing gripper")
        record_feedback_snapshot(robot, 'before_gripper_close')
        check_close()
        def close_event(event, acknowledged=None):
            mark_motion_evidence(robot, 'gripper_close_' + str(event), acknowledged=acknowledged)
            if on_close_command is not None:
                if acknowledged is None:
                    on_close_command(event)
                else:
                    on_close_command(event, acknowledged)

        ok, pos = gripper.grip(check=check_close, on_command=close_event, metrics=close_metrics)
        check_close()
        record_feedback_snapshot(robot, 'after_gripper_close', record=close_metrics)
        check_close()
    except BaseException as exc:
        close_metrics['failure_message'] = str(exc)
        robot.stop_motion()
        try:
            gripper.stop()
        except Exception as stop_error:
            print(f"경고: 닫힘 중단 후 그리퍼 정지 실패 ({stop_error})")
        if isinstance(exc, RuntimeError) and not isinstance(exc, (CameraError, ScaleError, MotionCancelled)):
            capture_motion_fault(robot, '파지 닫힘', close_metrics, after_stop=True)
        if isinstance(exc, (CameraError, ScaleError, MotionCancelled)) or not isinstance(exc, RuntimeError):
            raise
        print(f"[gripper] {exc}")
        return "abort", f"파지 닫힘: {exc}"
    finally:
        if on_motion is not None:
            on_motion(close_execution=close_metrics)
    console.detail(f"닫힘: finger {pos}% · 판정 {'적용' if grip_check else '미적용'}")
    if not ok and grip_check:
        phase("Reopening / retracting")
        gripper.pre_open(sel.open_width_m)  # 완전 개방은 주변 물체와 충돌 위험
        if not move_tcp(robot, sel.T_tcp_pre, r["lift_speed_mm_s"]):
            return "abort", "파지 실패 후 복귀 이동"
        return "fail", "파지"

    phase("Retreat / rise / transfer" if plan.continuous else "Retreat / rise / stop / transfer")

    transfer_metrics = {}
    try:
        transferred = lift_and_transfer_blended(robot, plan, r, d,
                                               check=check_transfer, on_stage=phase,
                                               metrics=transfer_metrics)
    finally:
        if on_motion is not None:
            on_motion(transfer_execution=transfer_metrics)
    if not transferred:
        reason = transfer_metrics.get('failure_stage', '상승/이송 이동')
        if transfer_metrics.get('failure_message'):
            reason += ': ' + transfer_metrics['failure_message']
        return "abort", reason
    if timing is not None and transfer_metrics:
        if 'continuous_transfer_s' in transfer_metrics:
            timing.notes.append(
                f"복귀·상승·이송 연속 {transfer_metrics['continuous_transfer_s']:.2f}s · "
                f"릴리즈 도착 확인 {transfer_metrics['arrival_confirm_s']:.2f}s 포함")
        else:
            timing.notes.append(
                f"복귀·상승 명령~완료 {transfer_metrics['retreat_rise_s']:.2f}s "
                f"(정지 확인 {transfer_metrics['upper_confirm_s']:.2f}s 포함) · "
                f"릴리즈 도착 확인 {transfer_metrics['arrival_confirm_s']:.2f}s (이송에 포함)")

    # 놓기 직전 페이로드 확인 (옵션) — 고정 자세의 관절 중력 토크를 빈 손 기준과
    # 비교. grip_check=False에서도 측정·출력은 유지 (임계값 실측 자료).
    phase("At release pose")
    outcome = ("success", None)
    if payload is not None:
        has_obj, detail = _payload_verdict(robot, payload)
        if detail:
            print(f"  페이로드: {detail} → "
                  f"{'물체 있음' if has_obj else '빈 손'}"
                  + ("" if grip_check else " (판정 미적용)"))
        if not has_obj and grip_check:
            outcome = ("fail", "빈 손(페이로드)")
    phase("Releasing")
    if not gripper.release(sel.open_width_m, check=check_transfer):
        return "abort", "릴리즈 개방 실패"
    return outcome


def method_label(cfg):
    """기록용 방법 이름 (foundgrasp는 refiner 여부 구분)."""
    name = cfg["detector"].get("name", "foundgrasp")
    if name == "foundgrasp" and not get(cfg, "detector.foundgrasp.refiner.enabled", True):
        return "foundgrasp_detonly"
    return name


class StopRequest:
    """Ctrl+C requests a checked cancellation; a second raises KeyboardInterrupt."""

    def __init__(self):
        self.requested = False
        self._prev = signal.signal(signal.SIGINT, self._handler)

    def _handler(self, signum, frame):
        if self.requested:
            signal.signal(signal.SIGINT, self._prev)
            raise KeyboardInterrupt
        self.requested = True
        print("\n[정지 요청] 다음 동작을 차단하고 현재 이동의 정지·종료를 처리합니다 "
              "(즉시 중단: Ctrl+C 한 번 더)")

    def restore(self):
        signal.signal(signal.SIGINT, self._prev)


def _home_flange_pose(cfg):
    """dry-run용 스캔 자세 플랜지 pose — 홈 관절각의 xArm7 모델 FK (시각화·선정 근사)."""
    from .robot_model import XArm7Model

    q = np.radians(np.asarray(cfg["robot"]["home_joints_deg"], dtype=np.float64))
    return XArm7Model().flange_pose(q), q


def _warmup_detector(detector, stream, cfg, roi, *, T_base_cam=None):
    runs = int(get(cfg, 'detector.warmup_runs', 1))
    needs_pose = getattr(detector, 'requires_camera_pose', False) is True
    rgb, depth, K = stream.snapshot(fresh=True) if needs_pose else stream.snapshot()
    if runs > 0:
        console.row('워밍업', f'{runs}회 · 결과 미사용')
        if get(cfg, 'postprocess.roi_depth_mask', True):
            depth = mask_depth_to_roi(depth, roi)
        for _ in range(runs):
            infer_grasps(detector, rgb, depth, K, T_base_cam=T_base_cam)
            stream.raise_if_failed()


def run(cfg, auto=True, dry_run=False, controller=None):
    # Both CLI and GUI own the same devices. Inference also owns the camera.
    from .experiment_runner import EquipmentLease
    with EquipmentLease(), console.output_mode(bool(get(cfg, "output.verbose", False))):
        return _run(cfg, auto=auto, dry_run=dry_run, controller=controller)


def _run(cfg, auto=True, dry_run=False, controller=None):
    """데모 루프 실행. 반환: stats dict."""
    from pathlib import Path
    from .drop_target import height_offset_mm, resolve_drop_height

    release_height_offset = height_offset_mm(cfg)
    cartesian_transfer = cartesian_transfer_radius(cfg.get('drop', {})) > 0
    if cartesian_transfer and get(cfg, 'payload_check.enabled', False):
        raise ValueError('Cartesian 이송은 기존 릴리즈 관절 자세의 payload_check와 함께 사용할 수 없습니다')

    roi = require(cfg, "scan_roi_px", "scripts/set_roi.py 로 스캔 영역을 지정하세요")
    if not dry_run:
        require(cfg, "drop.joints_deg", "scripts/teach_drop.py 로 릴리즈 자세를 티칭하세요")
    out_cfg = cfg.get("output") or {}
    save_cycles = bool(out_cfg.get("save_cycles", False))
    execution_collision = bool(get(cfg, 'execution_collision.enabled', False))
    if execution_collision:
        FingerGeometry.from_config(cfg)
        radius = float(cfg['robot'].get('pregrasp_blend_radius_mm', 5))
        if not np.isfinite(radius) or radius < 0:
            raise ValueError('robot.pregrasp_blend_radius_mm는 유한한 0 이상의 값이어야 합니다')
        # Report covers the nominal straight segment, not the rounded entry.
        # Enforced policies need the exact stop for their path model to apply.
        if radius != 0 and get(cfg, 'execution_collision.insertion_policy', 'reject') != 'report':
            raise ValueError('실물 핑거 직선 접근 검사는 robot.pregrasp_blend_radius_mm=0이 필요합니다')
    pilot_enabled = bool(get(cfg, "scale_pilot.enabled", False)) and not dry_run
    if pilot_enabled and not save_cycles:
        raise ValueError("저울 예비 실험은 output.save_cycles=true로 입력·설정을 보존해야 합니다")
    method = method_label(cfg)
    run_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{method}" + ("_dryrun" if dry_run else "")
    if pilot_enabled:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        run_name = datetime.now(ZoneInfo("Asia/Seoul")).strftime('%Y%m%d_%H%M%S_%f') + f'_{method}_scale'
    outdir = Path(out_cfg.get("dir", "outputs")) / run_name
    if controller is not None:
        controller.output(outdir)
    # Validate the threshold before initializing any robot or gripper hardware.
    pilot = DeliveryPilot(cfg["scale_pilot"], outdir) if pilot_enabled else None
    pilot_open = False
    overlap_measurements = pilot_enabled and (
        not pilot.required or (auto and get(cfg, "scale_pilot.overlap_measurements", False)))
    scale_worker = None
    scale_job = None
    scale_job_trial_id = None
    if save_cycles:
        outdir.mkdir(parents=True, exist_ok=True)

    T_flange_cam = load_hand_eye(cfg["calib"]["hand_eye"])
    live = bool(get(cfg, "live.enabled", False))
    grip_check = bool(get(cfg, "grip_check.enabled", True))
    console.section("FoundGrasp · 실행 준비")
    console.row("설정", cfg["_config_path"])
    console.row("모드", "DRY-RUN · 로봇 이동 없음" if dry_run else (
        "자동 실행" if auto else "접근 전 사용자 확인"))
    console.row("측정", "홈 이동 시작 → 릴리즈 조건 충족 · 초기화/워밍업 제외 · 첫 회는 홈에서 시작")
    console.row("영상 좌표", "K/D 왜곡 보정 · RGB/depth/ROI 동일 좌표" if get(cfg, 'calib.undistort', False)
                else "왜곡 보정 미적용")
    if not grip_check:
        console.row("판정", "파지 판정 미적용 · 닫힘 완료 후 이송 · 파지 실패 기반 재시도 없음")

    # 바닥 하강 제한 — dry-run은 실제 로봇 자세가 없어 미적용
    floor_map = None
    fl = cfg.get("floor_limit") or {}
    if fl.get("enabled", False) and not dry_run:
        floor_map = load_floor_surface(fl)
        console.row("하강 제한", f"{floor_map.description} · "
                    f"여유 {fl.get('clearance_m', 0.008) * 1000:.0f} mm")

    # 페이로드 확인 (옵션) — 판정 미적용 모드에선 기준값 미측정이 실행을 막지 않음
    payload = None
    if not dry_run:
        payload = load_payload_check(cfg, required=grip_check)
        if payload is not None:
            console.row("페이로드", f"임계 {payload.min_delta_nm:.3f} Nm "
                  f"({'방향 투영' if payload.ref_delta is not None else '크기'} 기준)"
                  + ("" if grip_check else " — 출력만"))

    robot = gripper = stream = detector = viz = None
    stop = StopRequest()
    if controller is not None:
        from .experiment_runner import ConsoleStop
        stop = ConsoleStop(stop, controller)
    stats = {"cycles": 0, "success": 0, "fail": 0, "empty": 0}
    takt = TaktStats()
    cycle_timing = None

    def finish_cycle(outcome, reason=None):
        if cycle_timing is None or cycle_timing.finished:
            return
        if controller is not None:
            controller.finish_timing(
                complete=outcome in ('success', 'fail') and cycle_timing.stage == "개방")
        seconds = cycle_timing.finish()
        completed = outcome == "success" and not dry_run
        if completed:
            takt.add(seconds)
        label = {"success": "이송 완료", "fail": "파지 판정에 따른 재시도", "replan": "경로 재선정",
                 "abort": "중단", "no_candidate": "후보 없음", "preview": "미리보기 완료"}[outcome]
        console.row("결과", label + (f" · {reason}" if reason else ""))
        cycle_timing.report(completed=completed, stats=takt)
        if viz is not None:
            status = {"success": "transfer complete", "fail": "grasp check retry",
                      "replan": "replanning", "abort": "aborted",
                      "no_candidate": "no candidate", "preview": "preview complete"}[outcome]
            viz.log_text(f"Cycle {stats['cycles']}: {status}; elapsed {seconds:.2f} s")
            if outcome == 'abort' and reason:
                codes = re.findall(r'\bC\d+\b|\b(?:state|error|code)=(?:\[[\d, ]+\]|-?\d+)', str(reason))
                detail = str(reason) if str(reason).isascii() else (
                    (', '.join(codes) + '; ' if codes else '')
                    + 'see terminal and saved run logs for details.')
                viz.log_text(f'Execution aborted: {detail}', level='ERROR')

    home_on_exit = False  # 제어된 종료(q·취소 등)에서만 True — 예외 시 모션 금지
    measurement_error = None
    cleanup_interrupt = None

    def report_user_cancellation(exc):
        # A stop request is not proof that an in-flight command stopped. Only
        # fresh read-only controller evidence removes the equipment-fault gate.
        if controller is not None:
            try:
                message = ('로봇 미연결 · 실행 중인 이동 없음' if robot is None else
                           _confirm_cancelled_motion_stopped(robot))
            except Exception as state_error:
                controller.problem('interrupted', f'{exc} · {state_error}')
            else:
                if controller.reason is None:
                    controller.reason = 'user_stop'
                controller.phase('stopping', f'{exc} · {message}')

    def check_weighing():
        # Main-thread guard, only used at stationary measurement barriers.
        stream.raise_if_failed()
        if stop.requested or stream.quit_requested:
            raise ScaleMeasurementCancelled("측정 중 사용자 정지 요청")
        _require_stopped(robot)

    def report_delivery(measured):
        if controller is not None:
            controller.delivery(measured)
        delta = measured['delta_g']
        label = {True: '도착 감지', False: '증가 감지 안 됨', None: '판정 보류'}[
            measured['delivery_detected']]
        cycle = measured['metadata'].get('cycle', '?')
        console.row("도착 판정", f"사이클 {cycle} · " + label
                    + ('' if delta is None else f' · Δ{delta:+.3f} g'))
        console.row("도착 누적", pilot.summary_text())
        if measured['delivery_detected'] is None and pilot.required:
            raise _DeliveryReviewRequired(
                f"도착 판정 보류: {measured['reason']} — 도착 여부를 확인해 주세요")

    def collect_scale_job(check=None):
        nonlocal scale_job, scale_job_trial_id
        if scale_worker is None or not scale_worker.pending:
            return
        if not pilot.required:
            scale_worker.skip_unfinished()
        job = scale_job
        trial_id = scale_job_trial_id
        previous_stage = None
        if job == 'post' and cycle_timing is not None and not cycle_timing.finished:
            previous_stage = cycle_timing.stage
            cycle_timing.mark('이전 도착 판정 대기')
        started = time.monotonic()
        try:
            measured = scale_worker.wait(check=check)
        finally:
            waited = time.monotonic() - started
            if previous_stage is not None:
                cycle_timing.mark(previous_stage)
            if controller is not None and trial_id is not None:
                label = '저울 사전 잔여 대기' if job == 'baseline' else '저울 사후 잔여 대기'
                controller.timing_detail(label, waited, trial_id=trial_id)
            if not scale_worker.pending:
                scale_job = None
                scale_job_trial_id = None
        if cycle_timing is not None and not cycle_timing.finished:
            phase = '사전' if job == 'baseline' else '이전 사후'
            cycle_timing.notes.append(f"저울 {phase} 잔여 대기 {waited:.2f}s (병행 측정)")
        if job == 'post':
            report_delivery(measured)
        elif controller is not None:
            controller.baseline(measured)
        return measured

    try:
        if pilot is not None:
            if controller is not None:
                controller.equipment('scale', 'connecting', '저울 연결 중')
            pilot.__enter__()
            pilot_open = True
            if controller is not None:
                controller.equipment('scale', 'unused' if pilot.unavailable_reason else 'ready',
                                     pilot.unavailable_reason or 'USB 저울 연결됨 · 시도별 새 기준 무게 측정')
            if not pilot.required:
                console.row('저울 정책', '관찰 전용 · 미연결/미측정/도착 미감지여도 계속 실행')
                if pilot.unavailable_reason:
                    console.row('저울 미사용', pilot.unavailable_reason)
            if overlap_measurements:
                scale_worker = ScaleMeasurementWorker(pilot)
                console.row("저울 병행", "사후 측정 + 다음 추론 / 사전 측정 + 접근 · "
                            + ('닫힘 전 완료 확인' if pilot.required else '늦은 측정은 건너뜀'))
            console.row("저울", "한 개 이상 도착 감지 · 무게 기반 예비 판정 · 물체 개수는 별도 확인")
            if pilot.auto_zero_under_zero:
                console.row('저울 영점', '새 기준 측정의 지속 음수에서만 1회 요청 · 이송 후 측정에는 미적용')
            console.row("저울 기록", str(outdir / 'delivery_events.jsonl'))
        viz = RerunViz(cfg, run_name, out_dir=Path(out_cfg.get("dir", "outputs")))
        console.row("연결", "카메라 / 검출기" + ("" if dry_run else " / 로봇 / 그리퍼"))
        if controller is not None:
            controller.equipment('camera', 'connecting', '카메라 시작 중')
        stream = CameraStream(cfg, live=live)
        stream.start()
        if controller is not None:
            controller.equipment('camera', 'ready', '카메라 스트림 연결됨')
            controller.equipment('detector', 'connecting', '검출 모델 로딩 중')
        console.row("모델", "로딩 중…")
        with console.model_output(outdir / "model_init.log"):
            detector = build_detector(cfg)
        console.row("검출기", detector.describe())
        if controller is not None:
            controller.equipment('detector', 'ready', detector.describe())
        if save_cycles:
            write_manifest(cfg, outdir / 'manifest.json', detector=detector)
        console.row("모델 로그", str(outdir / "model_init.log"))
        viz.log_text(f"Method: {detector.describe()}  Config: {cfg['_config_path']}")
        needs_pose = getattr(detector, 'requires_camera_pose', False) is True
        if not needs_pose:
            _warmup_detector(detector, stream, cfg, roi)
        elif dry_run:
            console.row('GFLA 좌표', '작업대=로봇 베이스 · DRY-RUN 홈 자세 가정')
            warm_flange, _ = _home_flange_pose(cfg)
            _warmup_detector(detector, stream, cfg, roi, T_base_cam=warm_flange @ T_flange_cam)
        stream.raise_if_failed()
        if not dry_run:
            from .gripper import GripperCtl
            if controller is not None and controller.should_stop:
                return stats
            if controller is not None:
                controller.equipment('robot', 'connecting', '로봇 연결 중')
            robot = connect_robot(cfg)
            if controller is not None:
                controller.equipment('robot', 'ready', '로봇 연결됨')
                controller.phase('homing', '홈 복귀 및 그리퍼 준비')
            console.row("초기화", "홈 복귀 → 그리퍼 초기화·방향 점검")
            stream.raise_if_failed()
            if (stream.quit_requested or stop.requested
                    or (controller is not None and controller.should_stop)):
                return stats
            go_home(robot, cfg)  # Blocking: fingers stay untouched until home completes.
            stream.raise_if_failed()
            if (stream.quit_requested or stop.requested
                    or (controller is not None and controller.should_stop)):
                return stats
            if release_height_offset or cartesian_transfer:
                cfg = resolve_drop_height(robot, cfg)
                resolved_drop = cfg['drop']['height_resolution']
                console.row('릴리즈 높이',
                            f"{resolved_drop['reference_tcp_mm_rad'][2]:.1f} → "
                            f"{resolved_drop['target_tcp_mm_rad'][2]:.1f} mm · "
                            'base Z 변경 · XY/자세 유지 · 이송 경로는 별도 사전 검사')
                if save_cycles:
                    write_manifest(cfg, outdir / 'manifest.json', detector=detector)
            if needs_pose:
                console.row('GFLA 좌표', '작업대=로봇 베이스 · 실측 홈 자세 + hand-eye')
                warm_flange, _ = robot.get_flange_pose()
                _warmup_detector(detector, stream, cfg, roi, T_base_cam=warm_flange @ T_flange_cam)
                if (stream.quit_requested or stop.requested
                        or (controller is not None and controller.should_stop)):
                    return stats
            gripper = GripperCtl(cfg)
            if controller is not None:
                controller.equipment('gripper', 'connecting', '그리퍼 초기화 및 방향 점검 중')
            gripper.connect()
            if controller is not None:
                controller.equipment('gripper', 'ready', '그리퍼 연결 및 초기화 완료')
            viz.start_robot_stream(robot, gripper=gripper)
            viz.start_live_cloud_stream(stream, robot, T_flange_cam)

        inference_retry = 0
        max_inference_retries = int(cfg["retry"].get("max_inference_retries", 3))
        if max_inference_retries < 0:
            raise ValueError("retry.max_inference_retries는 0 이상이어야 합니다")
        failed_pts = []  # 직전 실패 그립 지점 (base) — 성공/대기 시 초기화
        fail_streak = 0
        scan_pose_ready = True  # Initial home, or a checked reverse approach, already completed.
        post_home_completed_at = None  # Only the preceding pilot's post-measurement home.
        unsafe_stop = False  # 이동 실패 abort — 자동 홈 복귀 금지(2차 충돌 위험)
        while not (stream.quit_requested or stop.requested):
            if controller is not None:
                # Once/limits/graceful stop drain the last result without
                # canceling it. Continuous runs still overlap vision with it.
                if scale_job == 'post' and controller.drain_before_next_scan:
                    collect_scale_job(check=check_weighing)
                if controller.should_stop:
                    break
            stream.raise_if_failed()
            if scale_worker is not None:
                scale_worker.poll_error()
            if inference_retry == 0:
                stats["cycles"] += 1
                n = stats["cycles"]
                scan_label = "DRY-RUN · 홈 자세 가정" if dry_run else "홈 → 파지 → 릴리즈"
                console.section(f"CYCLE {n:03d}  |  {scan_label}")
                cycle_timing = CycleTiming(
                    on_mark=controller.timing_mark if controller is not None else None,
                    on_detail=controller.timing_detail if controller is not None else None)
                viz.set_cycle(n)
                viz.log_stage("Homing" if not dry_run else "Home pose preview")
                stream.set_status(f"CYCLE {n}: HOMING")
                if robot is not None:
                    # Planning-only retries and checked reverse approaches leave
                    # the arm at the scan pose; do not send a redundant home move.
                    if not scan_pose_ready:
                        go_home(robot, cfg)
                        post_home_completed_at = None
                    scan_pose_ready = True
                    T_base_flange, _ = robot.get_flange_pose()
                    robot.R_home_tcp = (T_base_flange @ robot.T_flange_tcp)[:3, :3].copy()
                else:
                    T_base_flange, q_home = _home_flange_pose(cfg)
                    viz.log_robot(q_home)
                T_base_cam = T_base_flange @ T_flange_cam

            if controller is not None:
                controller.begin({'cycle': n, 'inference_retry': inference_retry})
            if robot is not None:
                begin_motion_evidence(robot, f'cycle{n:03d}_attempt{inference_retry:02d}')
            cycle_timing.mark("캡처·안정화")
            if controller is not None:
                controller.phase('capture', 'RGB-D 캡처 및 안정화')
            viz.log_stage("Scanning")
            stream.set_status(f"CYCLE {n}: SCANNING")
            stream.set_marks([])
            if inference_retry == 0:
                # The camera keeps filtering while the stationary pilot weighs.
                # Count that elapsed time toward settling, once, without reusing
                # any weight reading or changing startup/replanning waits.
                settle_s = .5
                if post_home_completed_at is not None:
                    settle_s = max(0., settle_s - (time.monotonic() - post_home_completed_at))
                post_home_completed_at = None
                if settle_s > 0:
                    time.sleep(settle_s)
            # Require a frame published after settling, rather than the cached
            # frame from just before the wait ended. The stream keeps filtering.
            rgb, depth_m, K = stream.snapshot(fresh=True)
            if controller is not None:
                controller.phase('inference', '추론 및 파지 후보 선정')

            # 입력: ROI 밖 depth 무효화(0) — 전 방법 동일. 전체 프레임 추론 시 후보가
            # ROI 밖(릴리즈 박스 더미)에 몰려 ROI 내 후보가 0개가 되는 것을 방지.
            # 무효 depth의 정규화/점군 변환은 각 어댑터가 처리한다.
            # 공유 충돌 검사는 ROI 밖 장애물도 포함한 원래 depth를 사용한다.
            cycle_timing.mark("추론·시각화")
            viz.log_stage("Detecting / selecting")
            detection = detect_frame(
                detector, rgb, depth_m, K, cfg, roi, T_base_cam=T_base_cam,
                camera_pose_source=('configured_home_fk_assumption' if dry_run else
                                    'measured_robot_and_hand_eye'))
            gg_roi, counts = detection.grasps, detection.counts
            detect_ms, post_ms = detection.detect_ms, detection.post_ms
            input_prefix = outdir / f'cycle{n:03d}_attempt{inference_retry:02d}'
            if controller is not None:
                controller.annotate(input_prefix=str(input_prefix),
                                    inference_ms=float(detect_ms), postprocess_ms=float(post_ms))
            if save_cycles:
                save_detection(input_prefix, rgb, depth_m, K, detection,
                               rectified=bool(get(cfg, 'calib.undistort', False)))
            extra = getattr(detector, "last_refiner_ms", None)
            model_time = (f"추론 {detect_ms:.0f} ms" if detection.inference_ms is None else
                          f"워커 {detection.inference_ms:.0f} ms · 통신 포함 {detect_ms:.0f} ms")
            console.row("검출", f"{detect_ms + post_ms:.0f} ms  |  {model_time}"
                        + (f" (refiner {extra:.0f} ms 포함)" if extra is not None else "")
                        + f" · 후처리 {post_ms:.0f} ms")
            candidates = (f"{counts['detected']} → score {counts.get('score_ok', counts['detected'])}"
                          f" → 폭 {counts['width_ok']}")
            if not uses_standalone_foundgrasp(cfg) and get(cfg, "postprocess.collision.enabled", True):
                candidates += f" → 충돌 {counts['collision_free']}"
            candidates += f" → ROI {counts['roi']}"
            width_limit = get(cfg, "postprocess.max_open_m")
            if width_limit is not None:
                candidates += f"  |  폭 한계 {width_limit * 1000:g} mm"
            console.row("후보", candidates)
            viz.log_scan(rgb, depth_m, K, T_base_cam, roi)
            viz.log_candidates(gg_roi, K, counts, detect_ms)
            viz.log_text(f"Cycle {n}: detection {detect_ms:.0f} ms + "
                         f"postprocess {post_ms:.0f} ms; candidates {counts}")
            if stop.requested or stream.quit_requested:
                break

            if len(gg_roi) == 0:
                if pilot is not None:
                    collect_scale_job(check=check_weighing)
                    metadata = {'cycle': n, 'input_prefix': input_prefix.name}
                    if controller is not None:
                        metadata = controller.metadata(metadata)
                    result = pilot.nonexecuted(metadata, 'no_detection_candidate')
                    if controller is not None:
                        controller.delivery(result)
                elif controller is not None:
                    controller.complete('nocandidate', 'no_detection_candidate')
                if controller is not None and controller.should_stop:
                    finish_cycle('no_candidate', '후보 없음')
                    break
                if inference_retry < max_inference_retries:
                    inference_retry += 1
                    console.row("재추론", f"{inference_retry}/{max_inference_retries} · ROI 후보 없음 · 새 프레임")
                    continue
                finish_cycle("no_candidate", f"추론 {max_inference_retries + 1}회 소진")
                inference_retry = 0
                stream.set_status("NO CANDIDATE - waiting user")
                if not wait_to_rescan(stream, stop, cfg, auto and not dry_run,
                                      "재추론 한도 도달 — 장면 확인 후 재개하세요."):
                    break
                failed_pts = []  # A later scene must not inherit an exhausted blacklist.
                continue

            pool = exclude_near(gg_roi, T_base_cam,
                                failed_pts, cfg["retry"]["exclude_radius_m"])
            cycle_timing.mark("파지 선정·경로 계획")
            mark_motion_evidence(robot, 'phase', name='Preparing pick')
            execution_scene = (ExecutionScene.from_frame(depth_m, K, T_base_cam, cfg)
                               if execution_collision else None)
            if controller is not None:
                controller.phase('planning', '파지 자세 및 실행 경로 확인')
            candidate_prepare = None
            if robot is not None and auto:
                def planning_guard():
                    stream.raise_if_failed()
                    if scale_worker is not None:
                        scale_worker.poll_error()
                    if stop.requested or stream.quit_requested:
                        raise _PlanningStopped("사용자 정지 요청 — 경로 계획 중단")

                def candidate_prepare(cand):
                    planning_guard()
                    if floor_map is not None:
                        cand, _ = clamp_to_floor(cand, pool[cand.index], floor_map, cfg)
                        if cand is None:
                            raise PlanRejected("바닥 여유를 확보할 수 없는 파지")
                    cand.pick_plan = prepare_pick(
                        robot, cand, cfg, check=planning_guard,
                        escape_check=(None if execution_scene is None else lambda route:
                                      inspect_axis_extension(execution_scene, route, cand.open_width_m)),
                        j7_limits=candidate_j7_limits(cfg["selection"]))
                    cand.j7_range_deg = cand.pick_plan.j7_range_deg
                    return cand
            # 선정 + (옵션) 하강 제한: 삽입 축소로 해결되면 채택, 하한까지
            # 줄여도 박스 여유가 부족하면 후보를 제외하고 재선정
            s = g_sel = None
            for _ in range(10):
                preparation = {} if candidate_prepare is None else {"candidate_prepare": candidate_prepare}
                if execution_scene is not None:
                    preparation['geometry_prepare'] = execution_scene.prepare
                if floor_map is not None:
                    preparation["floor_map"] = floor_map
                if candidate_prepare is not None:
                    planning_guard()
                    _require_stopped(robot)
                report = select_grasp(pool, T_base_cam, cfg, robot=robot, **preparation)
                if execution_scene is not None:
                    checked = report.selected
                    Path(str(input_prefix) + '_execution_geometry.json').write_text(json.dumps({
                        'scope': 'observed_fingers_straight_pre_to_grasp',
                        'rejected': report.rejected,
                        'selected': None if checked is None else {
                            'index': checked.index, 'T_base_tcp_grasp': checked.T_tcp_grasp.tolist(),
                            'T_base_tcp_pre': checked.T_tcp_pre.tolist(),
                            'check': checked.execution_geometry},
                    }, ensure_ascii=False, indent=2) + '\n')
                if candidate_prepare is not None:
                    planning_guard()
                    _require_stopped(robot)
                if report.selected is None:
                    break
                cand = report.selected
                if floor_map is None or candidate_prepare is not None:
                    s, g_sel = cand, pool[cand.index]
                    break
                adj, d_back = clamp_to_floor(cand, pool[cand.index],
                                             floor_map, cfg)
                if adj is not None:
                    s, g_sel = adj, pool[cand.index]
                    break
                print(f"  하강 제한: #{cand.index} 탈락 — 필요 후퇴 "
                      f"{d_back * 1000:.0f}mm가 삽입 여유 초과, 재선정")
                pool = exclude_near(pool, T_base_cam, [cand.p_base], 0.005)
            if s is None:
                if pilot is not None:
                    collect_scale_job(check=check_weighing)
                    metadata = {'cycle': n, 'input_prefix': input_prefix.name,
                                'planning_rejections': report.summary()}
                    if controller is not None:
                        metadata = controller.metadata(metadata)
                    result = pilot.nonexecuted(metadata, 'no_feasible_plan')
                    if controller is not None:
                        controller.delivery(result)
                elif controller is not None:
                    controller.complete('planning_failed', 'no_feasible_plan')
                if controller is not None and controller.should_stop:
                    finish_cycle('no_candidate', '실행 가능한 자세 없음')
                    break
                console.row("선정", f"실행 가능한 그립 없음 · 탈락 {len(report.rejected)}건")
                console.detail(report.summary())
                viz.log_text(f"No executable grasp ({len(report.rejected)} candidates rejected)", level="WARN")
                if inference_retry < max_inference_retries:
                    inference_retry += 1
                    console.row("재추론", f"{inference_retry}/{max_inference_retries} · 선정 실패 · 새 프레임")
                    continue
                inference_retry = 0
                finish_cycle("no_candidate", "재추론 한도 도달 · 실행 가능한 자세 없음")
                if not wait_to_rescan(stream, stop, cfg, auto and not dry_run,
                                      "재추론 한도 도달 — 실행 가능한 자세가 없습니다."):
                    break
                failed_pts = []
                continue

            inference_retry = 0
            stream.raise_if_failed()
            if (auto and not dry_run and
                    get(cfg, 'gripper.pre_open_during_reporting', False)):
                # Selection (including native route checks) is final. The arm
                # remains at the scan pose while image/journal work overlaps
                # finger movement. Arrival is still verified in approach_blended.
                planning_guard()
                s.pick_plan.check_start(robot)
                gripper.begin_pre_open(s.open_width_m, check=planning_guard)
            g_one = pool[s.index:s.index + 1]
            # The score-ordered prefix failed selection. Keep the chosen grasp
            # first and the remaining postprocess-filtered alternatives behind it.
            # These alternatives have not all undergone robot path checks.
            display_grasps = pool[s.index:]
            segs = gripper_segments_px(g_sel, K)
            uv = project_px([np.asarray(g_sel.translation)], K)[0]
            stream.set_marks([{
                "segments_px": segs, "color": (255, 215, 65),
                "label": f"TOP 1 {s.score:.2f}",
                "anchor": uv if np.isfinite(uv).all() else None,
            }])
            if save_cycles:
                vis = np.ascontiguousarray(rgb[:, :, ::-1]).copy()
                draw_overlay(vis, roi)
                draw_score_grippers(vis, display_grasps, K,
                                    max_n=int(get(cfg, "rerun.max_candidates", 50)))
                cv2.imwrite(str(outdir / f"cycle{n:03d}_grasps.jpg"), vis)
            stream.set_status(f"CYCLE {n}: GRASP score={s.score:.2f} "
                              f"w={s.width_m * 1000:.0f}mm")
            msg = (f"Selected: rank {s.index + 1}/{len(pool)}, score {s.score:.6g}, "
                   f"width {s.width_m * 1000:.0f} mm -> opening {s.open_width_m * 1000:.0f} mm, "
                   f"tilt {s.tilt_deg:.0f} deg, detection point {np.round(s.p_base * 1000, 1).tolist()} mm")
            console.row("선정", f"#{s.index + 1}/{len(pool)} · score {s.score:.6g} · "
                        f"폭 {s.width_m * 1000:.0f} → 개방 {s.open_width_m * 1000:.0f} mm · "
                        f"기울기 {s.tilt_deg:.0f}°")
            if getattr(s, "pick_plan", None) is not None:
                route = s.pick_plan.transfer_route
                console.row("전체 경로", f"{route.name} · 이송 시작 Z {route.upper[2, 3] * 1000:.0f} mm · "
                            "접근→복귀→이송 검사 통과")
            geometry = getattr(s, 'execution_geometry', None)
            if geometry is not None:
                if geometry.get('enforced', True):
                    console.row('실물 접근', f"핑거 직선 경로 검사 · 여유 {geometry['clearance_m']*1000:g}mm · "
                                f"간섭 회피 후퇴 {geometry['backoff_m']*1000:.1f}mm")
                else:
                    console.row('점군 진단', f"핑거 겹침 {geometry['occupied_voxels']} voxel · "
                                '진단 전용: 이 결과로 후보 기각·목표 후퇴를 하지 않음')
                    prepared = getattr(s, 'pick_plan', None)
                    entry_radius = (prepared.approach_commands[0].radius if prepared is not None
                                    else geometry.get('configured_pregrasp_blend_radius_mm', 0))
                    if entry_radius > 0:
                        console.row('진단 범위', '직선 pre→grasp만 계산 · pre-grasp 연결 곡선은 미검사')
            predicted = getattr(s, "j7_range_deg", None)
            if predicted is not None:
                lo, hi = cfg["selection"].get("j7_limit_deg", [-89., 90.])
                reserve = min(predicted[0] - lo, hi - predicted[1])
                console.row("손목 예측", f"선정 IK: J7 {predicted[0]:.1f}~{predicted[1]:.1f}° · "
                            f"예상 여유 {reserve:.1f}° · 파지점 실측 재검사")
            console.row("검출점", "  ".join(f"{axis} {value * 1000:.1f}" for axis, value in
                                       zip("XYZ", s.p_base)) + " mm")
            tcp_target = s.T_tcp_grasp[:3, 3]
            insertion_mm = np.linalg.norm(tcp_target - s.p_base) * 1000
            console.row("TCP 목표", "  ".join(f"{axis} {value * 1000:.1f}" for axis, value in
                                             zip("XYZ", tcp_target))
                        + f" mm · 검출점에서 삽입 {insertion_mm:.1f} mm")
            reference_mm = float(s.reference_insertion_m or 0.) * 1000
            extra_mm = float(cfg.get('selection', {}).get('approach_extra_m', 0.)) * 1000
            console.row('삽입 구성', f'검출 depth 적용 {reference_mm:.1f} + 추가 {extra_mm:.1f}'
                        f' → 실행 {insertion_mm:.1f} mm · 검출 depth 보존')
            if floor_map is not None:
                nominal_mm = float(cfg["selection"].get("approach_extra_m", 0.0)) * 1000
                if cfg["selection"].get("use_grasp_depth", True):
                    nominal_mm += float(g_sel.depth) * 1000
                back_mm = max(0.0, nominal_mm - insertion_mm)
                if geometry is not None:
                    back_mm = max(0., back_mm - geometry['backoff_m']*1000)
                console.row("하강 제한", f"{floor_map.description} · "
                            f"삽입 {back_mm:.1f} mm 축소 · "
                            f"팁 여유 {fl.get('clearance_m', 0.008) * 1000:.0f} mm")
            viz.log_selected(display_grasps, s, K)
            viz.log_text(msg)
            if controller is not None:
                controller.annotate(T_base_tcp_grasp=s.T_tcp_grasp.tolist(),
                                    width_m=float(s.width_m), open_width_m=float(s.open_width_m),
                                    execution_geometry=geometry,
                                    predicted_depth_m=float(g_sel.depth),
                                    executed_insertion_m=float(np.dot(
                                        s.T_tcp_grasp[:3, 3] - s.p_base, s.T_tcp_grasp[:3, 2])))

            if dry_run:
                finish_cycle("preview")
                viz.log_stage("Preview / waiting")
                if controller is not None:
                    controller.complete('inference', 'preview_complete')
                    break
                if not wait_user(stream, "[dry-run] 선정 완료."):
                    break
                continue

            if pilot is not None:
                # A previous post reading must finish before starting another
                # baseline; the one scale stream and journal stay sequential.
                collect_scale_job(check=check_weighing)
                if controller is not None and controller.should_stop:
                    controller.complete('nonexecuted', 'stopped_before_execution')
                    break
                check_weighing()
                cycle_timing.mark("저울 사전 시작" if scale_worker else "저울 사전 측정")
                console.row("저울", "사전 무게 측정 · 접근과 병행" if scale_worker else
                            "파지 전 안정 무게 측정 중")
                measurement_metadata = {
                    'cycle': n, 'method': method, 'input_prefix': input_prefix.name,
                    'grasp_camera': np.asarray(g_sel.grasp_array).tolist(),
                    'T_base_tcp_grasp': s.T_tcp_grasp.tolist(),
                    'width_m': float(s.width_m), 'open_width_m': float(s.open_width_m),
                    'predicted_depth_m': float(g_sel.depth),
                    'executed_insertion_m': float(np.dot(
                        s.T_tcp_grasp[:3, 3] - s.p_base, s.T_tcp_grasp[:3, 2])),
                    'detect_ms': float(detect_ms), 'post_ms': float(post_ms),
                    'execution_geometry': getattr(s, 'execution_geometry', None),
                }
                if controller is not None:
                    measurement_metadata = controller.metadata(measurement_metadata)
                    controller.phase('baseline', '사전 기준 무게 측정')
                if scale_worker is None:
                    baseline = pilot.begin(measurement_metadata, check=check_weighing)
                    if controller is not None:
                        controller.baseline(baseline)
                else:
                    scale_job = 'baseline'
                    scale_job_trial_id = controller.current_id if controller is not None else None
                    scale_worker.submit_begin(measurement_metadata)

            cycle_timing.mark("모션 준비")
            console.row("실행", "접근·폭 조절 → 닫힘 → 복귀·상승 → 이송 → 개방")
            scan_pose_ready = False
            observation = {} if pilot is None else {'on_close_command': pilot.close_event}
            if controller is not None:
                def notify_close(event, acknowledged=None):
                    if pilot is not None:
                        pilot.close_event(event, acknowledged)
                    controller.close_event(event, acknowledged)
                observation.update(on_close_command=notify_close, on_phase=controller.phase,
                                   on_motion=controller.annotate)
            # Collect in memory while moving; persist once execution unwinds,
            # including faults/camera exceptions and direct CLI without a runner.
            motion_record = {}

            def record_motion(**values):
                motion_record.update(values)
                if controller is not None:
                    controller.annotate(**values)

            observation['on_motion'] = record_motion
            if scale_worker is not None:
                observation.update(before_close=collect_scale_job,
                                   check_observation=scale_worker.poll_error)
            planning_failure = {}
            try:
                outcome, reason = pick_and_place(robot, gripper, s, cfg, auto,
                                                 payload=payload,
                                                 grip_check=grip_check, stream=stream, viz=viz,
                                                 stop=stop, timing=cycle_timing,
                                                 escape_scene=execution_scene,
                                                 planning_failure=planning_failure, **observation)
                motion_record.update(outcome=outcome, reason=reason)
            except BaseException as exc:
                motion_record.update(outcome='exception', reason=str(exc))
                raise
            finally:
                mark_motion_evidence(robot, 'execution_end',
                                     outcome=motion_record.get('outcome'), reason=motion_record.get('reason'))
                motion_record['controller_evidence'] = snapshot_motion_evidence(
                    robot, max_samples=256 if motion_record.get('outcome') == 'success' else None)
                if save_cycles:
                    motion_path = input_prefix.with_name(input_prefix.name + '_motion.json')
                    try:
                        motion_path.write_text(json.dumps(motion_record, ensure_ascii=False, indent=2),
                                               encoding='utf-8')
                    except OSError as exc:
                        print(f'경고: 실행 기록 저장 실패 ({motion_path}): {exc}')
            if get(cfg, 'gripper.pre_open_during_reporting', False):
                # A rejected first arm command may return before consuming the
                # width command. Cancel it before waiting for baseline cleanup.
                gripper.cancel_pre_open()
            if planning_failure:
                planning_failure.update(stage='transfer_planning',
                                        T_base_tcp_grasp=s.T_tcp_grasp.tolist(),
                                        T_base_tcp_pre=s.T_tcp_pre.tolist())
                if controller is not None:
                    controller.annotate(planning_failure=planning_failure)
                if save_cycles:
                    failure_path = input_prefix.with_name(input_prefix.name + '_planning_failure.json')
                    failure_path.write_text(json.dumps(planning_failure, ensure_ascii=False, indent=2),
                                            encoding='utf-8')
                    console.row('계획 실패 기록', str(failure_path))
            finish_cycle(outcome, reason)
            viz.log_outcome(g_one, s, outcome, reason)
            if outcome == "success":
                stats["success"] += 1  # Control completion, independent of weighing.
            elif outcome == "fail":
                stats["fail"] += 1
                if reason == "빈 손(페이로드)":
                    stats["empty"] += 1
            if pilot is not None:
                # A rejected approach never reaches before_close. Drain its
                # baseline before touching the same trial on the main thread.
                collect_scale_job()
                if outcome in ('abort', 'replan'):
                    # Faults must never trigger an extra motion just to weigh.
                    result = pilot.finish(outcome, reason, measure=False)
                    if controller is not None:
                        controller.delivery(result)
                elif stop.requested or stream.quit_requested:
                    result = pilot.finish(outcome, 'user_stop_before_post_measurement', measure=False)
                    if controller is not None:
                        controller.delivery(result)
                    raise ScaleMeasurementCancelled('도착 무게 측정 전 사용자 정지 요청')
                else:
                    # This is the normal next-cycle home move, brought forward
                    # so neither the robot nor a held object loads the scale.
                    check_weighing()
                    home_started = time.monotonic()
                    go_home(robot, cfg)
                    if controller is not None:
                        controller.timing_detail('놓은 뒤 홈 복귀', time.monotonic() - home_started)
                    scan_pose_ready = True
                    check_weighing()
                    post_home_completed_at = time.monotonic()
                    console.row("저울", "홈 복귀 후 도착 무게 측정 중")
                    if controller is not None:
                        controller.phase('weighing', '홈 복귀 후 도착 무게 판정')
                    if scale_worker is None:
                        measurement_started = time.monotonic()
                        try:
                            measured = pilot.finish(outcome, reason, check=check_weighing)
                        finally:
                            if controller is not None:
                                controller.timing_detail('저울 사후 측정',
                                                         time.monotonic() - measurement_started)
                        report_delivery(measured)
                    else:
                        scale_job = 'post'
                        scale_job_trial_id = controller.current_id if controller is not None else None
                        scale_worker.submit_finish(outcome, reason)
            if pilot is None and controller is not None:
                controller.without_scale(outcome, reason)
            if outcome == "abort":
                if reason == "사용자 취소":
                    raise _PlanningStopped(reason)
                if controller is not None:
                    controller.problem('execution_aborted',
                                       _abort_detail(robot, reason or '로봇 실행 중단'))
                if reason == "그리퍼 개방":  # 기존 개방 실패 종료 처리
                    print(f"[종료] {reason}")
                else:
                    unsafe_stop = True
                    print(f"[중단] {reason} — 로봇을 현재 위치에 정지합니다. "
                          "(비상: xArm Studio)")
                break
            if outcome == "success":
                failed_pts, fail_streak = [], 0
            elif outcome == "replan":
                # No close command was sent. Exclude this scene location until
                # success or an exhausted retry round; do not count a failed grip.
                scan_pose_ready = True
                failed_pts.append(s.p_base)
                console.row("재선정", "복귀 완료 · 해당 지점 제외 후 새 프레임에서 계속")
            else:
                fail_streak += 1
                failed_pts.append(s.p_base)
                if reason == "빈 손(페이로드)":
                    # 그리퍼는 닫혔지만 손에 질량이 없음 — 애초에 못 잡았거나
                    # 이송 중 놓친 경우. 후자면 물체 위치가 바뀌었을 수 있다.
                    print("  이송 후 빈 손 판정 — 파지 실패로 집계. "
                          "이송 중 낙하 여부를 확인하세요.")
                console.row("재시도", f"홈 복귀 후 재스캔 · 연속 {fail_streak}회")
                if fail_streak >= cfg["retry"]["max_fail_streak"]:
                    if controller is not None:
                        # The console uses delivery-based common limits. Do
                        # not leave a background worker waiting on terminal IO.
                        continue
                    if not wait_user(stream, "연속 파지 실패 — 장면 확인 후 재개하세요."):
                        break
                    failed_pts, fail_streak = [], 0
        if scale_worker is not None and scale_worker.pending:
            if stop.requested or stream.quit_requested:
                scale_worker.cancel()
            collect_scale_job(check=stream.raise_if_failed)
        stream.raise_if_failed()
        if controller is not None and stop.requested and not unsafe_stop:
            raise _PlanningStopped('사용자 정지 요청')
        home_on_exit = not unsafe_stop  # 루프의 정상 종료(break 포함)에서만 도달
    except _PlanningStopped as exc:
        measurement_error = exc
        report_user_cancellation(exc)
        finish_cycle("abort", str(exc))
        console.row("종료", str(exc))
    except CameraError as exc:
        measurement_error = exc
        if controller is not None:
            controller.problem('camera_error', str(exc))
        finish_cycle("abort", str(exc))
        print(f"\n[중단] {exc} — 추가 접근과 자동 홈 복귀를 수행하지 않습니다.")
        if viz is not None:
            viz.log_text(f"Stopped: camera error ({type(exc).__name__}); "
                         "see terminal and saved run logs for details.", level="ERROR")
    except ScaleMeasurementCancelled as exc:
        measurement_error = exc
        report_user_cancellation(exc)
        finish_cycle("abort", str(exc))
        console.row("측정 취소", str(exc))
    except _DeliveryReviewRequired as exc:
        measurement_error = exc
        finish_cycle("abort", str(exc))
        console.row("도착 확인", str(exc))
    except ScaleError as exc:
        measurement_error = exc
        if controller is not None:
            controller.problem('scale_error', str(exc))
        finish_cycle("abort", str(exc))
        console.row("저울 중단", str(exc))
        if viz is not None:
            viz.log_text(f"Stopped: scale error ({type(exc).__name__}); "
                         "see terminal and saved run logs for details.", level="ERROR")
    finally:
        primary_error = sys.exc_info()[1]
        cleanup_errors = []

        def cleanup_resource(label, action):
            # A failed viewer/model teardown must not leave camera workers or
            # hardware connections alive after the equipment lease is released.
            try:
                action()
            except BaseException as exc:
                cleanup_errors.append(exc)
                console.row("종료 오류", f"{label}: {exc}")

        try:
            if robot is not None and save_cycles:
                # Retain planning/approach failures that never reached the
                # per-execution finally. Snapshot copies the existing cache;
                # it does not query, reset, or move the controller.
                def save_last_motion_evidence():
                    try:
                        evidence = snapshot_motion_evidence(robot)
                        (outdir / 'last_controller_evidence.json').write_text(
                            json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
                    except Exception as exc:
                        console.row('진단 기록', f'마지막 제어기 기록 저장 실패: {exc}')
                cleanup_resource('제어기 진단 기록', save_last_motion_evidence)
            if gripper is not None and get(cfg, 'gripper.pre_open_during_reporting', False):
                # Cancel before waiting for a scale job or moving home. A width
                # command consumed by pre_open is already verified or stopped.
                cleanup_resource('그리퍼 폭 준비 취소', gripper.cancel_pre_open)
            if scale_worker is not None:
                # Stop/join before any device, file, or pilot cleanup. No SDK
                # calls occur in the scale thread, even while the arm moves.
                try:
                    scale_worker.close()
                except KeyboardInterrupt as exc:
                    # close() guarantees the operation has stopped before
                    # reraising; finish all other device cleanup as well.
                    cleanup_interrupt = exc
                    measurement_error = measurement_error or exc
                    home_on_exit = False
                try:
                    collect_scale_job()
                except BaseException as exc:
                    home_on_exit = False
                    measurement_error = measurement_error or exc
                    console.row("저울 측정 종료", str(exc))
                    if controller is not None and controller.fault is None:
                        if isinstance(exc, ScaleMeasurementCancelled):
                            report_user_cancellation(exc)
                        elif not isinstance(exc, _DeliveryReviewRequired):
                            code = ('scale_error' if isinstance(exc, ScaleError) else
                                    'camera_error' if isinstance(exc, CameraError) else
                                    type(exc).__name__)
                            controller.problem(code, str(exc))
            cleanup_resource("사이클 기록", lambda: finish_cycle("abort", "예외 또는 사용자 중단"))
            cleanup_resource("정지 신호 복원", stop.restore)
            if robot is not None and home_on_exit and (pilot is None or not scan_pose_ready):
                print("\n종료 — 홈 위치로 복귀합니다.")
                cleanup_resource("홈 복귀", lambda: go_home(robot, cfg))
            console.section("실행 종료")
            console.row("누적", f"사이클 {stats['cycles']} · 이송 완료 {stats['success']}"
                        + (f" · 파지 판정 재시도 {stats['fail']}" if grip_check else ""))
            console.row("택타임", takt.summary())
            if viz is not None:
                cleanup_resource("시각화 상태", lambda: viz.log_stage("Stopped"))
                cleanup_resource("시각화 기록", lambda: viz.log_text(f"Run finished: {stats['cycles']} cycles"))
                cleanup_resource("시각화 연결", viz.close)
            if detector is not None:
                cleanup_resource("검출기", detector.close)
            if stream is not None:
                cleanup_resource("카메라", stream.stop)
            if gripper is not None:
                cleanup_resource("그리퍼", gripper.disconnect)
            if robot is not None:
                cleanup_resource("로봇", robot.disconnect)
        finally:
            # Preserve a possibly executed trial even if another device's
            # cleanup fails. Never take more readings during exception cleanup.
            if pilot_open:
                error_info = sys.exc_info()
                if error_info[0] is None and measurement_error is not None:
                    error_info = (type(measurement_error), measurement_error,
                                  measurement_error.__traceback__)
                cleanup_resource("저울", lambda: pilot.__exit__(*error_info))
                stats['delivery'] = pilot.summary()
                console.row("저울 예비 결과", pilot.summary_text())
            if controller is not None:
                cleanup_resource("도착 기록 동기화", controller.sync_delivery_log)
        if cleanup_errors and primary_error is None:
            raise cleanup_errors[0]
    if cleanup_interrupt is not None:
        raise cleanup_interrupt
    return stats
