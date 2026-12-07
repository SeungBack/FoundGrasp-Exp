"""로봇 연결·기본 이동 헬퍼 (robot.XArm7 위의 얇은 계층)."""
from dataclasses import asdict
import time

import numpy as np

from .robot import XArm7
from .console import detail, row
from .motion_evidence import mark_motion_evidence, record_feedback_snapshot
from .motion_command import (MotionCancelled, MotionCheckError, approach_commands,
                             preflight_with_retiming, require_common_cartesian_limits)
from .se3 import inv_se3, pose_delta, se3_to_xarm_pose, xarm_pose_to_se3


def _confirm_time(cfg, key):
    """Require multiple stopped samples even when shortening endpoint dwell."""
    value = float(cfg.get(key, .2))
    if not np.isfinite(value) or not .04 <= value <= 1.0:
        raise RuntimeError(f"{key}는 0.04~1초 범위여야 합니다")
    return value


def approach_blended(robot, T_pre, T_grasp, cfg, check=None, prepare=None, metrics=None,
                     *, commands=None, j7_limits=None):
    """Queue prepared travel and final approach; monitor until grasp arrival.

    Different travel/contact profiles stop at pre-grasp in the controller.
    No host arrival wait is added there; gripper readiness still gates approach.
    Camera exceptions propagate after stopping the controller (including its
    queued approach). Controller failures return False, without clearing errors.
    """
    started = time.perf_counter()
    width_s = 0.
    metrics = {} if metrics is None else metrics
    metrics.clear()
    try:
        confirm_s = _confirm_time(cfg, "approach_confirm_s")
        if check:
            check()
        if commands is None:
            start, _ = robot.get_tcp_pose()
            commands = approach_commands(start, T_pre, T_grasp, cfg)
        commands = tuple(commands)
        if (len(commands) != 2 or any(command.kind != 'cartesian' for command in commands)
                or commands[-1].radius != -1):
            raise RuntimeError("접근은 두 Cartesian 명령과 최종 정확 정지가 필요합니다")
        require_common_cartesian_limits(commands)
        for command, target in zip(commands, (T_pre, T_grasp)):
            distance, angle = pose_delta(xarm_pose_to_se3(command.target), target)
            if distance > 1e-8 or angle > 1e-5:
                raise RuntimeError("준비된 접근 명령과 선정 목표가 다릅니다")
        for index, command in enumerate(commands):
            if check:
                check()
            submission = None
            if metrics is not None:
                submission = dict(index=index, command=asdict(command),
                                  sent_after_s=time.perf_counter() - started,
                                  return_code=None)
                metrics.setdefault('submitted_commands', []).append(submission)
            code = command.submit(robot.arm, only_check_type=0)
            if submission is not None:
                submission['return_code'] = int(code)
            if code != 0:
                raise RuntimeError(f"접근 명령 거부 (code={code})")
            if index == 0 and prepare is not None:
                # Controller travels to pre-grasp while the host adjusts width.
                # Never enqueue the final approach before width verification.
                width_started = time.perf_counter()
                if not prepare():
                    raise RuntimeError("pre-grasp 이동 중 그리퍼 폭 조절 실패")
                width_s = time.perf_counter() - width_started

        queued_at = time.perf_counter()
        deadline = time.monotonic() + float(cfg.get("approach_timeout_s", 60))
        settled_since = None
        while time.monotonic() < deadline:
            if check:
                check()
            code, state = robot.arm.get_state()
            err_code, errors = robot.arm.get_err_warn_code()
            queue_code, pending = robot.arm.get_cmdnum()
            if code or err_code or queue_code or errors[0] or state >= 3:
                if (err_code == 0 and isinstance(errors, (tuple, list))
                        and len(errors) == 2 and errors[0]):
                    capture_motion_fault(robot, '접근', metrics, target=T_grasp)
                raise RuntimeError(f"접근 중 로봇 오류/정지 (state={state}, error={errors})")
            if j7_limits is not None:
                joint_code, raw_joints = robot.arm.get_servo_angle(is_radian=False)
                try:
                    joints = np.asarray(raw_joints, dtype=float)
                except (TypeError, ValueError) as exc:
                    raise RuntimeError("접근 중 실제 관절 판독 오류") from exc
                if joint_code or joints.shape != (7,) or not np.isfinite(joints).all():
                    raise RuntimeError("접근 중 실제 관절 판독 오류")
                if not j7_limits[0] <= joints[6] <= j7_limits[1]:
                    raise RuntimeError(f"접근 중 실측 J7 {joints[6]:.2f}° 제한 초과")
            actual, _ = robot.get_tcp_pose()
            pos, rot = pose_delta(actual, T_grasp)
            # State 2 is stopped. State 0 can precede motion startup, so it
            # must never be interpreted as completion of queued commands.
            if state == 2 and pending == 0 and pos <= 0.002 and rot <= 1.0:
                if settled_since is None:
                    settled_since = time.monotonic()
                confirmed_s = time.monotonic() - settled_since
                if confirmed_s >= confirm_s:
                    if metrics is not None:
                        metrics.update(width_s=width_s,
                                       confirm_s=confirmed_s,
                                       before_queue_s=queued_at - started,
                                       after_queue_s=time.perf_counter() - queued_at)
                    return True
            else:
                settled_since = None
            time.sleep(0.02)
        raise RuntimeError("접근 완료 대기 시간 초과/목표 미도달")
    except RuntimeError as exc:
        if metrics is not None:
            metrics['failure_message'] = str(exc)
        from .camera import CameraError
        robot.stop_motion()
        if not isinstance(exc, (CameraError, MotionCancelled)):
            capture_motion_fault(robot, '접근', metrics, target=T_grasp, after_stop=True)
        # CameraError is a RuntimeError subclass: preserve camera handling.
        if isinstance(exc, (CameraError, MotionCancelled)):
            raise
        print(f"[robot] {exc}")
        return False
    except BaseException:
        robot.stop_motion()
        raise


def _rise_diagnostics(robot, target, stage="상승", record=None):
    """Best-effort read-only snapshot before our stop request obscures state."""
    for label, read in (
        ("제어기 조회 TCP mm/deg", lambda: robot.arm.get_position(is_radian=False)),
        ("제어기 기준 관절 deg", lambda: robot.arm.get_servo_angle(is_radian=False)),
    ):
        try:
            result = read()
            print(f"  {stage} 중단 {label}: {result}")
            if record is not None:
                # Preserve even malformed replies without making fault logging
                # fail JSON serialization or obscuring the original stop.
                record[label] = repr(result)
        except Exception as exc:
            print(f"  {stage} 중단 {label} 조회 실패: {exc}")
            if record is not None:
                record[label] = f'조회 실패: {exc}'
    pose = np.asarray(se3_to_xarm_pose(target))
    pose[3:] = np.degrees(pose[3:])
    print(f"  {stage} 목표 TCP mm/deg: {np.round(pose, 3).tolist()}")


def log_controller_fault(robot, errors, record=None):
    """Best-effort diagnostics for a latched fault, before stopping/resetting.

    Check-only rejections must not call this: the native detail may describe an
    older physical fault. Keep native servo IDs and unspecified tau units as-is.
    """
    if not errors or errors[0] not in (24, 31):
        return
    fault = errors[0]
    mark_motion_evidence(robot, 'controller_fault', error=int(fault), warning=int(errors[1]),
                         source='post_fault_controller_query')
    if record is not None:
        record.update(error=int(fault), warning=int(errors[1]))
    if fault == 31:
        print("  C31: 로봇 관절 전류 기반 충돌 감지 · 보호 정지")
    try:
        if fault == 24:
            code, info = robot.arm.get_c24_error_info(is_radian=False)
        else:
            code, info = robot.arm.get_c31_error_info()
        size = 2 if fault == 24 else 3
        if (code == 0 and len(info) >= size
                and np.isfinite(np.asarray(info[:size], dtype=float)).all()):
            if record is not None:
                record['native_fault_info'] = [float(value) for value in info[:size]]
                record['native_fields'] = (['servo_id', 'speed_deg_s'] if fault == 24 else
                                           ['servo_id', 'theoretical_tau', 'actual_tau'])
            # Preserve the native ID; do not guess whether it is zero-based.
            if fault == 24:
                print(f"  C24 상세: controller servo_id={info[0]}, "
                      f"속도={float(info[1]):.3f}°/s")
            else:
                print(f"  C31 상세: controller servo_id={info[0]}, "
                      f"theoretical_tau={float(info[1]):.3f}, "
                      f"actual_tau={float(info[2]):.3f} (SDK 원시값)")
        else:
            print(f"  C{fault} 상세 조회 실패: code={code}, info={info}")
            if record is not None:
                record['native_query_error'] = f'code={code}, info={info}'
    except Exception as exc:
        print(f"  C{fault} 상세 조회 실패: {exc}")
        if record is not None:
            record['native_query_error'] = str(exc)
    record_feedback_snapshot(robot, f'post_fault_C{fault}', record=record)


def capture_motion_fault(robot, stage, metrics, *, target=None, after_stop=False):
    """Snapshot a latched fault, or diagnose an unclassified failure after STOP.

    Does not infer contact force, active queued segment, or grasped-object mass.
    Normal motion incurs no extra controller queries through this helper.
    """
    if metrics is not None and metrics.get('fault_snapshot'):
        return
    snapshot = dict(stage=stage, after_stop_request=after_stop,
                    scope='post-fault query; stage is not the active segment',
                    position_source='Legacy TCP is get_position; legacy joints are controller '
                                    'reference angles. joint_feedback separately records encoder '
                                    'angles and their FK when available')
    if metrics is not None:
        metrics['fault_snapshot'] = snapshot
    for key, read in (
            ('state_reply', robot.arm.get_state),
            ('pending_reply', robot.arm.get_cmdnum),
            ('errors_reply', robot.arm.get_err_warn_code),
            ('tcp_mm_deg_reply', lambda: robot.arm.get_position(is_radian=False)),
            ('joints_deg_reply', lambda: robot.arm.get_servo_angle(is_radian=False))):
        try:
            reply = read()
            snapshot[key] = repr(reply)
            if key == 'errors_reply':
                code, errors = reply
                if (code == 0 and isinstance(errors, (list, tuple)) and len(errors) == 2
                        and all(type(value) is int for value in errors)):
                    snapshot.update(error=errors[0], warning=errors[1])
                    log_controller_fault(robot, errors, record=snapshot)
        except Exception as exc:
            snapshot[key] = f'조회 실패: {exc}'
    if target is not None:
        try:
            snapshot['target_tcp_mm_rad'] = list(se3_to_xarm_pose(target))
        except Exception as exc:
            snapshot['target_error'] = str(exc)


def _stopped_transfer_joints(robot, j7_limits, *, label="조인트 이송", metrics=None):
    """Require an idle, healthy measured start for the separate joint move."""
    state_code, state = robot.arm.get_state()
    queue_code, pending = robot.arm.get_cmdnum()
    error_code, errors = robot.arm.get_err_warn_code()
    if (state_code or queue_code or error_code or state != 2 or pending != 0
            or errors[0] or robot.arm.mode != 0):
        if error_code == 0 and isinstance(errors, (tuple, list)) and len(errors) == 2 and errors[0]:
            capture_motion_fault(robot, label, metrics)
        raise RuntimeError(f"{label} 시작 상태 변경 — 이송 미전송 "
                           f"(mode={robot.arm.mode}, state={state}, error={errors}, pending={pending})")
    joints = np.asarray(robot.get_joints_deg(), dtype=float)
    if joints.shape != (7,) or not np.isfinite(joints).all():
        raise RuntimeError(f"{label} 시작 관절 판독 오류 — 이송 미전송")
    if j7_limits is not None and not j7_limits[0] <= joints[6] <= j7_limits[1]:
        raise RuntimeError(f"{label} 시작 J7 {joints[6]:.2f}° 제한 초과 — 이송 미전송")
    return joints


def _prepare_joint_transfer(robot, command, j7_limits, check=None, metrics=None):
    """Finalize the unsent joint phase at its measured stationary start.

    The input carries the original configured ceilings for this unsent phase.
    Bounded native overspeed retiming may reduce it to 50% speed / 25% acceleration.
    The target and exact-stop radius stay fixed; no joint motion is sent here.
    """
    started = time.perf_counter()
    if metrics is not None:
        metrics['failure_stage'] = '조인트 이송 사전 검사'
    try:
        before = _stopped_transfer_joints(robot, j7_limits, metrics=metrics).copy()

        def check_start():
            actual = _stopped_transfer_joints(robot, j7_limits, metrics=metrics)
            if np.max(np.abs(actual - before)) > .5:
                raise RuntimeError("조인트 이송 사전 검사 중 시작 자세 변경 — 이송 미전송")

        try:
            checked, scale = preflight_with_retiming(
                robot.arm, (command,), check_start=check_start, check=check)
        except MotionCheckError as exc:
            raise RuntimeError(
                f"조인트 이송 사전 검사 실패: {exc}; "
                f"시작 관절={np.round(before, 2).tolist()}, "
                f"목표 관절={np.round(command.target, 2).tolist()}, "
                f"검사 기준 속도={command.speed:g}°/s, "
                f"가속도={command.acceleration:g}°/s²") from exc
        accepted = checked[0]
        if metrics is not None:
            metrics.pop('failure_stage', None)
            metrics.update(joint_speed_scale=scale,
                           joint_speed_deg_s=accepted.speed,
                           joint_acc_deg_s2=accepted.acceleration)
        if scale < 1:
            row('이송 계획', f"{accepted.speed:g}°/s · {accepted.acceleration:g}°/s² · "
                f"상승 후 실측 자세에서 재검사 통과 (설정 속도의 {scale:.0%})")
        return accepted, check_start
    finally:
        if metrics is not None:
            metrics['joint_preflight_s'] = time.perf_counter() - started


def wait_tcp_stopped(robot, target, timeout_s, check=None, confirm_s=.2, j7_limits=None,
                     *, stage="상승", successor="조인트 이송", metrics=None):
    """Require measured arrival and a healthy empty queue before a new phase."""
    confirm_s = _confirm_time({"confirm_s": confirm_s}, "confirm_s")
    deadline = time.monotonic() + timeout_s
    settled_since = None
    while time.monotonic() < deadline:
        if check:
            check()
        code, state = robot.arm.get_state()
        err_code, errors = robot.arm.get_err_warn_code()
        queue_code, pending = robot.arm.get_cmdnum()
        if code or err_code or queue_code or errors[0] or state >= 3:
            snapshot = {} if metrics is None else metrics.setdefault('fault_snapshot', {})
            snapshot.update(stage=stage, state=state, pending=pending,
                            read_codes=[code, err_code, queue_code],
                            scope='post-fault query; stage is the awaited endpoint, not the active segment')
            log_controller_fault(robot, errors, record=snapshot)
            _rise_diagnostics(robot, target, stage, record=snapshot)
            raise RuntimeError(f"{stage} 정지 확인 실패 — {successor} 미전송 "
                               f"(state={state}, error={errors[0]}, warn={errors[1]}, pending={pending})")
        joint_code, raw_joints = robot.arm.get_servo_angle(is_radian=False)
        try:
            joints = np.asarray(raw_joints, dtype=float)
        except (TypeError, ValueError) as exc:
            _rise_diagnostics(robot, target, stage)
            raise RuntimeError(f"{stage} 중 실제 관절 판독 오류 — {successor} 미전송") from exc
        if joint_code or joints.shape != (7,) or not np.isfinite(joints).all():
            _rise_diagnostics(robot, target, stage)
            raise RuntimeError(f"{stage} 중 실제 관절 판독 오류 — {successor} 미전송 "
                               f"(code={joint_code}, joints={raw_joints})")
        if j7_limits is not None and not j7_limits[0] <= joints[6] <= j7_limits[1]:
            _rise_diagnostics(robot, target, stage)
            raise RuntimeError(f"{stage} 중 실측 J7 {joints[6]:.2f}° 제한 "
                               f"[{j7_limits[0]:g}, {j7_limits[1]:g}]° 초과 — {successor} 미전송")
        actual, _ = robot.get_tcp_pose()
        distance, angle = pose_delta(actual, target)
        if state == 2 and pending == 0 and distance <= .002 and angle <= 1:
            if settled_since is None:
                settled_since = time.monotonic()
            confirmed_s = time.monotonic() - settled_since
            if confirmed_s >= confirm_s:
                return confirmed_s
        else:
            settled_since = None
        time.sleep(.02)
    _rise_diagnostics(robot, target, stage)
    raise RuntimeError(f"{stage} 정지/목표 도착 확인 시간 초과 — {successor} 미전송")


def _check_cartesian_connection(robot, j7_limits, metrics=None):
    """Read health before queueing a blended successor; never wait for a stop."""
    state_code, state = robot.arm.get_state()
    error_code, errors = robot.arm.get_err_warn_code()
    valid_errors = (isinstance(errors, (list, tuple)) and len(errors) == 2
                    and all(type(value) is int for value in errors))
    if (state_code or error_code or state not in (0, 1, 2) or robot.arm.mode != 0
            or not valid_errors or errors[0]):
        if valid_errors:
            snapshot = {} if metrics is None else metrics.setdefault('fault_snapshot', {})
            snapshot.update(stage='후퇴·상승 연결', state=state)
            log_controller_fault(robot, errors, record=snapshot)
        raise RuntimeError('후퇴·상승 연결 상태 오류 — 다음 이동 미전송 '
                           f'(state={state}, error/warn={errors}, mode={robot.arm.mode})')
    code, raw = robot.arm.get_servo_angle(is_radian=False)
    try:
        joints = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise RuntimeError('후퇴·상승 연결 관절 판독 오류 — 다음 이동 미전송') from exc
    if code or joints.shape != (7,) or not np.isfinite(joints).all():
        raise RuntimeError('후퇴·상승 연결 관절 판독 오류 — 다음 이동 미전송')
    if j7_limits is not None and not j7_limits[0] <= joints[6] <= j7_limits[1]:
        raise RuntimeError(f'후퇴·상승 연결 J7 {joints[6]:.2f}° 제한 초과 — 다음 이동 미전송')


def lift_and_transfer_blended(robot, plan, robot_cfg, drop_cfg, check=None,
                              on_stage=None, metrics=None):
    """Execute exactly the prepared commands, with optional upper blending.

    Cartesian exact-stop waypoints finish before the next phase is queued.
    Continuous plans blend rise/transfer and stop at the release goal.
    Stopped plans retain the upper arrival barrier, then finalize
    the unsent joint phase from the measured upper configuration. Only that
    phase is checked afresh against its original ceilings before its first command.
    Neither mode replans or retries a phase after its physical motion starts.
    """
    # Retain an internal snapshot even when the caller does not request metrics,
    # so the exception handler does not query an already captured fault twice.
    metrics = {} if metrics is None else metrics
    metrics.clear()
    try:
        release_confirm_s = _confirm_time(drop_cfg, "arrival_confirm_s")
        upper_confirm_s = (None if plan.continuous else
                           _confirm_time(drop_cfg, "transfer_confirm_s"))
        if check:
            check()
        plan.check_start(robot)
        if (len(plan.commands) < 2 or plan.commands[-1].kind not in ('joint', 'cartesian')
                or any(command.kind != 'cartesian' for command in plan.commands[:-1])):
            raise RuntimeError("이송 명령 목록이 준비되지 않았습니다")
        require_common_cartesian_limits(plan.commands)
        cartesian_release = plan.commands[-1].kind == 'cartesian'
        if cartesian_release and (plan.commands[-1].radius != -1 or not plan.continuous):
            raise RuntimeError('Cartesian 이송은 상방 연결과 최종 정확 도착이 필요합니다')
        transfer_index = len(plan.commands) - 1
        T_pre, target = plan.pre, plan.upper
        release_tcp = xarm_pose_to_se3(plan.commands[-1].target) if cartesian_release else None
        joints = None if cartesian_release else np.asarray(plan.commands[-1].target, dtype=float)
        if plan.continuous:
            if on_stage:
                on_stage("Retreat / rise / transfer")
            detail(f"{'단일 상승' if plan.single_ascent else '복귀 → 상승'} 통과 "
                   f"(반경 {plan.commands[-2].radius:g}mm) → "
                   f"이송 {plan.commands[-1].speed:g}{'mm/s' if cartesian_release else '°/s'} · 릴리즈에서 정지")
        rise_started = time.perf_counter()
        for index, command in enumerate(plan.commands):
            joint_guard = None
            if 0 < index < transfer_index and plan.commands[index - 1].radius < 0:
                # An exact-stop retreat must finish before the faster rise is
                # even queued. Preserve checks/user-stop monitoring while waiting.
                previous = plan.commands[index - 1]
                if metrics is not None:
                    metrics['failure_stage'] = f'{previous.label} 이동'
                confirmed = wait_tcp_stopped(
                    robot, xarm_pose_to_se3(previous.target),
                    float(drop_cfg.get('transfer_timeout_s', 60)), check,
                    confirm_s=_confirm_time(robot_cfg, 'approach_confirm_s'),
                    j7_limits=plan.j7_limits, stage=previous.label, successor='상승·이송',
                    metrics=metrics)
                if metrics is not None:
                    metrics.pop('failure_stage', None)
                    if index == 1:
                        metrics['retreat_confirm_s'] = confirmed
            if index == transfer_index and not plan.continuous:
                if metrics is not None:
                    metrics['failure_stage'] = '상승 이동'
                upper_confirmed = wait_tcp_stopped(
                    robot, target, float(drop_cfg.get("transfer_timeout_s", 60)), check,
                    confirm_s=upper_confirm_s, j7_limits=plan.j7_limits, metrics=metrics)
                if metrics is not None:
                    metrics.pop('failure_stage', None)
                    metrics.update(upper_confirm_s=upper_confirmed,
                                   retreat_rise_s=time.perf_counter() - rise_started)
                if on_stage:
                    on_stage("Preparing joint transfer")
                # The Cartesian motion may finish in a different redundant-arm
                # configuration than the earlier shadow plan. Replan ONLY this
                # unsent phase from the measured stop and original ceilings.
                # Continuous plans never reset limits or replan in flight.
                command, joint_guard = _prepare_joint_transfer(
                    robot, plan.nominal_commands[-1], plan.j7_limits,
                    check=check, metrics=metrics)
            if index == transfer_index and not plan.continuous and on_stage:
                on_stage("Joint transfer")
            if check:
                check()
            if joint_guard is not None:
                joint_guard()
            if (0 < index <= transfer_index and command.kind == 'cartesian'
                    and plan.commands[index - 1].radius >= 0):
                if metrics is not None:
                    metrics['failure_stage'] = '후퇴·상승 연결'
                _check_cartesian_connection(robot, plan.j7_limits, metrics=metrics)
                if metrics is not None:
                    metrics.pop('failure_stage', None)
            submission = None
            if metrics is not None:
                submission = dict(index=index, command=asdict(command),
                                  sent_after_s=time.perf_counter() - rise_started,
                                  return_code=None)
                metrics.setdefault('submitted_commands', []).append(submission)
            code = command.submit(robot.arm, only_check_type=0)
            if submission is not None:
                submission['return_code'] = int(code)
            if code:
                if metrics is not None:
                    metrics['failure_stage'] = f'{command.label} 명령'
                raise RuntimeError(f"{command.label} 명령 거부 (code={code})")
        deadline = time.monotonic() + float(drop_cfg.get("transfer_timeout_s", 60))
        settled_since = None
        while time.monotonic() < deadline:
            if check:
                check()
            code, state = robot.arm.get_state()
            err_code, errors = robot.arm.get_err_warn_code()
            queue_code, pending = robot.arm.get_cmdnum()
            pose_code, actual = robot.arm.get_servo_angle(is_radian=False)
            if code or err_code or queue_code or pose_code or errors[0] or state >= 3:
                # Read diagnostics before our STOP request; preserve the original failure.
                snapshot = {} if metrics is None else metrics.setdefault('fault_snapshot', {})
                snapshot.update(stage='이송', state=state, pending=pending,
                                joints_reply=repr((pose_code, actual)))
                log_controller_fault(robot, errors, record=snapshot)
                try:
                    tcp_code, tcp_pose = robot.arm.get_position(is_radian=False)
                    snapshot['tcp_mm_deg_reply'] = repr((tcp_code, tcp_pose))
                    print(f"  이송 중단 위치: TCP(code={tcp_code})={tcp_pose}, "
                          f"joints(code={pose_code})={actual}, pending={pending}; "
                          f"pre={np.round(T_pre[:3, 3] * 1000, 1).tolist()}, "
                          f"upper={np.round(target[:3, 3] * 1000, 1).tolist()}")
                except Exception as diagnostic_error:
                    print(f"  중단 위치 조회 실패: {diagnostic_error}")
                raise RuntimeError(f"이송 중 로봇 오류/정지 (state={state}, error={errors})")
            actual = np.asarray(actual, dtype=float)
            if actual.shape != (7,) or not np.isfinite(actual).all():
                raise RuntimeError("이송 중 실제 관절 판독 오류")
            if plan.j7_limits is not None and not plan.j7_limits[0] <= actual[6] <= plan.j7_limits[1]:
                raise RuntimeError(f"이송 중 실측 J7 {actual[6]:.2f}° 제한 초과")
            if cartesian_release:
                tcp, _ = robot.get_tcp_pose()
                distance, angle = pose_delta(tcp, release_tcp)
                arrived = distance <= .002 and angle <= 1.
            else:
                arrived = np.max(np.abs(actual - joints)) <= .5
            if state == 2 and pending == 0 and arrived:
                if settled_since is None:
                    settled_since = time.monotonic()
                confirmed_s = time.monotonic() - settled_since
                if confirmed_s >= release_confirm_s:
                    if metrics is not None:
                        metrics["arrival_confirm_s"] = confirmed_s
                        if plan.continuous:
                            metrics["continuous_transfer_s"] = time.perf_counter() - rise_started
                    return True
            else:
                settled_since = None
            time.sleep(.02)
        raise RuntimeError("이송 완료 대기 시간 초과/목표 미도달")
    except RuntimeError as exc:
        if metrics is not None:
            # Retain the pre-stop error for both CLI delivery logs and console
            # results. Previously only the broad stage survived this return.
            metrics['failure_message'] = str(exc)
        from .camera import CameraError
        robot.stop_motion()
        if not isinstance(exc, (CameraError, MotionCancelled)):
            capture_motion_fault(robot, '복귀·상승·이송', metrics, after_stop=True)
        if isinstance(exc, (CameraError, MotionCancelled)):
            raise
        print(f"[robot] {exc}")
        return False
    except BaseException:
        robot.stop_motion()
        raise


def recover_unclosed_pick(robot, pick_plan, robot_cfg, check=None,
                          j7_limits=None, metrics=None):
    """Return an unclosed grasp along its nominal approach, after native checks.

    The caller may use this only for a clean planning rejection before closing
    the gripper. A robot/camera fault, changed start or rejected return route
    sends no recovery motion. The inverse Cartesian path is checked anew; it is
    not assumed to reproduce the forward motion's redundant joint branch.
    """
    started = time.perf_counter()
    if metrics is not None:
        metrics.clear()
    try:
        if check:
            check()
        initial_joints = _stopped_transfer_joints(
            robot, j7_limits, label="재선정 복귀").copy()
        current, _ = robot.get_tcp_pose()
        current = np.asarray(current, dtype=float).copy()
        if current.shape != (4, 4) or not np.isfinite(current).all():
            raise RuntimeError("재선정 복귀 시작 TCP 판독 오류")
        distance, angle = pose_delta(current, pick_plan.grasp)
        if distance > .002 or angle > 1.:
            raise RuntimeError("파지 위치가 변경되어 역방향 복귀를 시작할 수 없습니다")
        if pick_plan.pre[2, 3] <= current[2, 3]:
            raise RuntimeError("재선정 복귀 pre-grasp가 현재 위치보다 높지 않습니다")

        def check_start():
            joints = _stopped_transfer_joints(robot, j7_limits, label="재선정 복귀")
            pose, _ = robot.get_tcp_pose()
            if np.shape(pose) != (4, 4) or not np.isfinite(pose).all():
                raise RuntimeError("재선정 복귀 시작 TCP 판독 오류")
            position_error, angle_error = pose_delta(current, pose)
            if (position_error > .002 or angle_error > 1.
                    or np.max(np.abs(joints - initial_joints)) > .5):
                raise RuntimeError("재선정 복귀 검사 중 시작 자세 변경 — 복귀 미전송")

        # Respect both the configured retreat limits and the accepted forward
        # segment limits, including any scaling chosen by whole-pick preflight.
        forward_pre, forward_grasp = pick_plan.approach_commands
        speed_cap = min(float(robot_cfg['travel_speed_mm_s']),
                        float(robot_cfg.get('retreat_speed_mm_s', 150.)))
        acceleration = min(float(robot_cfg.get('approach_acc_mm_s2', 500.)),
                           float(robot_cfg.get('lift_acc_mm_s2', 500.)),
                           forward_pre.acceleration, forward_grasp.acceleration)
        reverse_cfg = dict(robot_cfg,
                           travel_speed_mm_s=min(speed_cap, forward_grasp.speed),
                           approach_speed_mm_s=min(speed_cap, forward_pre.speed),
                           travel_acc_mm_s2=acceleration,
                           approach_acc_mm_s2=acceleration,
                           pregrasp_blend_radius_mm=max(0., forward_pre.radius))
        commands = approach_commands(current, pick_plan.pre, pick_plan.start_tcp, reverse_cfg)
        commands, scale = preflight_with_retiming(
            robot.arm, commands, check_start=check_start, check=check)
        check_start()
        checked_at = time.perf_counter()
        ok = approach_blended(
            robot, pick_plan.pre, pick_plan.start_tcp, reverse_cfg,
            check=check, commands=commands, j7_limits=j7_limits, metrics=metrics)
        if metrics is not None:
            metrics.update(recovery_preflight_s=checked_at - started,
                           recovery_speed_scale=scale)
        return ok
    except RuntimeError as exc:
        from .camera import CameraError
        if isinstance(exc, (CameraError, MotionCancelled)):
            raise
        print(f"[robot] 재선정 복귀 준비 실패: {exc}")
        return False


def connect_robot(cfg):
    robot = XArm7(cfg["robot"]["ip"])
    try:
        offset = cfg["robot"].get("tcp_offset_mm_deg")
        if offset is not None:
            robot.configure_tcp_offset(offset)
        sensitivity = cfg['robot'].get('collision_sensitivity')
        if sensitivity is not None:
            robot.configure_collision_sensitivity(sensitivity)
        payload = cfg.get("robot", {}).get("tcp_payload") or {}
        if payload.get("weight_kg"):
            robot.set_payload(payload["weight_kg"],
                              payload.get("com_mm", (0.0, 0.0, 0.0)))
        return robot
    except BaseException:
        try:
            robot.disconnect()
        except Exception as exc:
            print(f"[robot] 초기화 실패 후 연결 종료 오류: {exc}")
        raise


def go_home(robot, cfg):
    r = cfg["robot"]
    acc = float(r.get("home_joint_acc_deg_s2", 50))
    if not np.isfinite(acc) or acc <= 0:
        raise ValueError("robot.home_joint_acc_deg_s2는 유한한 양수여야 합니다")
    robot.enable_motion()
    robot.move_joints(r["home_joints_deg"],
                      speed_deg_s=r["home_joint_speed_deg_s"], acc_deg_s2=acc)


def move_tcp(robot, T_base_tcp, speed_mm_s, arrive_tol_mm=10.0, acc_mm_s2=None):
    """툴(TCP) 목표 SE(3)로 직선 이동 + 도착 검증.

    이동 호출이 성공을 반환해도 실제 플랜지 자세를 읽어 목표와 비교한다
    (컨트롤러 상태 이상으로 이동 없이 반환되는 경우 차단).
    """
    T_flange = T_base_tcp @ inv_se3(robot.T_flange_tcp)
    kwargs = {"acc_mm_s2": acc_mm_s2} if acc_mm_s2 is not None else {}
    if not robot.move_flange(T_flange, speed_mm_s=speed_mm_s, **kwargs):
        return False
    T_actual, _ = robot.get_flange_pose()
    err_mm = float(np.linalg.norm(
        (T_actual[:3, 3] - T_flange[:3, 3]) * 1000.0))
    if err_mm > arrive_tol_mm:
        print(f"경고: 목표 미도달 (오차 {err_mm:.1f}mm > {arrive_tol_mm}mm) — "
              "이동 실패로 처리")
        return False
    return True
