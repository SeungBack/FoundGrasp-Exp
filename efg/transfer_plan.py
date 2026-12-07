"""Transfer geometry and preparation, separated from motion submission.

IK sampling is a feasibility screen, not certification of the controller path.
A prepared plan is tied to the measured robot state and never changed in flight.
"""
from dataclasses import dataclass, replace
from collections.abc import Mapping
from numbers import Real
import re

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .se3 import inv_se3, pose_delta, se3_to_xarm_pose, xarm_pose_to_se3
from .motion_command import (MotionCommand, MotionCheckError, PlanRejected,
                             common_cartesian_limits, preflight_with_retiming)


class _PathIKError(RuntimeError):
    """A geometric IK rejection, never a transport or malformed-data failure."""


class JointRateRejected(PlanRejected):
    """An identified straight leg exceeded the existing IK-rate rejection limit."""

    def __init__(self, command_index, required_scale, limiting_joint):
        self.command_index = int(command_index)
        self.required_scale = float(required_scale)
        self.limiting_joint = int(limiting_joint)
        super().__init__(
            f'경로 관절 속도 증폭 과다 (필요 속도 비율 {required_scale:.3f}, '
            f'명령 {command_index + 1}, J{limiting_joint})')


def _require_stopped(robot):
    """A matching pose alone is insufficient when another command is queued."""
    state_code, state = robot.arm.get_state()
    queue_code, pending = robot.arm.get_cmdnum()
    error_code, errors = robot.arm.get_err_warn_code()
    if (state_code or queue_code or error_code or state != 2 or pending != 0
            or errors[0] or robot.arm.mode != 0):
        raise RuntimeError(f'상승 계획 시작 정지 확인 실패 — 이동 미전송 '
                           f'(mode={robot.arm.mode}, state={state}, error/warn={errors}, pending={pending}, '
                           f'read_codes={[state_code, queue_code, error_code]})')


def tcp_ik_joints(robot, T_tcp, label, j7_limits=None):
    q = robot.flange_ik_joints_deg(T_tcp @ inv_se3(robot.T_flange_tcp))
    if q is None:
        failure = getattr(robot, 'last_ik_failure', None)
        reason = failure if isinstance(failure, str) else f'반환={q}'
        if isinstance(failure, str):
            code = re.search(r'SDK code=(-?\d+)', failure)
            # get_inverse_kinematics returns 10 (RET_IS_INVALID) when it has
            # no valid result. This API status is distinct from a native motion
            # preflight's code=1 + only_check_result=21 combination. Code 1 on
            # an IK query means HAS_ERROR, not a geometric rejection.
            if code is None or int(code.group(1)) != 10:
                raise RuntimeError(f"IK 조회 실패 ({label}, {reason})")
            # INVALID can take precedence over fault flags in the SDK reply.
            # Never hide an actual controller fault behind an unavailable IK.
            _require_stopped(robot)
        raise _PathIKError(f"IK 불가 ({label}, {reason})")
    if np.shape(q) != (7,) or not np.isfinite(q).all():
        raise RuntimeError(f"IK 관절 판독 오류 ({label}, 반환={q})")
    q = np.asarray(q, dtype=float)
    if j7_limits is not None and not j7_limits[0] <= q[6] <= j7_limits[1]:
        raise _PathIKError(f"J7 {q[6]:.2f}° 제한 [{j7_limits[0]:g}, {j7_limits[1]:g}] 초과 "
                           f"({label}, IK 관절={np.round(q, 2).tolist()})")
    return q


def _command_limits_snapshot(commands, nominal):
    """Keep original ceilings beside accepted limits without changing the path."""
    nominal = tuple(commands if nominal is None else nominal)
    if len(nominal) != len(commands):
        raise ValueError('원본 명령과 검사된 명령의 개수가 다릅니다')
    for accepted, original in zip(commands, nominal):
        if (accepted.kind != original.kind or accepted.target != original.target
                or accepted.radius != original.radius or accepted.label != original.label
                or accepted.speed > original.speed + 1e-9
                or accepted.acceleration > original.acceleration + 1e-9):
            raise ValueError('검사된 명령은 원본 경로와 같고 속도·가속도 상한 이하여야 합니다')
    return nominal


@dataclass(frozen=True)
class TransferRoute:
    """Geometric route and immutable commands, before tying it to live state."""
    name: str
    pre: np.ndarray
    upper: np.ndarray
    transfer_sign: int
    commands: tuple
    start: np.ndarray | None = None
    nominal_commands: tuple | None = None
    joint_rate_screen: tuple = ()
    escape_evidence: dict | None = None
    phase_choice: dict | None = None

    def __post_init__(self):
        for name in ('pre', 'upper', 'start'):
            original = getattr(self, name)
            if original is None and name == 'start':
                continue
            value = np.array(original, dtype=float, copy=True)
            if value.shape != (4, 4) or not np.isfinite(value).all():
                raise ValueError(f'{name}는 유한한 4×4 자세여야 합니다')
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        commands = tuple(self.commands)
        if (len(commands) < 2 or any(c.kind != 'cartesian' for c in commands[:-1])
                or commands[-1].kind not in ('joint', 'cartesian')
                or (commands[-1].kind == 'cartesian' and commands[-1].radius != -1)):
            raise ValueError('복귀 경로는 Cartesian 경유점들과 정확 도착 이송으로 구성해야 합니다')
        if len(commands) == 2 and (not _is_axis_escape_route(self) or self.start is None):
            raise ValueError('단일 상승은 시작 자세가 있는 동일 축 복귀 경로에만 허용됩니다')
        targets = ((commands[-2], self.upper),)
        if len(commands) > 2:
            targets += ((commands[0], self.pre),)
        for command, target in targets:
            if not np.allclose(xarm_pose_to_se3(command.target), target, atol=1e-8, rtol=0):
                raise ValueError('복귀 경로 자세와 명령 목표가 일치하지 않습니다')
        object.__setattr__(self, 'commands', commands)
        object.__setattr__(self, 'nominal_commands',
                           _command_limits_snapshot(commands, self.nominal_commands))


@dataclass(frozen=True)
class TransferPlan:
    start_tcp: np.ndarray
    start_joints: np.ndarray
    pre: np.ndarray
    upper: np.ndarray
    transfer_sign: int
    commands: tuple = ()
    j7_limits: tuple | None = None
    speed_scale: float = 1.
    route_name: str = 'configured'
    nominal_commands: tuple | None = None
    rejections: tuple = ()
    joint_rate_screen: tuple = ()
    escape_evidence: dict | None = None
    planning_diagnostics: dict | None = None
    phase_choice: dict | None = None

    def __post_init__(self):
        for name in ('start_tcp', 'start_joints', 'pre', 'upper'):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, 'commands', tuple(self.commands))
        object.__setattr__(self, 'nominal_commands',
                           _command_limits_snapshot(self.commands, self.nominal_commands))
        if self.j7_limits is not None:
            object.__setattr__(self, 'j7_limits', tuple(self.j7_limits))

    @property
    def continuous(self):
        return bool(self.commands and self.commands[-2].radius >= 0)

    @property
    def single_ascent(self):
        return len(self.commands) == 2

    def check_start(self, robot):
        _require_stopped(robot)
        actual, _ = robot.get_tcp_pose()
        joints = np.asarray(robot.get_joints_deg(), dtype=float)
        if np.shape(actual) != (4, 4) or not np.isfinite(actual).all():
            raise RuntimeError('상승 계획 시작 TCP 판독 오류 — 이동 미전송')
        pos, angle = pose_delta(actual, self.start_tcp)
        if (joints.shape != (7,) or not np.isfinite(joints).all()
                or pos > .002 or angle > 1.
                or np.max(np.abs(joints - self.start_joints)) > .5):
            raise RuntimeError('상승 계획 이후 로봇 시작 자세가 변경됨 — 이동 미전송')


def _rest_to_rest_time(distance, speed, acceleration):
    distance = float(distance)
    if distance <= 0:
        return 0.
    if distance <= speed * speed / acceleration:
        return 2 * np.sqrt(distance / acceleration)
    return distance / speed + speed / acceleration


def _transfer_time_estimate(route, commands, drop_cfg, ik_cache, j7_limits):
    """Nominal phase envelopes, not controller timing or an executed IK branch."""
    previous = route.start
    distance, cartesian_s, joint_s = 0., 0., 0.
    for index, command in enumerate(commands):
        if command.kind == 'cartesian':
            target = xarm_pose_to_se3(command.target)
            distance += float(np.linalg.norm(target[:3, 3] - previous[:3, 3]) * 1000)
            previous = target
            if (command.radius < 0 or index == len(commands) - 1
                    or commands[index + 1].kind != 'cartesian'):
                cartesian_s += _rest_to_rest_time(distance, command.speed, command.acceleration)
                distance = 0.
        else:
            key = (tuple(previous.ravel()), None if j7_limits is None else tuple(j7_limits))
            if key not in ik_cache:
                raise RuntimeError('이송 시간 비교에 필요한 상방 IK 표본이 없습니다')
            delta = float(np.max(np.abs(np.asarray(command.target) - ik_cache[key])))
            joint_s += _rest_to_rest_time(delta, command.speed, command.acceleration)
    confirm_s = (float(drop_cfg.get('transfer_confirm_s', .2))
                 if commands[-1].kind == 'joint' else 0.)
    return dict(total_s=float(cartesian_s + joint_s + confirm_s),
                cartesian_s=float(cartesian_s), joint_s=float(joint_s),
                upper_confirm_s=confirm_s)


def choose_transfer_phase(robot, route, robot_cfg, drop_cfg, ik_cache, j7_limits,
                          *, check_start, check=None, prefix_commands=(),
                          start_joints=None, camera_up=None, release_j7_limits=None,
                          preflight=None, joint_samples=None):
    """Check the faster nominal same-upper option first, with bounded fallback.

    Native retiming can only slow a candidate in our comparison model. Once an
    accepted candidate is faster than the other's optimistic estimate, checking
    that slower alternative cannot improve the model's choice. Each candidate
    that could win still receives its full native chain check from actual rest;
    no hypothetical-state preflight is reused after approaching the grasp.
    """
    route = replace(route, phase_choice=None)
    prefix = tuple(prefix_commands)
    preflight = preflight_with_retiming if preflight is None else preflight
    normalized = common_cartesian_limits(route.commands)
    first = route.commands[0]
    penalty = (normalized[0].speed < first.speed
               or normalized[0].acceleration < first.acceleration)
    release_penalty = (normalized[-1].speed < route.commands[-1].speed
                       or normalized[-1].acceleration < route.commands[-1].acceleration)
    connected_release = (route.commands[-1].kind == 'cartesian'
                         and all(c.kind == 'cartesian' and c.radius >= 0
                                 for c in route.commands[:-1]))
    if not connected_release or not (penalty or release_penalty):
        accepted, scale = preflight(
            robot.arm, prefix + route.commands, check_start=check_start, check=check)
        return route, accepted, scale

    choice = dict(
        trigger=('downstream_cartesian_limits_reduce_first_ascent' if penalty
                 else 'ascent_limits_reduce_release'), selected=None,
        estimates={}, native_checked=[],
        model='rest-to-rest triangular/trapezoidal phases; Cartesian centerline lengths and '
              'maximum joint-angle distance from independently queried upper IK',
        limitations='Estimates exclude jerk, rounded-path details, controller IK branch, '
                    'communication and joint recheck latency; not measured cycle times. '
                    'An unchecked estimate is used only to order/prune alternatives.')
    candidates = [('continuous_cartesian', route, None)]
    nominal = route.nominal_commands
    joint = MotionCommand('joint', tuple(drop_cfg['joints_deg']),
                          float(drop_cfg['joint_speed_deg_s']),
                          float(drop_cfg.get('joint_acc_deg_s2', 50)), -1, '이송')
    if (release_j7_limits is not None
            and not release_j7_limits[0] <= joint.target[6] <= release_j7_limits[1]):
        raise RuntimeError('릴리즈 목표 J7 제한 초과')
    commands = (*nominal[:-2], replace(nominal[-2], radius=-1), joint)
    companion = replace(route, name=route.name.removesuffix('_cartesian'), commands=commands,
                        nominal_commands=commands, joint_rate_screen=())
    companion_samples = []
    try:
        if check:
            check()
        check_start()
        reason = route_path_error(robot, companion, robot_cfg, j7_limits,
                                  camera_up=camera_up, check=check, ik_cache=ik_cache,
                                  joint_samples=companion_samples)
        if reason:
            raise PlanRejected(reason)
        companion = limit_cartesian_joint_rates(
            companion, robot_cfg, ik_cache, j7_limits, start_joints=start_joints)
    except PlanRejected as exc:
        if check:
            check()
        check_start()
        choice['companion_rejection'] = str(exc)
    else:
        candidates.append(('stopped_joint', companion, companion_samples))

    for name, candidate, _ in candidates:
        choice['estimates'][name] = dict(_transfer_time_estimate(
            candidate, common_cartesian_limits(candidate.commands), drop_cfg, ik_cache, j7_limits),
            native_checked=False)
    candidates.sort(key=lambda item: choice['estimates'][item[0]]['total_s'])
    best, best_time, last_error = None, float('inf'), None
    for name, candidate, samples in candidates:
        if best is not None and choice['estimates'][name]['total_s'] >= best_time:
            continue
        try:
            accepted, scale = preflight(
                robot.arm, prefix + candidate.commands, check_start=check_start, check=check)
        except MotionCheckError as exc:
            if check:
                check()
            check_start()
            if not exc.is_path_rejection:
                raise
            last_error = exc
            key = 'companion_rejection' if name == 'stopped_joint' else 'primary_rejection'
            choice[key] = str(exc)
            continue
        choice['native_checked'].append(name)
        estimate = dict(_transfer_time_estimate(
            candidate, accepted[len(prefix):], drop_cfg, ik_cache, j7_limits), native_checked=True)
        choice['estimates'][name] = estimate
        if estimate['total_s'] < best_time:
            best_time = estimate['total_s']
            best = candidate, accepted, scale, samples
            choice['selected'] = name
    if check:
        check()
    check_start()
    if best is None:
        raise last_error
    chosen, accepted, scale, samples = best
    if joint_samples is not None and samples is not None:
        joint_samples[:] = samples
    return replace(chosen, phase_choice=choice), accepted, scale


def prepare_transfer(robot, T_pre, T_lift, robot_cfg, drop_cfg, *, transfer_sign=1,
                     j7_limits=None, camera_up=None, allow_symmetry=False, check=None,
                     preferred_route=None, planning_j7_limits=None, escape_workspace=None,
                     escape_check=None):
    """Search return routes from measured state before closing or enqueueing.

    A check-only rejection may try another geometric route while the real arm
    remains unchanged and healthy. Actual faults and transport errors propagate.
    The grasp/pre-grasp geometry and clearance height never change in this search.
    planning_j7_limits reserves wrist travel at the actual grasp and Cartesian
    IK samples. j7_limits remains the hard limit for real state and execution.
    """
    transfer_signs(drop_cfg, transfer_sign, allow_symmetry=allow_symmetry)
    if planning_j7_limits is None:
        planning_j7_limits = j7_limits
    if planning_j7_limits is not None:
        limits = np.asarray(planning_j7_limits, dtype=float)
        if (limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]
                or (j7_limits is not None and
                    (limits[0] < j7_limits[0] or limits[1] > j7_limits[1]))):
            raise ValueError('planning_j7_limits는 J7 실제 한계 안의 유한한 증가 범위여야 합니다')
        planning_j7_limits = tuple(limits)
    if check:
        check()
    _require_stopped(robot)
    current, _ = robot.get_tcp_pose()
    joints = np.asarray(robot.get_joints_deg(), dtype=float)
    if np.shape(current) != (4, 4) or not np.isfinite(current).all():
        raise RuntimeError('상승 계획용 실제 TCP 판독 오류')
    if joints.shape != (7,) or not np.isfinite(joints).all():
        raise RuntimeError('상승 계획용 실제 관절 판독 오류')
    if j7_limits is not None and not j7_limits[0] <= joints[6] <= j7_limits[1]:
        raise RuntimeError(f'실측 J7 {joints[6]:.2f}° 제한 초과 — 상승 계획 중단')
    if T_pre[2, 3] <= current[2, 3]:
        raise RuntimeError('after-grasp 복귀 목표가 현재 위치보다 높지 않습니다')
    guard = TransferPlan(current, joints, T_pre, T_pre, transfer_sign, j7_limits=j7_limits)
    if (planning_j7_limits is not None and
            not planning_j7_limits[0] <= joints[6] <= planning_j7_limits[1]):
        if check:
            check()
        guard.check_start(robot)
        raise PlanRejected(
            f'실측 J7 {joints[6]:.2f}°: 복귀 계획 여유 범위 '
            f'[{planning_j7_limits[0]:g}, {planning_j7_limits[1]:g}]° 밖 '
            '— 그리퍼 닫힘 전 재선정 필요')
    try:
        tcp_ik_joints(robot, T_pre, '복귀 pre-grasp', planning_j7_limits)
    except _PathIKError as exc:
        if check:
            check()
        guard.check_start(robot)
        raise PlanRejected(f'{exc}; 실측 관절={np.round(joints, 2).tolist()}') from exc
    failures = []
    rejected_retreats = set()
    # Rejections only, scoped to this one measured/stopped planning invocation.
    # The first straight leg's IK-rate policy is independent of its successors.
    # Different geometry, speed, acceleration or radius must be checked afresh.
    rejected_first_legs = {}
    cache_context = (tuple(current.ravel()), tuple(joints), planning_j7_limits,
                     float(robot_cfg.get('rise_ik_step_mm', 20)),
                     float(robot_cfg.get('rise_ik_step_deg', 5)),
                     robot_cfg.get('transfer_joint_speed_screen_deg_s'))
    diagnostics = dict(routes_considered=0, routes_checked=0,
                       skipped_same_first_leg=0, memoized_first_legs=0,
                       skipped_native_retreat=0)
    ik_cache = {}  # Valid only for this guarded, unchanged measured state.
    routes = iter_transfer_route_candidates(
        current, T_pre, T_lift, robot_cfg, drop_cfg, robot.R_home_tcp,
        transfer_sign=transfer_sign, allow_symmetry=allow_symmetry,
        preferred_route=preferred_route, escape_workspace=escape_workspace)
    for route in routes:
        if check:
            check()
        guard.check_start(robot)
        diagnostics['routes_considered'] += 1
        first_key = (cache_context, route.nominal_commands[0])
        if first_key in rejected_first_legs:
            diagnostics['skipped_same_first_leg'] += 1
            continue
        if route.nominal_commands[0] in rejected_retreats:
            diagnostics['skipped_native_retreat'] += 1
            continue  # Preserve the existing native first-command rejection cache.
        diagnostics['routes_checked'] += 1
        try:
            route = check_escape_route(route, escape_check)
        except PlanRejected as exc:
            failures.append(f'{route.name}: {exc}')
            continue
        reason = route_path_error(robot, route, robot_cfg, planning_j7_limits, camera_up, check,
                                  ik_cache=ik_cache)
        if reason:
            if check:
                check()
            guard.check_start(robot)
            failures.append(f'상승 {route.transfer_sign:+d}: {reason} [경로={route.name}]')
            continue
        # This is a new plan at the measured, stopped grasp pose. Re-evaluate
        # the original ceilings rather than compound a hypothetical scan-state
        # reduction. Only the newly accepted commands may subsequently execute.
        commands = route.nominal_commands
        try:
            limited = limit_cartesian_joint_rates(
                replace(route, commands=commands), robot_cfg, ik_cache,
                planning_j7_limits, start_joints=joints)
        except PlanRejected as exc:
            guard.check_start(robot)
            failures.append(f'{route.name}: {exc}')
            if isinstance(exc, JointRateRejected) and exc.command_index == 0:
                rejected_first_legs[first_key] = exc
                diagnostics['memoized_first_legs'] = len(rejected_first_legs)
            continue
        commands = limited.commands
        if (commands[-1].kind == 'joint' and j7_limits is not None
                and not j7_limits[0] <= commands[-1].target[6] <= j7_limits[1]):
            raise RuntimeError('릴리즈 목표 J7 제한 초과')
        plan = TransferPlan(current, joints, T_pre, route.upper, route.transfer_sign,
                            commands, j7_limits, route_name=route.name,
                            nominal_commands=route.nominal_commands,
                            joint_rate_screen=limited.joint_rate_screen,
                            escape_evidence=route.escape_evidence)
        try:
            chosen, commands, scale = choose_transfer_phase(
                robot, limited, robot_cfg, drop_cfg, ik_cache, planning_j7_limits,
                check_start=lambda: plan.check_start(robot), check=check,
                start_joints=joints, camera_up=camera_up, release_j7_limits=j7_limits)
        except MotionCheckError as exc:
            if check:
                check()
            plan.check_start(robot)
            if not exc.is_path_rejection:
                raise
            failures.append(f'상승 {route.transfer_sign:+d}: {exc} [경로={route.name}]')
            if (exc.command_index == 0 and route.commands[-1].kind == 'joint'
                    and robot_cfg.get('transfer_joint_speed_screen_deg_s') is None):
                # This cache keys nominal commands, not IK-screened limits.
                # Keep screened commands on the full preflight path.
                rejected_retreats.add(route.nominal_commands[0])
            continue
        plan = replace(plan, commands=commands, speed_scale=scale, rejections=tuple(failures),
                       route_name=chosen.name, nominal_commands=chosen.nominal_commands,
                       joint_rate_screen=chosen.joint_rate_screen,
                       phase_choice=chosen.phase_choice, planning_diagnostics=dict(diagnostics))
        plan.check_start(robot)
        return plan
    if check:
        check()
    guard.check_start(robot)
    summary = '; '.join(failures[:6])
    if len(failures) > 6:
        summary += f'; 그 외 {len(failures) - 6}개 경로 기각'
    error = PlanRejected(
        '상승 경로 준비 실패: ' + summary
        + f'; 경로 검사 {diagnostics["routes_checked"]}개, '
          f'동일 첫 구간 기각 재사용 {diagnostics["skipped_same_first_leg"]}개'
        + f'; 실측 관절={np.round(joints, 2).tolist()}')
    error.rejections = tuple(failures)
    error.planning_diagnostics = dict(diagnostics)
    raise error


def _proper_rotation(value, label):
    rotation = np.asarray(value, dtype=float)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6, rtol=0)):
        raise RuntimeError(f'{label}는 유효한 3×3 회전행렬이어야 합니다')
    return rotation


def closest_upright_rotation(R_pre, R_home):
    """Align the tool axis to home's axis with the least orientation change.

    Home's yaw is not a transport constraint. Parallel-transport the current
    heading by the shortest rotation of the tool z axis instead of prescribing
    a full home orientation. Antiparallel axes admit many equal minima; choose
    the pre-grasp x axis deterministically for the half turn.
    """
    pre = _proper_rotation(R_pre, 'pre-grasp 자세')
    home = _proper_rotation(R_home, '홈 TCP 자세')
    cross = np.cross(pre[:, 2], home[:, 2])
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(np.dot(pre[:, 2], home[:, 2]), -1., 1.))
    if sine > 1e-12:
        axis_angle = cross / sine * np.arctan2(sine, cosine)
        alignment = Rotation.from_rotvec(axis_angle).as_matrix()
    elif cosine < 0:
        alignment = Rotation.from_rotvec(pre[:, 0] * np.pi).as_matrix()
    else:
        alignment = np.eye(3)
    return alignment @ pre


def transfer_signs(drop_cfg, preferred=1, *, allow_symmetry=True):
    """Allowed upper orientations; grasp retention forbids a wrist half turn."""
    if preferred not in (1, -1):
        raise RuntimeError("잘못된 상승 대칭 방향")
    orientation = drop_cfg.get('lift_orientation', 'upright')
    if orientation not in ('grasp', 'upright', 'home'):
        raise RuntimeError("drop.lift_orientation은 'grasp', 'upright', 'home' 중 하나여야 합니다")
    if orientation == 'grasp':
        if preferred != 1:
            raise RuntimeError("파지 자세 유지(grasp) 상승에는 180° 대칭 방향을 적용할 수 없습니다")
        return (1,)
    return (preferred, -preferred) if allow_symmetry else (preferred,)


def transfer_waypoint(T_pre, T_lift, drop_cfg, R_home_tcp, closing_sign=1):
    """Return upper waypoint and bounded outgoing blend radius (0 = stop).

    Grasp transport retains the pre-grasp rotation through the Cartesian lift.
    Upright preserves the nearest heading; 'home' retains the legacy full home
    orientation. Only the latter two allow a tool-z half turn for jaw symmetry.
    The nominal corner gets at least one radius above the clearance height.
    This is not a swept-volume certificate for the subsequent joint trajectory.
    """
    transfer_signs(drop_cfg, closing_sign, allow_symmetry=False)
    orientation = drop_cfg.get('lift_orientation', 'upright')
    if orientation == 'grasp':
        rotation = _proper_rotation(T_pre[:3, :3], 'pre-grasp 자세')
    elif orientation == 'upright':
        rotation = closest_upright_rotation(T_pre[:3, :3], R_home_tcp)
    elif orientation == 'home':
        rotation = _proper_rotation(R_home_tcp, '홈 TCP 자세')
    minimum = _minimum_transfer_height(drop_cfg)
    radius = float(drop_cfg.get("transfer_clearance_margin_mm",
                                drop_cfg.get("lift_blend_radius_mm", 10)))
    if not np.isfinite(radius) or radius <= 0:
        raise RuntimeError("상승 높이 여유는 양수여야 합니다")
    target = T_pre.copy()
    clearance = max(float(T_lift[2, 3]), float(drop_cfg.get("via_height_m", .35)),
                    float(T_pre[2, 3]) + .05, minimum or 0.)
    radius = min(radius, (clearance - T_pre[2, 3]) * 1000 * .25)
    blend = float(drop_cfg.get('transfer_blend_radius_mm', 0))
    if not np.isfinite(blend) or blend < 0:
        raise RuntimeError('drop.transfer_blend_radius_mm는 유한한 0 이상의 값이어야 합니다')
    blend = min(blend, (clearance - T_pre[2, 3]) * 1000 * .25)
    target[2, 3] = clearance + max(radius, blend) / 1000
    target[:3, :3] = rotation @ np.diag([closing_sign, closing_sign, 1.])
    return target, blend


def transfer_commands(current, pre, upper, upper_radius, robot_cfg, drop_cfg):
    """Compile complete absolute commands once for checking and execution."""
    # An isolated first-corner comparison must not also round the later
    # orientation guards, which still use retreat_blend_radius_mm below.
    retreat_radius = float(robot_cfg.get('first_retreat_blend_radius_mm',
                                         robot_cfg.get('retreat_blend_radius_mm', 5)))
    if not np.isfinite(retreat_radius) or retreat_radius < 0:
        raise RuntimeError('잘못된 복귀 블렌딩 반경')
    retreat_radius = min(retreat_radius, np.linalg.norm(pre[:3, 3] - current[:3, 3]) * 250,
                         (upper[2, 3] - pre[2, 3]) * 250)
    retreat_speed = min(float(robot_cfg['lift_speed_mm_s']),
                        float(robot_cfg.get('retreat_speed_mm_s', 150)))
    rise_speed, _ = reorientation_speed(pre, upper, robot_cfg)
    return (
        MotionCommand('cartesian', tuple(se3_to_xarm_pose(pre)), retreat_speed,
                      float(robot_cfg.get('lift_acc_mm_s2', 500)),
                      retreat_radius if retreat_radius > .01 else -1, '복귀'),
        MotionCommand('cartesian', tuple(se3_to_xarm_pose(upper)), rise_speed,
                      float(robot_cfg.get('reorient_acc_mm_s2', 150)),
                      upper_radius if upper_radius > 0 else -1, '상승'),
        # radius=0 selects MoveJointB for an incoming blend, with no outgoing
        # rounded corner. No successor is queued; final arrival is still checked.
        MotionCommand('joint', tuple(drop_cfg['joints_deg']),
                      float(drop_cfg['joint_speed_deg_s']),
                      float(drop_cfg.get('joint_acc_deg_s2', 50)),
                      0 if upper_radius > 0 else -1, '이송'),
    )


def transfer_route_candidates(current, T_pre, T_lift, robot_cfg, drop_cfg, R_home_tcp, *,
                              transfer_sign=1, allow_symmetry=False, preferred_route=None,
                              escape_workspace=None):
    """Materialize routes for inspection; execution consumes the lazy iterator."""
    return list(iter_transfer_route_candidates(
        current, T_pre, T_lift, robot_cfg, drop_cfg, R_home_tcp,
        transfer_sign=transfer_sign, allow_symmetry=allow_symmetry,
        preferred_route=preferred_route, escape_workspace=escape_workspace))


def iter_transfer_route_candidates(current, T_pre, T_lift, robot_cfg, drop_cfg, R_home_tcp, *,
                                   transfer_sign=1, allow_symmetry=False, preferred_route=None,
                                   escape_workspace=None):
    """Try a Cartesian destination, then the original stopped route at each height.

    Fallback happens during preparation only, never after motion has started.
    A preferred joint-release route is tried first, with fresh measured-state
    checks in prepare_transfer. Recompare execution modes only if it fails;
    reopening that search while the arm waits at grasp adds close latency.
    """
    escape = drop_cfg.get('escape_path', 'vertical')
    if escape not in ('vertical', 'approach_axis'):
        raise ValueError("drop.escape_path는 'vertical' 또는 'approach_axis'여야 합니다")
    workspace = _axis_escape_workspace(escape_workspace) if escape == 'approach_axis' else None
    axis_distance = (escape_workspace.get('pre_grasp_offset_m')
                     if workspace is not None else None)
    if (isinstance(axis_distance, bool) or not isinstance(axis_distance, Real)
            or not np.isfinite(axis_distance) or axis_distance <= 0):
        axis_distance = None  # Legacy configurations retain vertical candidates.
    blend = cartesian_transfer_radius(drop_cfg)
    release = None
    if blend:
        resolution = drop_cfg.get('height_resolution') or {}
        raw = np.asarray(resolution.get('solved_tcp_mm_rad', ()), dtype=float)
        resolved_joints = np.asarray(resolution.get('target_joints_deg', ()), dtype=float)
        joints = np.asarray(drop_cfg.get('joints_deg', ()), dtype=float)
        if (raw.shape != (6,) or not np.isfinite(raw).all()
                or resolved_joints.shape != (7,) or joints.shape != (7,)
                or not np.isfinite(resolved_joints).all() or not np.isfinite(joints).all()
                or not np.array_equal(resolved_joints, joints)
                or resolution.get('source') not in ('controller_fk', 'controller_fk_ik')
                or drop_cfg.get('height_offset_mm', 0) != 0):
            raise ValueError('Cartesian 이송에는 현재 릴리즈 관절 목표의 제어기 FK 결과가 필요합니다')
        release = xarm_pose_to_se3(raw)
    minimum = _minimum_transfer_height(drop_cfg)
    clearance = max(minimum if minimum is not None else float(drop_cfg.get('via_height_m', .35)),
                    float(T_lift[2, 3]), float(T_pre[2, 3]) + .05)
    seen_cartesian = set()

    # Only the lowest configured, grasp-preserving route may extend sideways.
    # Higher/rotated alternatives retain the previous vertical geometry. The
    # workspace is the operator's existing selection box, not a scene collision
    # model or a certificate for a held object's swept volume.
    axis_upper = None
    if escape == 'approach_axis' and minimum is not None and drop_cfg.get('lift_orientation') == 'grasp':
        axis_upper, _ = transfer_waypoint(
            T_pre, T_lift, dict(drop_cfg, via_height_m=clearance), R_home_tcp, 1)

    def axis_eligible(route):
        return (axis_upper is not None and axis_distance is not None and len(route.commands) in (2, 3)
                and route.transfer_sign == 1
                and np.isclose(route.upper[2, 3], axis_upper[2, 3], atol=1e-8, rtol=0)
                and np.allclose(route.upper[:3, :3], T_pre[:3, :3], atol=1e-8, rtol=0))

    # A scan-state axis route cannot simply be rebound to a measured start:
    # that would leave its upper waypoint on the old axis. Rebuild it before
    # any checks, preserving nominal command limits and release commands.
    preferred_axis = None
    if preferred_route is not None and _is_axis_escape_route(preferred_route):
        if not np.allclose(preferred_route.pre, T_pre, atol=1e-8, rtol=0):
            raise RuntimeError('사전 선정한 복귀 경로와 pre-grasp 목표가 달라졌습니다')
        if axis_eligible(preferred_route):
            preferred_axis = _axis_escape_route(preferred_route, current, workspace, axis_distance)
        preferred_route = None

    def new_cartesian(route):
        key = tuple((c.kind, c.target, c.radius) for c in route.nominal_commands)
        if key in seen_cartesian:
            return False
        seen_cartesian.add(key)
        return True

    if preferred_axis is not None:
        # Let the existing generator validate every search option before its
        # first yield, including when a preferred axis route succeeds at once.
        preferred_route = preferred_axis

    for route in _iter_joint_transfer_routes(
            current, T_pre, T_lift, robot_cfg, drop_cfg, R_home_tcp,
            transfer_sign=transfer_sign, allow_symmetry=allow_symmetry,
            preferred_route=preferred_route):
        preferred_joint = (preferred_route is not None
                           and route.name == preferred_route.name
                           and route.commands[-1].kind == 'joint')
        if preferred_joint:
            # This only orders candidates: no scan-state IK/native result is
            # accepted as an actual-state check. The caller still checks the
            # rebuilt geometry, current joints, rate budget and complete chain.
            yield route
        if route.commands[-1].kind == 'cartesian':
            # The iterator rebinds a preferred route to the actual start.
            if new_cartesian(route):
                yield route
            continue
        if _is_axis_escape_route(route):
            if release is not None and route.phase_choice is not None:
                # Keep the Cartesian alternative available if the preferred
                # companion fails its fresh measured-state checks.
                candidate = _cartesian_destination(route, release, blend, clearance, robot_cfg)
                if candidate is not None and new_cartesian(candidate):
                    yield candidate
            if not preferred_joint:
                yield route
            continue
        if axis_eligible(route):
            axis = _axis_escape_route(route, current, workspace, axis_distance)
            if axis is not None:
                # Prefer the existing all-Cartesian connection when enabled;
                # do not introduce a new mixed Cartesian/joint blend policy.
                if release is not None:
                    candidate = _cartesian_destination(axis, release, blend, clearance, robot_cfg)
                    if candidate is not None and new_cartesian(candidate):
                        yield candidate
                elif preferred_axis is None:
                    yield axis
        if (release is not None and
                (route.name != getattr(preferred_route, 'name', None)
                 or route.phase_choice is not None)):
            candidate = _cartesian_destination(route, release, blend, clearance, robot_cfg)
            if candidate is not None and new_cartesian(candidate):
                yield candidate
        if not preferred_joint:
            yield route


def _is_axis_escape_route(route):
    return isinstance(route, TransferRoute) and (
        route.name.endswith('_axis') or route.name.endswith('_axis_cartesian'))


def check_escape_route(route, inspect):
    """Screen only the new side extension; preserve established routes/grasp.

    A missing scene never certifies a new path. Passing this observed-surface
    comparison does not certify the carried object, unseen space, or IK branch.
    """
    if not _is_axis_escape_route(route):
        return route
    if not callable(inspect):
        raise PlanRejected('축 연장 대안: 관측 장면 검사 없음 — 기존 경로 검토')
    result = inspect(route)
    if not isinstance(result, dict) or type(result.get('acceptable')) is not bool:
        raise RuntimeError('축 연장 장면 검사 반환 형식 오류')
    if not result['acceptable']:
        raise PlanRejected('축 연장 대안: ' + str(result.get('reason', '새 관측 간섭 또는 검사 불가')))
    return replace(route, escape_evidence=result)


def _axis_escape_workspace(selection):
    if not isinstance(selection, Mapping):
        raise ValueError('approach_axis 탈출에는 기존 selection workspace가 필요합니다')
    bounds = []
    for axis in 'xyz':
        value = np.asarray(selection.get(f'workspace_{axis}_m', ()), dtype=float)
        if (value.shape != (2,) or not np.isfinite(value).all()
                or value[0] >= value[1]):
            raise ValueError(f'approach_axis workspace_{axis}_m는 유한한 증가 범위여야 합니다')
        bounds.append(value)
    return np.asarray(bounds)


def _axis_escape_route(route, current, workspace, retreat_distance):
    """Extend the approach axis and remove its redundant command boundary.

    With unchanged orientation, one ascent replaces the slow retreat and rise:
    retain the rise speed ceiling and the lower original acceleration ceiling.
    This intentionally removes the retreat speed cap across the full first leg;
    it does not preserve that leg's former contact-speed envelope. A configured
    exact stop or meaningful orientation correction retains separate commands.
    Native/IK checks still own feasibility, not execution certification.
    Convex workspace containment does not certify external obstacle clearance.
    """
    if workspace is None or len(route.commands) not in (2, 3):
        return None
    current = np.asarray(current, dtype=float)
    if current.shape != (4, 4) or not np.isfinite(current).all():
        return None
    direction = route.pre[:3, 3] - current[:3, 3]
    expected_direction = -route.pre[:3, 2] * retreat_distance
    # One degree is the existing measured-start rotation tolerance. Preserve
    # the original first command's correction of any small arrival residual.
    # The same existing 2mm position tolerance bounds both length and axis
    # mismatch against the configured pre-grasp offset; a different or tiny
    # measured retreat must never define a new extrapolation direction.
    if (direction[2] <= 0 or pose_delta(current, route.pre)[1] > 1.
            or abs(np.linalg.norm(direction) - retreat_distance) > .002
            or np.linalg.norm(direction - expected_direction) > .002):
        return None
    height = route.upper[2, 3] - route.pre[2, 3]
    if height <= 0 or not np.allclose(route.upper[:3, :3], route.pre[:3, :3], atol=1e-8, rtol=0):
        return None
    upper = route.upper.copy()
    upper[:3, 3] = route.pre[:3, 3] + direction * (height / direction[2])
    upper[2, 3] = route.upper[2, 3]
    endpoints = np.stack([route.pre[:3, 3], upper[:3, 3]])
    if (not np.isfinite(endpoints).all() or np.any(endpoints < workspace[:, 0])
            or np.any(endpoints > workspace[:, 1])):
        return None
    nominal = route.nominal_commands
    # Report orientation is rounded to 1e-6 rad. Only remove the boundary when the
    # measured start matches the constant target orientation at that precision.
    same_rotation = np.allclose(current[:3, :3], route.pre[:3, :3], atol=1e-5, rtol=0)
    if len(nominal) == 2:
        if not same_rotation:
            return None  # Rebuild a separate correction route from nominal configuration.
        # A preferred route already carries the original merged ceilings. Never
        # compound its scan-state rate/native reductions at the measured start.
        commands = (replace(nominal[0], target=tuple(se3_to_xarm_pose(upper))), nominal[1])
    else:
        retreat, rise, transfer = nominal
        rise = replace(rise, target=tuple(se3_to_xarm_pose(upper)))
        if same_rotation and retreat.radius >= 0:
            rise = replace(rise, acceleration=min(retreat.acceleration, rise.acceleration),
                           label='연속 상승')
            commands = (rise, transfer)
        else:
            commands = (retreat, rise, transfer)
    name = route.name if _is_axis_escape_route(route) else route.name + '_axis'
    return replace(route, name=name, start=current, upper=upper, commands=commands,
                   nominal_commands=commands, joint_rate_screen=(), escape_evidence=None)


def cartesian_transfer_radius(drop_cfg):
    value = drop_cfg.get('cartesian_transfer_blend_radius_mm', 0)
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError('drop.cartesian_transfer_blend_radius_mm는 유한한 0 이상의 mm 값이어야 합니다')
    if value and float(drop_cfg.get('transfer_blend_radius_mm', 0)) != 0:
        raise ValueError('Cartesian 이송 대안의 조인트 fallback은 transfer_blend_radius_mm=0이어야 합니다')
    return float(value)


def _cartesian_destination(route, release, blend, clearance, robot_cfg):
    """Keep escape/upper/release poses; bound rounding above the clearance plane.

    This nominal TCP envelope does not model the carried object's swept volume.
    Independent IK samples do not establish a continuous redundant joint branch.
    """
    if release[2, 3] < clearance:
        return None
    previous = (route.start if len(route.nominal_commands) == 2 else
                xarm_pose_to_se3(route.nominal_commands[-3].target))
    radius = min(blend, (route.upper[2, 3] - clearance) * 1000,
                 np.linalg.norm(route.upper[:3, 3] - previous[:3, 3]) * 250,
                 np.linalg.norm(release[:3, 3] - route.upper[:3, 3]) * 250)
    if radius <= .01:
        return None
    distance, angle = pose_delta(route.upper, release)
    if angle > 1e-3 and distance * 1000 * float(robot_cfg.get('reorient_angular_speed_deg_s', 30)) / angle < 1:
        return None  # Near-pure rotation: retain the established joint route.
    speed, _ = reorientation_speed(route.upper, release, robot_cfg)
    commands = (*route.nominal_commands[:-2],
                replace(route.nominal_commands[-2], radius=radius),
                MotionCommand('cartesian', tuple(se3_to_xarm_pose(release)), speed,
                              float(robot_cfg.get('reorient_acc_mm_s2', 150)), -1, 'Cartesian 이송'))
    return replace(route, name=route.name + '_cartesian', commands=commands,
                   nominal_commands=commands)


def _iter_joint_transfer_routes(current, T_pre, T_lift, robot_cfg, drop_cfg, R_home_tcp, *,
                                transfer_sign=1, allow_symmetry=False, preferred_route=None):
    """Search height and orientation alternatives within explicit clearance bounds.

    Without a minimum-height setting, retain the configured upper height. With
    an explicit minimum, sample upward at height_search_step_m intervals and
    include the exact nominal endpoint. The original object-escape lift and
    pre-grasp + 50mm remain hard lower bounds. At each height try the configured
    orientation, then configured fractions toward nearest upright. Without that
    setting, legacy single/dual-sign searches retain three routes per height.
    Optional bounded upright yaw offsets are appended
    after all of those routes. Rotation alternatives retain a short vertical
    guard so rounded rotation cannot start below pre.
    """
    signs = transfer_signs(drop_cfg, transfer_sign, allow_symmetry=allow_symmetry)
    by_height = {}

    def append(route):
        # Preserve the preferred path and its original/accepted limit snapshots.
        # Do not reconstruct either snapshot from possibly changed config.
        # Compare only nearby heights, keeping the original exact tolerance
        # check. Adjacent buckets cover values on a rounding boundary.
        bucket = int(np.floor(route.upper[2, 3] / 1e-6))
        nearby = (old for index in (bucket - 1, bucket, bucket + 1)
                  for old in by_height.get((len(route.commands), index), ()))
        for old in nearby:
            if len(old.commands) == len(route.commands) and all(
                    a.kind == b.kind and abs(a.radius - b.radius) < 1e-7
                    and np.allclose(a.target, b.target, atol=1e-8, rtol=0)
                    for a, b in zip(old.commands, route.commands)):
                return ()
        by_height.setdefault((len(route.commands), bucket), []).append(route)
        return (route,)

    def append_rotation(upper, radius, rotation, name, *, rotation_floor_z=None):
        # All orientation alternatives share the same escape and guard geometry.
        # Changing the heading must not rotate the gripper below pre-grasp.
        guard = T_pre.copy()
        guard[2, 3] += .2 * (upper[2, 3] - T_pre[2, 3])
        if rotation_floor_z is not None:
            guard[2, 3] = max(guard[2, 3],
                              rotation_floor_z + .5 * (upper[2, 3] - rotation_floor_z))
        target = upper.copy()
        target[:3, :3] = rotation
        incoming_radius = min(radius, (target[2, 3] - guard[2, 3]) * 250)
        retreat, rise, transfer = transfer_commands(
            current, T_pre, target, incoming_radius, robot_cfg, drop_cfg)
        retreat = replace(retreat, radius=(
            min(retreat.radius, (guard[2, 3] - T_pre[2, 3]) * 250)
            if retreat.radius > 0 else retreat.radius))
        guard_radius = min(float(robot_cfg.get('retreat_blend_radius_mm', 5)),
                           (guard[2, 3] - T_pre[2, 3]) * 250,
                           (target[2, 3] - guard[2, 3]) * 250)
        if rotation_floor_z is not None:
            # Even the incoming rounded corner must stay above the explicit
            # lateral-clearance floor before yawing a held object.
            guard_radius = min(guard_radius, (guard[2, 3] - rotation_floor_z) * 250)
        guard_speed, _ = reorientation_speed(T_pre, guard, robot_cfg)
        rise_speed, _ = reorientation_speed(guard, target, robot_cfg)
        guard_command = MotionCommand(
            'cartesian', tuple(se3_to_xarm_pose(guard)), guard_speed,
            float(robot_cfg.get('reorient_acc_mm_s2', 150)),
            guard_radius if guard_radius > .01 else -1, '자세 유지 상승')
        return append(TransferRoute(
            name, T_pre, target, 1,
            (retreat, guard_command, replace(rise, speed=rise_speed), transfer), current))

    if preferred_route is not None:
        if not isinstance(preferred_route, TransferRoute):
            raise TypeError('preferred_route는 TransferRoute여야 합니다')
        if not np.allclose(preferred_route.pre, T_pre, atol=1e-8, rtol=0):
            raise RuntimeError('사전 선정한 복귀 경로와 pre-grasp 목표가 달라졌습니다')
        if drop_cfg.get('lift_orientation', 'upright') == 'grasp' and preferred_route.transfer_sign != 1:
            raise RuntimeError('파지 방향 유지 모드의 복귀 경로에 180° 대칭을 사용할 수 없습니다')
    search = bool(drop_cfg.get('route_search', False))
    corrections = _tilt_corrections(drop_cfg, dual_sign=len(signs) > 1) if search else ()
    yaw_offsets = _upright_yaw_offsets(drop_cfg) if search else ()
    minimum = _minimum_transfer_height(drop_cfg)
    if yaw_offsets and minimum is None:
        raise ValueError('upright_yaw_offsets_deg 탐색에는 명시적인 '
                         'drop.min_transfer_height_m가 필요합니다')
    step = float(drop_cfg.get('height_search_step_m', .02))
    if not np.isfinite(step) or step <= 0:
        raise ValueError('drop.height_search_step_m는 유한한 양수여야 합니다')
    nominal_height = max(float(T_lift[2, 3]), float(T_pre[2, 3]) + .05,
                         float(drop_cfg.get('via_height_m', .35)), minimum or 0.)
    heights = [('nominal', nominal_height)]
    if search and minimum is not None:
        lower_height = max(minimum, float(T_lift[2, 3]), float(T_pre[2, 3]) + .05)
        if lower_height < nominal_height - 1e-6:
            # Do not silently truncate a dense search: the nominal endpoint may
            # be the only feasible route. Reject unreasonable settings instead.
            interval_count = (nominal_height - lower_height) / step
            if not np.isfinite(interval_count) or interval_count > 63 + 1e-10:
                raise ValueError('상승 높이 후보가 64개를 초과합니다 — '
                                 'drop.height_search_step_m를 늘리거나 높이 범위를 줄이세요')
            intervals = max(1, int(np.ceil(interval_count - 1e-10)))
            heights = [('lower' if index == 0 else f'level_{index}',
                        lower_height + index * step) for index in range(intervals)]
            heights.append(('nominal', nominal_height))
    upright = (closest_upright_rotation(T_pre[:3, :3], R_home_tcp)
               if search else T_pre[:3, :3])
    has_tilt = not np.allclose(upright, T_pre[:3, :3], atol=1e-8, rtol=0)
    rotations = Slerp([0., 1.], Rotation.from_matrix(np.stack([T_pre[:3, :3], upright])))
    # Validate the search settings above even if the preferred route succeeds.
    # Generate alternatives only when the consumer rejects the preceding route.
    if preferred_route is not None:
        yield from append(replace(preferred_route, start=current))
    for height_name, height in heights:
        height_cfg = dict(drop_cfg, via_height_m=height)
        prefix = '' if height_name == 'nominal' else height_name + '_'
        for sign in signs:
            upper, radius = transfer_waypoint(T_pre, T_lift, height_cfg, R_home_tcp, sign)
            name = 'configured' if sign == transfer_sign else 'configured_symmetry'
            yield from append(TransferRoute(
                prefix + name, T_pre, upper, sign,
                transfer_commands(current, T_pre, upper, radius, robot_cfg, drop_cfg), current))
        if not search or not has_tilt:
            continue
        upper, radius = transfer_waypoint(T_pre, T_lift, height_cfg, R_home_tcp, transfer_sign)
        for fraction, name in corrections:
            yield from append_rotation(upper, radius, rotations(fraction).as_matrix(), prefix + name)
    # Exhaust the established height/tilt family before changing the heading.
    # These are small tool-z rotations about upright, never jaw-symmetry flips.
    if yaw_offsets:
        for height_name, height in heights:
            height_cfg = dict(drop_cfg, via_height_m=height)
            prefix = '' if height_name == 'nominal' else height_name + '_'
            upper, radius = transfer_waypoint(T_pre, T_lift, height_cfg, R_home_tcp, transfer_sign)
            for degrees in yaw_offsets:
                rotation = upright @ Rotation.from_euler('z', degrees, degrees=True).as_matrix()
                suffix = ('p' if degrees > 0 else 'm') + f'{abs(degrees):g}'
                yield from append_rotation(upper, radius, rotation, prefix + 'upright_yaw_' + suffix,
                                           rotation_floor_z=minimum)


def _tilt_corrections(drop_cfg, *, dual_sign=False):
    """Bounded orientation search along the shortest arc toward upright."""
    raw = drop_cfg.get('tilt_correction_fractions', [1.] if dual_sign else [.5, 1.])
    message = ('drop.tilt_correction_fractions는 중복 없는 숫자 최대 8개여야 하며, '
               '각 값은 0 < 값 <= 1이어야 합니다')
    if isinstance(raw, (str, bytes, Mapping)):
        raise ValueError(message)
    try:
        entries = iter(raw)
    except TypeError as exc:
        raise ValueError(message) from exc
    fractions = []
    for value in entries:
        if (len(fractions) >= 8 or isinstance(value, bool) or not isinstance(value, Real)
                or not np.isfinite(value) or not 0 < value <= 1 or value in fractions):
            raise ValueError(message)
        fractions.append(float(value))
    return tuple((value, 'upright' if value == 1 else 'half_tilt' if value == .5
                  else f'tilt_{value * 100:g}pct') for value in fractions)


def _upright_yaw_offsets(drop_cfg):
    """Read a bounded optional heading search; disabled by an empty iterable."""
    raw = drop_cfg.get('upright_yaw_offsets_deg', ())
    message = ('drop.upright_yaw_offsets_deg는 중복 없는 숫자 최대 8개여야 하며, '
               '각 값은 0 < 절댓값 <= 45도여야 합니다')
    if isinstance(raw, (str, bytes, Mapping)):
        raise ValueError(message)
    try:
        entries = iter(raw)
    except TypeError as exc:
        raise ValueError(message) from exc
    offsets = []
    for entry in entries:
        if (len(offsets) >= 8 or isinstance(entry, bool) or not isinstance(entry, Real)
                or not 0 < abs(entry) <= 45 or not np.isfinite(entry)):
            raise ValueError(message)
        value = float(entry)
        if value in offsets:
            raise ValueError(message)
        offsets.append(value)
    return tuple(offsets)


def _minimum_transfer_height(drop_cfg):
    """The operator supplies lateral clearance; do not infer it from the scene."""
    value = drop_cfg.get('min_transfer_height_m')
    if value is None:
        return None
    minimum = float(value)
    if not np.isfinite(minimum) or minimum <= 0:
        raise ValueError('drop.min_transfer_height_m는 null 또는 유한한 양수여야 합니다')
    return minimum


def _path_samples(start, target, cfg):
    step_mm = float(cfg.get('rise_ik_step_mm', 20))
    step_deg = float(cfg.get('rise_ik_step_deg', 5))
    if not np.isfinite([step_mm, step_deg]).all() or min(step_mm, step_deg) <= 0:
        raise ValueError('상승 IK 검사 간격은 유한한 양수여야 합니다')
    distance, angle = pose_delta(start, target)
    count = max(2, int(np.ceil(max(distance * 1000 / step_mm, angle / step_deg))))
    rotations = Slerp([0., 1.], Rotation.from_matrix(np.stack(
        [start[:3, :3], target[:3, :3]])))
    for index in range(1, count):
        fraction = index / count
        T = np.eye(4)
        T[:3, 3] = start[:3, 3] * (1 - fraction) + target[:3, 3] * fraction
        T[:3, :3] = rotations(fraction).as_matrix()
        yield fraction, T


def route_path_error(robot, route, robot_cfg, j7_limits=None, camera_up=None,
                     check=None, joint_samples=None, *, ik_cache=None):
    """Screen every Cartesian endpoint and interior, including the retreat.

    Returns geometric rejection text only. Malformed IK, transport failures and
    external check exceptions propagate; callers must also verify real state.
    """
    poses = [xarm_pose_to_se3(command.target) for command in route.commands
             if command.kind == 'cartesian']
    if len(route.commands) == 2:
        labels = ['단일 상승 경유점']
        if route.commands[-1].kind == 'cartesian':
            labels.append('릴리즈 TCP')
    else:
        labels = ['복귀 pre-grasp'] + ['상승 중간 경유점'] * (len(poses) - 2)
        labels += [f'상승 {route.transfer_sign:+d} 경유점']
        if route.commands[-1].kind == 'cartesian':
            labels[-1] = '릴리즈 TCP'
    if route.start is not None:
        poses.insert(0, route.start)
        labels.insert(0, '파지점')

    return cartesian_path_error(robot, poses, labels, robot_cfg, j7_limits,
                                camera_up, check, joint_samples, ik_cache=ik_cache)


def cartesian_path_error(robot, poses, labels, robot_cfg, j7_limits=None, camera_up=None,
                         check=None, joint_samples=None, *, ik_cache=None):
    """Share endpoint/interior IK screening for approach and transfer paths.

    The successful-query cache belongs to one unchanged stopped start state.
    Samples are independent IK solutions, not the controller's executed branch.
    """

    def evaluate(T, label):
        if check:
            check()
        if camera_up is not None:
            direction, min_updot = camera_up
            if float((T[:3, :3] @ direction)[2]) < min_updot:
                return f'카메라 하향 제한 ({label})'
        # Cache successful queries only; faults/rejections must retain their
        # current diagnostics. Callers discard this cache at the end of a plan
        # and verify the real start state before every new route.
        key = (tuple(T.ravel()), None if j7_limits is None else tuple(j7_limits))
        if ik_cache is not None and key in ik_cache:
            q = ik_cache[key].copy()
        else:
            try:
                q = tcp_ik_joints(robot, T, label, j7_limits)
            except _PathIKError as exc:
                return str(exc)
            if ik_cache is not None:
                ik_cache[key] = q.copy()
        if joint_samples is not None:
            joint_samples.append(q.copy())
        return None

    # Test the final orientation first to discard grossly infeasible routes
    # before doing all of their interior queries.
    for index in [len(poses) - 1, *range(len(poses) - 1)]:
        reason = evaluate(poses[index], labels[index])
        if reason:
            return reason
    for index, (start, target) in enumerate(zip(poses, poses[1:])):
        leg = f'{labels[index]}→{labels[index + 1]}'
        for fraction, T in _path_samples(start, target, robot_cfg):
            reason = evaluate(T, f'{leg} 경로 {fraction:.0%}, z={T[2, 3] * 1000:.1f}mm')
            if reason:
                return reason
    return None


def limit_cartesian_joint_rates(route, cfg, ik_cache, j7_limits=None, *, start_joints=None):
    if cfg.get('transfer_joint_speed_screen_deg_s') is None:
        return route
    commands, evidence = limit_cartesian_command_rates(
        route.start, route.commands, cfg, ik_cache, j7_limits, start_joints=start_joints,
        bound_first_speed=len(route.commands) == 2 and _is_axis_escape_route(route))
    return replace(route, commands=commands, joint_rate_screen=evidence)


def limit_cartesian_command_rates(start, commands, cfg, ik_cache, j7_limits=None, *,
                                 start_joints=None, bound_first_speed=False,
                                 rotation_aware=False):
    """Use the already queried IK samples to screen joint-rate amplification.

    This estimates |dq/ds| times a reachable TCP-speed envelope per interval.
    Known exact stops impose v² <= 2*a*distance from/to rest. Blended boundaries
    have unknown speed and are never treated as rest. Cap the speed ceiling at
    limit / |dq/ds| wherever this envelope exceeds the joint-rate budget. Keep
    acceleration: a velocity constraint alone does not require scaling a by s².
    Native preflight may still reduce both limits if this profile is rejected.
    For stopped approach legs, rotation_aware also models xArm's synchronized
    rotation clock: speed 1000 corresponds to 180 deg/s. Mixed approach reports
    on FW 2.7.1 exhibit this limit too. Their path progress is bounded by the
    slower of translation and rotation, not translation alone. This is an
    empirical timing model, not a documented mixed-motion firmware guarantee;
    do not extend it to blended corners or use it to skip native preflight.
    It is NOT the controller's timed/blended trajectory or its chosen redundant
    IK branch. Each segment has its own rate budget. All targets/radii remain
    identical; only offending segment limits decrease. Native checks still run
    on the resulting complete command chain, including blended connections.
    """
    limit = cfg.get('transfer_joint_speed_screen_deg_s')
    if limit is None:
        return tuple(commands), ()
    if isinstance(limit, bool) or not isinstance(limit, Real) or not np.isfinite(limit) or limit <= 0:
        raise ValueError('transfer_joint_speed_screen_deg_s는 유한한 양수여야 합니다')
    if start is None:
        raise PlanRejected('관절 속도 검사에 시작 자세가 필요합니다')

    working_commands = list(commands)
    ascent_speed_bound = None
    if bound_first_speed:
        # Execution starts stopped after grasp closure; pick preflight likewise
        # ends approach at an exact stop. Over this first straight ascent,
        # v^2 <= 2*a*L even with a nonzero exit speed. Do not screen an unreachable
        # ceiling and then needlessly reduce acceleration by the scale squared.
        # This bound never applies to a successor leg with unknown entry speed.
        first = working_commands[0]
        target = xarm_pose_to_se3(first.target)
        length_mm = float(np.linalg.norm(target[:3, 3] - start[:3, 3]) * 1000)
        if not np.isfinite(length_mm) or length_mm <= 0:
            raise PlanRejected('단일 상승 거리는 유한한 양수여야 합니다')
        ascent_speed_bound = float(np.sqrt(2 * first.acceleration * length_mm))
        working_commands[0] = replace(first, speed=min(first.speed, ascent_speed_bound))

    def joints(T):
        key = (tuple(T.ravel()), None if j7_limits is None else tuple(j7_limits))
        if key not in ik_cache:
            raise RuntimeError('관절 속도 검사에 필요한 경로 IK 표본이 없습니다')
        return np.asarray(ik_cache[key], dtype=float)

    previous = start
    q_previous = joints(previous) if start_joints is None else np.asarray(start_joints, dtype=float)
    rates, counts, paths, slopes, speed_caps = [], [], [], [], []
    previous_source = 'independent_ik' if start_joints is None else 'controller_reference_start'

    def evidence_sample(T, q, source):
        return dict(tcp_mm_rad=list(se3_to_xarm_pose(T)), joints_deg=q.tolist(),
                    joints_source=source)

    interval_bounds, stop_bounds, tcp_speed_ratios, rotation_angles = [], [], [], []
    for index, command in enumerate(working_commands):
        if command.kind != 'cartesian':
            rates.append(np.zeros(7))
            counts.append(0)
            paths.append(())
            interval_bounds.append(())
            stop_bounds.append((False, False))
            tcp_speed_ratios.append(1.)
            rotation_angles.append(0.)
            slopes.append(())
            speed_caps.append(command.speed)
            continue
        target = xarm_pose_to_se3(command.target)
        origin = previous[:3, 3].copy()
        length_mm = float(np.linalg.norm(target[:3, 3] - origin) * 1000)
        starts_stopped = index == 0 or working_commands[index - 1].radius < 0
        ends_stopped = command.radius < 0
        rotation_deg = pose_delta(previous, target)[1]
        tcp_speed_ratio = 1.
        if rotation_aware and starts_stopped and ends_stopped and length_mm > 1e-6:
            # For normalized progress u, u_dot <= min(v/L, .18*v/theta).
            # Hence actual TCP speed <= v * L / max(L, theta/.18). Keep
            # translational acceleration bounds in mm/s², not angular units.
            tcp_speed_ratio = length_mm / max(length_mm, rotation_deg / .18)
        if starts_stopped and ends_stopped and length_mm > 1e-6:
            # This command is an isolated phase, so its unreachable ceiling
            # need not throttle a connected successor. Preserve acceleration.
            command = replace(command, speed=min(
                command.speed, np.sqrt(command.acceleration * length_mm) / tcp_speed_ratio))
            working_commands[index] = command
        peak = np.zeros(7)
        speeds, interval_slopes = [], []
        speed_cap = command.speed
        path = [evidence_sample(previous, q_previous, previous_source)]
        samples = [T for _, T in _path_samples(previous, target, cfg)] + [target]
        for T in samples:
            q = joints(T)
            path.append(evidence_sample(T, q, 'independent_ik'))
            distance_mm = float(np.linalg.norm(T[:3, 3] - previous[:3, 3]) * 1000)
            delta = np.abs(q - q_previous)  # Never wrap away a cable turn / IK branch jump.
            speed = command.speed
            if starts_stopped:
                travelled = float(np.linalg.norm(T[:3, 3] - origin) * 1000)
                speed = min(speed, np.sqrt(2 * command.acceleration * travelled) / tcp_speed_ratio)
            if ends_stopped:
                remaining = float(np.linalg.norm(target[:3, 3] - previous[:3, 3]) * 1000)
                speed = min(speed, np.sqrt(2 * command.acceleration * remaining) / tcp_speed_ratio)
            speeds.append(float(speed))
            if distance_mm < 1e-6:
                if np.max(delta) > 1e-3:
                    raise PlanRejected('병진 거리 없는 관절 변화 — 선형 속도로 시간 산정 불가')
                slope = np.zeros(7)
            else:
                slope = delta / distance_mm * tcp_speed_ratio
            interval_slopes.append(slope)
            peak = np.maximum(peak, slope * speed)
            permitted_speed = float(limit) / max(float(np.max(slope)), 1e-12)
            if speed > permitted_speed:
                speed_cap = min(speed_cap, permitted_speed)
            previous, q_previous = T, q
            previous_source = 'independent_ik'
        rates.append(peak)
        counts.append(len(samples))
        paths.append(path)
        interval_bounds.append(speeds)
        stop_bounds.append((starts_stopped, ends_stopped))
        tcp_speed_ratios.append(tcp_speed_ratio)
        rotation_angles.append(rotation_deg)
        slopes.append(interval_slopes)
        speed_caps.append(speed_cap)

    scales = [min(1., float(limit) / max(float(np.max(rate)), 1e-12)) for rate in rates]
    # Peaks can occur anywhere along each segment. Adding neighbouring maxima
    # does not reconstruct the controller's corner velocity; applying that
    # penalty at both ends also compounds the middle segment's slowdown.
    # Screen each straight segment once, then preflight the complete chain.
    # Neither this estimate nor native preflight certifies the executed blend.
    if min(scales) < .1:
        # A severe branch jump/singularity should select another existing route,
        # not crawl indefinitely or change grasp geometry to force acceptance.
        # Prefer the independently rejected first leg even if a later leg is
        # worse: successors cannot repair this identical first-leg screen.
        index = 0 if scales[0] < .1 else int(np.argmin(scales))
        raise JointRateRejected(index, scales[index], int(np.argmax(rates[index])) + 1)
    accepted = tuple(replace(c, speed=cap) if cap < c.speed else c
                     for c, cap in zip(working_commands, speed_caps))
    limited_rates = [np.max(np.asarray(slope) * np.minimum(bounds, cap)[:, None], axis=0)
                     if len(slope) else np.zeros(7)
                     for slope, bounds, cap in zip(slopes, interval_bounds, speed_caps)]
    evidence = tuple(dict(command_index=i, label=c.label, sample_intervals=counts[i],
                          original_speed_ceiling_mm_s=commands[i].speed,
                          screened_speed_ceiling_mm_s=c.speed,
                          rest_start_speed_bound_mm_s=ascent_speed_bound if i == 0 else None,
                          starts_stopped=stop_bounds[i][0], ends_stopped=stop_bounds[i][1],
                          rotation_deg=rotation_angles[i],
                          tcp_speed_per_command_speed=tcp_speed_ratios[i],
                          interval_speed_bounds_mm_s=interval_bounds[i],
                          nominal_peak_deg_s=float(np.max(rates[i])),
                          limiting_joint=int(np.argmax(rates[i])) + 1,
                          speed_scale=accepted[i].speed / c.speed,
                          acceleration_preserved=True, planning_limit_deg_s=float(limit),
                          estimated_joint_rates_deg_s=limited_rates[i].tolist(),
                          path_samples=paths[i])
                     for i, c in enumerate(working_commands) if c.kind == 'cartesian')
    return accepted, evidence


def reorientation_speed(T_start, T_end, cfg):
    """Conservative translation-speed cap from required TCP rotation time.

    This is a path-average planning heuristic, not a joint velocity guarantee.
    Controller speed/singularity protection remains enabled.
    """
    distance, angle = pose_delta(T_start, T_end)
    speed = min(float(cfg["lift_speed_mm_s"]),
                float(cfg.get("reorient_speed_mm_s", 100)))
    angular_rate = float(cfg.get("reorient_angular_speed_deg_s", 30))
    if not np.isfinite([speed, angular_rate]).all() or min(speed, angular_rate) <= 0:
        raise RuntimeError("자세 전환 속도 설정은 유한한 양수여야 합니다")
    if angle > 1e-3:
        speed = min(speed, distance * 1000 * angular_rate / angle)
    if speed < 1:
        raise RuntimeError("자세 전환 거리가 회전량에 비해 너무 짧습니다")
    return speed, angle


def rise_path_error(robot, start, target, cfg, j7_limits=None, check=None, *, joint_samples=None):
    """Sample nominal straight rise + shortest rotation; return rejection reason.

    Feasibility screening only: SDK endpoint IK cannot certify the controller's
    blended trajectory, branch continuity, singularities or swept collisions.
    In particular, firmware 2.7.1 ignores the SDK's ref_angles parameter.
    """
    for fraction, T in _path_samples(start, target, cfg):
        if check:
            check()
        location = f"상승 경로 {fraction:.0%}, z={T[2, 3] * 1000:.1f}mm"
        try:
            joints = tcp_ik_joints(robot, T, location, j7_limits)
            if joint_samples is not None:
                joint_samples.append(joints)
        except _PathIKError as exc:
            return str(exc)
    return None


