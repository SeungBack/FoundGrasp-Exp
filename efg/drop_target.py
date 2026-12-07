"""Resolve the release TCP and explicit height change with controller FK/IK.

No motion, error clearing, local-model IK, or change to grasp geometry. The
resolved destination still goes through the transfer preflight.
"""
from copy import deepcopy
from numbers import Real

import numpy as np

from .se3 import pose_delta, xarm_pose_to_se3
from .transfer_plan import _require_stopped, cartesian_transfer_radius


def height_offset_mm(cfg):
    value = cfg.get('drop', {}).get('height_offset_mm', 0)
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError('drop.height_offset_mm는 유한한 0 이상의 mm 값이어야 합니다')
    if value and cfg.get('payload_check', {}).get('enabled', False):
        raise ValueError('릴리즈 높이 변경은 기존 자세의 payload_check 기준과 함께 사용할 수 없습니다')
    return float(value)


def _vector_reply(reply, size, label):
    code, values = reply
    try:
        values = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f'{label} 판독 오류') from exc
    if code != 0 or values.shape != (size,) or not np.isfinite(values).all():
        raise RuntimeError(f'{label} 실패 (code={code}, value={values})')
    return values


def _tcp(robot):
    value, _ = robot.get_tcp_pose()
    value = np.asarray(value, dtype=float)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise RuntimeError('릴리즈 높이 계산용 현재 TCP 판독 오류')
    return value


def resolve_drop_height(robot, cfg):
    """Return a private resolved config after home has stopped, before gripping.

    FK must agree with the current reported TCP; never add the tool offset a
    second time. FW 2.7.1 ignores IK ref_angles, so do not claim a seeded branch.
    Round-trip FK verifies the IK destination; native path checking is later.
    """
    offset = height_offset_mm(cfg)
    cartesian = cartesian_transfer_radius(cfg.get('drop', {})) > 0
    if not offset and not cartesian:
        return cfg
    # Runtime resolution is reusable only for the exact same joint destination.
    previous = cfg.get('drop', {}).get('height_resolution') or {}
    if (not offset and previous.get('target_joints_deg') == cfg['drop']['joints_deg']
            and previous.get('source') in ('controller_fk', 'controller_fk_ik')):
        return cfg
    _require_stopped(robot)
    start_joints = np.asarray(robot.get_joints_deg(), dtype=float)
    reference = np.asarray(cfg['drop']['joints_deg'], dtype=float)
    if any(q.shape != (7,) or not np.isfinite(q).all() for q in (start_joints, reference)):
        raise ValueError('릴리즈 높이 계산에는 유한한 7개 관절각이 필요합니다')

    def fk(joints):
        return _vector_reply(robot.arm.get_forward_kinematics(
            joints.tolist(), input_is_radian=False, return_is_radian=True), 6, '릴리즈 FK')

    measured = _tcp(robot)
    current_fk = xarm_pose_to_se3(fk(start_joints))
    position_error, angle_error = pose_delta(current_fk, measured)
    if position_error > .002 or angle_error > 1.:
        raise RuntimeError('릴리즈 FK와 현재 TCP 좌표 불일치 — 높이 변경 미적용')
    original_pose = fk(reference)
    target_pose = original_pose.copy()
    target_pose[2] += offset  # Base Z only; XY and orientation remain identical.
    target_joints = (_vector_reply(robot.arm.get_inverse_kinematics(
        target_pose.tolist(), input_is_radian=True, return_is_radian=False), 7, '릴리즈 IK')
        if offset else reference.copy())
    limits = cfg.get('selection', {}).get('j7_limit_deg')
    if limits is not None:
        bounds = np.asarray(limits, dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError('잘못된 J7 한계')
        if not bounds[0] <= target_joints[6] <= bounds[1]:
            raise RuntimeError(f'높인 릴리즈 J7 {target_joints[6]:.2f}° 제한 초과')
    solved_pose = fk(target_joints) if offset else original_pose.copy()
    position_error, angle_error = pose_delta(
        xarm_pose_to_se3(target_pose), xarm_pose_to_se3(solved_pose))
    if position_error > .001 or angle_error > .5:
        raise RuntimeError('높인 릴리즈 IK/FK 목표 불일치 — 높이 변경 미적용')
    _require_stopped(robot)
    actual = _tcp(robot)
    final_joints = np.asarray(robot.get_joints_deg(), dtype=float)
    pos, angle = pose_delta(measured, actual)
    if (final_joints.shape != (7,) or not np.isfinite(final_joints).all()
            or np.max(np.abs(final_joints - start_joints)) > .5 or pos > .002 or angle > 1.):
        raise RuntimeError('릴리즈 높이 계산 중 로봇 자세 변경 — 높이 변경 미적용')
    resolved = deepcopy(cfg)
    resolved['drop'].update(
        joints_deg=target_joints.tolist(), height_offset_mm=0,
        height_resolution=dict(
            requested_offset_mm=offset, reference_joints_deg=reference.tolist(),
            reference_tcp_mm_rad=original_pose.tolist(), target_tcp_mm_rad=target_pose.tolist(),
            solved_tcp_mm_rad=solved_pose.tolist(), target_joints_deg=target_joints.tolist(),
            source='controller_fk_ik' if offset else 'controller_fk', path_checked=False))
    return resolved
