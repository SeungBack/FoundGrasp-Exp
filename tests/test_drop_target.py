"""Controller replies only: never connects to hardware or sends motion."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from efg.config import load_config
from efg.drop_target import height_offset_mm, resolve_drop_height
from efg.se3 import xarm_pose_to_se3
from efg.transfer_plan import transfer_commands


@pytest.fixture
def setup():
    cfg = load_config('configs/base.yaml', overrides=['drop.height_offset_mm=100'])
    arm = Mock(mode=0)
    arm.get_state.return_value = (0, 2)
    arm.get_cmdnum.return_value = (0, 0)
    arm.get_err_warn_code.return_value = (0, [0, 0])
    current = [284., -205., 388., 3.12, .02, .3]
    reference = [442., 257., 246., 3.11, .01, .31]
    raised = [442., 257., 346., 3.11, .01, .31]
    arm.get_forward_kinematics.side_effect = [(0, current), (0, reference), (0, raised)]
    target = [17., 0., 12., 60., -1., 96., 31.]
    arm.get_inverse_kinematics.return_value = (0, target)
    robot = SimpleNamespace(arm=arm,
        get_joints_deg=Mock(return_value=cfg['robot']['home_joints_deg']),
        get_tcp_pose=Mock(return_value=(xarm_pose_to_se3(current), current)))
    return SimpleNamespace(robot=robot, cfg=cfg, current=current, reference=reference,
                           raised=raised, target=target)


def test_resolves_only_base_z_and_uses_existing_joint_transfer(setup):
    p = setup
    original = deepcopy(p.cfg)
    resolved = resolve_drop_height(p.robot, p.cfg)
    assert p.cfg == original
    assert resolved['drop']['joints_deg'] == p.target
    assert resolved['drop']['height_offset_mm'] == 0
    p.robot.arm.get_inverse_kinematics.assert_called_once_with(
        p.raised, input_is_radian=True, return_is_radian=False)
    # FK already includes TCP. No second 197 mm offset; no unsupported FW seed.
    log = resolved['drop']['height_resolution']
    assert log['reference_tcp_mm_rad'] == p.reference
    assert log['requested_offset_mm'] == 100
    assert log['path_checked'] is False
    poses = [np.eye(4) for _ in range(3)]
    for pose, z in zip(poses, [.04, .14, .26]):
        pose[2, 3] = z
    old = transfer_commands(*poses, 0, p.cfg['robot'], p.cfg['drop'])
    new = transfer_commands(*poses, 0, resolved['robot'], resolved['drop'])
    assert old[:2] == new[:2]
    assert new[-1].target == tuple(p.target)
    assert new[-1].speed == old[-1].speed
    assert new[-1].acceleration == old[-1].acceleration
    assert new[-1].radius == old[-1].radius == -1
    # Resolution is idempotent and all controller calls were queries.
    calls = list(p.robot.arm.mock_calls)
    assert resolve_drop_height(p.robot, resolved) is resolved
    assert p.robot.arm.mock_calls == calls
    assert all(c[0].startswith('get_') for c in calls)


def test_zero_height_offset_never_queries_or_changes_drop():
    cfg = load_config(overrides=['drop.height_offset_mm=0', 'drop.cartesian_transfer_blend_radius_mm=0'])
    robot = Mock()
    assert resolve_drop_height(robot, cfg) is cfg
    assert not robot.mock_calls


def test_cartesian_release_without_height_change_uses_fk_without_ik(setup):
    p = setup
    p.cfg['drop']['height_offset_mm'] = 0
    resolved = resolve_drop_height(p.robot, p.cfg)
    assert resolved['drop']['joints_deg'] == p.cfg['drop']['joints_deg']
    assert resolved['drop']['height_resolution']['solved_tcp_mm_rad'] == p.reference
    assert resolved['drop']['height_resolution']['source'] == 'controller_fk'
    p.robot.arm.get_inverse_kinematics.assert_not_called()
    assert all(c[0].startswith('get_') for c in p.robot.arm.mock_calls)


@pytest.mark.parametrize('value', [-1, float('nan'), float('inf'), True, '100', None])
def test_rejects_invalid_offsets_before_queries(value):
    with pytest.raises(ValueError):
        height_offset_mm({'drop': {'height_offset_mm': value}})


@pytest.mark.parametrize('fault', ['fk_error', 'flange_instead_of_tcp', 'ik_error',
                                  'invalid_ik', 'wrong_target', 'j7', 'robot_moved', 'c31'])
def test_failures_never_fall_back_to_original_low_release(setup, fault):
    p = setup
    original = deepcopy(p.cfg)
    arm = p.robot.arm
    if fault == 'fk_error':
        arm.get_forward_kinematics.side_effect = [(10, [])]
    elif fault == 'flange_instead_of_tcp':
        arm.get_forward_kinematics.side_effect = [(0, [284, -205, 585, 3.12, .02, .3])]
    elif fault == 'ik_error':
        arm.get_inverse_kinematics.return_value = (10, [])
    elif fault == 'invalid_ik':
        arm.get_inverse_kinematics.return_value = (0, [float('nan')] * 7)
    elif fault == 'wrong_target':
        arm.get_forward_kinematics.side_effect = [(0, p.current), (0, p.reference), (0, p.reference)]
    elif fault == 'j7':
        arm.get_inverse_kinematics.return_value = (0, [0.] * 6 + [100.])
    elif fault == 'robot_moved':
        p.robot.get_joints_deg.side_effect = [p.cfg['robot']['home_joints_deg'], [0.] * 7]
    elif fault == 'c31':
        arm.get_err_warn_code.return_value = (0, [31, 0])
    with pytest.raises(RuntimeError):
        resolve_drop_height(p.robot, p.cfg)
    assert p.cfg == original
    assert all(c[0].startswith('get_') for c in arm.mock_calls)


def test_pose_specific_payload_check_cannot_use_old_baseline(setup):
    setup.cfg['payload_check']['enabled'] = True
    with pytest.raises(ValueError, match='payload_check'):
        resolve_drop_height(setup.robot, setup.cfg)
    assert not setup.robot.arm.mock_calls
