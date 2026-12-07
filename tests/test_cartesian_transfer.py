"""Cartesian release and pre-motion fallback, using simulated controller I/O."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from efg import motion
from efg.motion_command import MotionCheckError
from efg.pick_plan import prepare_pick
from efg.se3 import xarm_pose_to_se3
from efg.transfer_plan import (prepare_transfer, transfer_route_candidates,
                               cartesian_transfer_radius)
from test_continuous_transfer import scene, actual_writes, run


@pytest.fixture
def cart(scene):
    s = scene
    s.drop.update(transfer_blend_radius_mm=0, cartesian_transfer_blend_radius_mm=10,
                  height_resolution=dict(source='controller_fk_ik',
                      target_joints_deg=list(s.drop['joints_deg']),
                      solved_tcp_mm_rad=[420., 250., 400., 0., 0., 0.]))
    s.release = xarm_pose_to_se3(s.drop['height_resolution']['solved_tcp_mm_rad'])
    return s


def prepare(s, **kwargs):
    return prepare_transfer(s.robot, s.pre, s.lift, s.cfg, s.drop,
                            j7_limits=(-89., 90.), **kwargs)


def test_release_pose_escape_and_clearance_preserved_with_stopped_fallback(cart):
    s = cart
    routes = transfer_route_candidates(s.start, s.pre, s.lift, s.cfg, s.drop, np.eye(3))
    continuous, stopped = routes
    assert continuous.name == 'configured_cartesian'
    assert [c.kind for c in continuous.commands] == ['cartesian'] * 3
    assert continuous.commands[0] == stopped.commands[0]
    np.testing.assert_array_equal(continuous.upper, stopped.upper)
    np.testing.assert_allclose(xarm_pose_to_se3(continuous.commands[-1].target), s.release)
    assert continuous.upper[2, 3] - continuous.commands[-2].radius / 1000 >= .35 - 1e-10
    assert stopped.commands[-2].radius == -1
    assert stopped.commands[-1].target == tuple(s.drop['joints_deg'])


def test_exact_checked_cartesian_commands_queue_without_upper_stop(cart, monkeypatch):
    s = cart
    plan = prepare(s)
    checked = list(s.writes)
    monkeypatch.setattr(motion, 'wait_tcp_stopped', Mock(side_effect=AssertionError('upper stop')))
    s.robot.get_tcp_pose.side_effect = lambda: (s.release if len(actual_writes(s)) == 3 else s.start, None)
    # Cartesian arrival may have a different redundant joint solution.
    s.robot.arm.get_servo_angle.return_value = 0, [0.] * 6 + [50.]
    metrics = {}
    assert run(s, plan, metrics=metrics)
    executed = actual_writes(s)
    assert len(executed) == 3
    for check, actual in zip(checked, executed):
        assert check[:2] == actual[:2]
        assert {k:v for k,v in check[2].items() if k != 'only_check_type'} == {
            k:v for k,v in actual[2].items() if k != 'only_check_type'}
    assert 'upper_confirm_s' not in metrics
    assert metrics['continuous_transfer_s'] >= s.drop['arrival_confirm_s']
    s.robot.arm.set_servo_angle.assert_not_called()


@pytest.mark.parametrize('fault', [False, True])
def test_single_ascent_executes_checked_two_command_chain_and_keeps_fault_guard(cart, monkeypatch, fault):
    from scipy.spatial.transform import Rotation

    s = cart
    for pose in (s.start, s.pre, s.lift):
        pose[:3, :3] = Rotation.from_euler('x', 180, degrees=True).as_matrix()
    s.drop.update(escape_path='approach_axis', route_search=True,
                  min_transfer_height_m=.25, lift_orientation='grasp')
    plan = prepare(s, escape_workspace=dict(workspace_x_m=[0., .6],
                   workspace_y_m=[-.6, .6], workspace_z_m=[0., .5], pre_grasp_offset_m=.1),
                   escape_check=lambda route: {'acceptable': True})
    assert plan.single_ascent and plan.continuous
    checked = list(s.writes)
    assert [c[2]['only_check_type'] for c in checked] == [1, 2]
    monkeypatch.setattr(motion, 'wait_tcp_stopped', Mock(side_effect=AssertionError('extra ascent stop')))
    s.robot.get_tcp_pose.side_effect = lambda: (s.release if len(actual_writes(s)) == 2 else s.start, None)
    if fault:
        s.robot.arm.get_err_warn_code.side_effect = lambda: (0, [24 if actual_writes(s) else 0, 0])
    assert run(s, plan) is (not fault)
    executed = actual_writes(s)
    assert len(executed) == (1 if fault else 2)
    for check, actual in zip(checked, executed):
        assert check[:2] == actual[:2]
        assert {k: v for k, v in check[2].items() if k != 'only_check_type'} == {
            k: v for k, v in actual[2].items() if k != 'only_check_type'}
    assert s.robot.stop_motion.call_count == int(fault)
    s.robot.arm.clean_error.assert_not_called()
    s.robot.arm.set_servo_angle.assert_not_called()


@pytest.mark.parametrize('bad', ['moving', 'pending', 'position', 'orientation', 'j7'])
def test_release_requires_tcp_pose_stopped_queue_and_joint_limit(cart, bad):
    s = cart
    plan = prepare(s)
    target = s.release.copy()
    if bad == 'position':
        target[0, 3] += .003
    if bad == 'orientation':
        from scipy.spatial.transform import Rotation
        target[:3, :3] = Rotation.from_euler('z', 2, degrees=True).as_matrix()
    s.robot.get_tcp_pose.side_effect = lambda: (target if len(actual_writes(s)) == 3 else s.start, None)
    if bad == 'moving':
        s.robot.arm.get_state.side_effect = lambda: (0, 1 if len(actual_writes(s)) == 3 else 2)
    if bad == 'pending':
        s.robot.arm.get_cmdnum.side_effect = lambda: (0, 1 if len(actual_writes(s)) == 3 else 0)
    if bad == 'j7':
        s.robot.arm.get_servo_angle.return_value = 0, [0.] * 6 + [91.]
    assert not run(s, plan)
    s.robot.stop_motion.assert_called_once()
    assert all(c[0] == 'cartesian' for c in actual_writes(s))


@pytest.mark.parametrize('failure', ['native_geometry', 'native_overspeed', 'interior_ik', 'release_j7'])
def test_unavailable_cartesian_path_falls_back_before_motion(cart, failure):
    s = cart
    if failure.startswith('native'):
        original = s.robot.arm.set_position.side_effect
        def reject(*args, **kwargs):
            original(*args, **kwargs)
            reject = args[1] > 0
            s.robot.arm.only_check_result = (24 if failure == 'native_overspeed' else 21) if reject else 0
            return 1 if reject else 0
        s.robot.arm.set_position.side_effect = reject
    elif failure == 'interior_ik':
        s.robot.flange_ik_joints_deg.side_effect = lambda T: None if -.1 < T[1, 3] < .1 else [0.] * 7
    else:
        s.robot.flange_ik_joints_deg.side_effect = lambda T: [0.] * 6 + [95. if T[1, 3] > 0 else 0.]
    plan = prepare(s)
    assert plan.route_name == 'configured'
    assert not plan.continuous
    assert plan.commands[-1].kind == 'joint'
    assert not actual_writes(s)


def test_transport_failure_is_not_a_fallback_signal(cart):
    s = cart
    s.robot.arm.set_position.side_effect = lambda *a, **kw: 9
    with pytest.raises(MotionCheckError):
        prepare(s)
    s.robot.arm.set_servo_angle.assert_not_called()


@pytest.mark.parametrize('failed', [1, 2, 3])
def test_partial_execution_fault_never_switches_to_joint_route(cart, failed):
    s = cart
    plan = prepare(s)
    s.writes.clear()
    def submit(*args, **kwargs):
        s.writes.append(('cartesian', args, kwargs))
        return 9 if len(s.writes) == failed else 0
    s.robot.arm.set_position.side_effect = submit
    s.robot.arm.get_err_warn_code.side_effect = lambda: (0, [31 if len(s.writes) == failed else 0, 0])
    s.robot.arm.get_c31_error_info.return_value = 0, [6, .143, 7.854]
    metrics = {}
    assert not run(s, plan, metrics=metrics)
    assert len(s.writes) == failed
    assert metrics['fault_snapshot']['error'] == 31
    s.robot.arm.set_servo_angle.assert_not_called()
    s.robot.arm.clean_error.assert_not_called()
    s.robot.stop_motion.assert_called_once()


def test_destination_below_lateral_floor_retains_original_route(cart):
    s = cart
    s.drop['height_resolution']['solved_tcp_mm_rad'][2] = 340.
    plan = prepare(s)
    assert not plan.continuous and plan.commands[-1].kind == 'joint'


def test_whole_pick_checks_cartesian_chain_then_rechecks_from_measured_grasp(cart):
    s = cart
    cfg = dict(robot=dict(s.cfg, travel_speed_mm_s=600, approach_speed_mm_s=300),
               drop=s.drop, selection={'j7_limit_deg': [-89., 90.]})
    sel = SimpleNamespace(T_tcp_grasp=s.start, T_tcp_pre=s.pre, T_tcp_lift=s.lift)
    pick = prepare_pick(s.robot, sel, cfg)
    assert len(s.writes) == 5
    assert all(c[0] == 'cartesian' for c in s.writes)
    route = pick.transfer_route
    plan = prepare(s, preferred_route=route)
    assert plan.route_name == route.name
    assert plan.nominal_commands == route.nominal_commands
    assert not actual_writes(s)


@pytest.mark.parametrize('change', ['missing', 'joints', 'height'])
def test_requires_resolution_for_the_current_joint_destination(cart, change):
    s = cart
    if change == 'missing':
        s.drop.pop('height_resolution')
    elif change == 'joints':
        s.drop['joints_deg'][0] += 1
    else:
        s.drop['height_offset_mm'] = 100
    with pytest.raises(ValueError, match='FK'):
        prepare(s)
    assert not s.writes


@pytest.mark.parametrize('value', [-1, True, float('nan')])
def test_invalid_cartesian_setting_rejected(value):
    with pytest.raises(ValueError):
        cartesian_transfer_radius({'cartesian_transfer_blend_radius_mm': value})
