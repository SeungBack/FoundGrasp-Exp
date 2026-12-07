"""Offline contracts for the opt-in straight-axis escape candidate."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from efg.se3 import se3_to_xarm_pose
from efg.transfer_plan import (limit_cartesian_joint_rates, prepare_transfer,
                               route_path_error, transfer_route_candidates)


@pytest.fixture
def scene():
    grasp = np.eye(4)
    grasp[:3, :3] = Rotation.from_euler('xyz', [180, 10, 0], degrees=True).as_matrix()
    grasp[:3, 3] = [.4, -.1, .02]
    pre = grasp.copy()
    pre[:3, 3] -= grasp[:3, 2] * .1
    lift = grasp.copy()
    lift[2, 3] += .1
    release = grasp.copy()
    release[:3, 3] = [.44, .258, .3435]
    robot_cfg = dict(lift_speed_mm_s=1000, retreat_speed_mm_s=150,
                     lift_acc_mm_s2=300, reorient_speed_mm_s=1000,
                     reorient_acc_mm_s2=1800, first_retreat_blend_radius_mm=10,
                     transfer_joint_speed_screen_deg_s=144)
    drop = dict(escape_path='approach_axis', lift_orientation='grasp', route_search=True,
                min_transfer_height_m=.25, via_height_m=.35,
                transfer_clearance_margin_mm=10, transfer_blend_radius_mm=0,
                cartesian_transfer_blend_radius_mm=10, joints_deg=[0.] * 7,
                joint_speed_deg_s=180, height_offset_mm=0,
                height_resolution=dict(source='controller_fk', target_joints_deg=[0.] * 7,
                                       solved_tcp_mm_rad=list(se3_to_xarm_pose(release))))
    workspace = dict(workspace_x_m=[.15, .6], workspace_y_m=[-.35, .35],
                     workspace_z_m=[-.01, .35], pre_grasp_offset_m=.1)
    robot = SimpleNamespace(
        T_flange_tcp=np.eye(4), R_home_tcp=grasp[:3, :3],
        get_tcp_pose=Mock(return_value=(grasp, None)),
        get_joints_deg=Mock(return_value=np.zeros(7)),
        flange_ik_joints_deg=Mock(return_value=np.zeros(7)), arm=Mock())
    robot.arm.get_state.return_value = 0, 2
    robot.arm.get_cmdnum.return_value = 0, 0
    robot.arm.get_err_warn_code.return_value = 0, [0, 0]
    robot.arm.mode = 0
    robot.arm.version_number = [2, 7, 1]
    robot.arm.only_check_result = 0
    robot.arm.set_position.return_value = 0
    robot.arm.set_servo_angle.return_value = 0
    return SimpleNamespace(grasp=grasp, pre=pre, lift=lift, release=release,
                           robot_cfg=robot_cfg, drop=drop, workspace=workspace, robot=robot)


def routes(scene, *, current=None, drop=None, workspace=None, preferred=None):
    return transfer_route_candidates(
        scene.grasp if current is None else current, scene.pre, scene.lift,
        scene.robot_cfg, scene.drop if drop is None else drop, scene.robot.R_home_tcp,
        escape_workspace=scene.workspace if workspace is None else workspace,
        preferred_route=preferred)


def test_axis_candidate_merges_ascent_with_same_path_and_initial_acceleration(scene):
    candidates = routes(scene)
    axis = candidates[0]
    vertical = routes(scene, drop=dict(scene.drop, escape_path='vertical'))[0]
    assert axis.name == 'lower_configured_axis_cartesian'
    assert len(axis.commands) == 2
    assert axis.commands[0].target[:3] == pytest.approx(axis.upper[:3, 3] * 1000)
    assert axis.commands[-1] == vertical.commands[-1]
    assert axis.upper[2, 3] == vertical.upper[2, 3]
    np.testing.assert_array_equal(axis.pre, scene.pre)
    np.testing.assert_allclose(axis.upper[:3, :3], scene.grasp[:3, :3])
    np.testing.assert_allclose(np.cross(axis.pre[:3, 3] - axis.start[:3, 3],
                                        axis.upper[:3, 3] - axis.pre[:3, 3]), 0, atol=1e-14)
    assert {round(r.upper[2, 3], 9) for r in candidates if '_axis' in r.name} == {.26}
    # Every established higher/orientation alternative remains available.
    assert [r for r in candidates if '_axis' not in r.name][0].name == vertical.name
    assert axis.commands[0].speed == vertical.commands[1].speed
    assert axis.commands[0].acceleration == min(c.acceleration for c in vertical.commands[:2])
    assert axis.commands[0].speed > vertical.commands[0].speed
    assert [c.radius for c in axis.commands] == [c.radius for c in vertical.commands[1:]]


def test_straight_connection_preserves_explicit_stop_and_orientation_correction(scene):
    scene.robot_cfg['first_retreat_blend_radius_mm'] = 0
    assert routes(scene)[0].commands[0].radius == -1
    assert len(routes(scene)[0].commands) == 3
    scene.robot_cfg['first_retreat_blend_radius_mm'] = 10
    original = routes(scene)[0]
    assert len(original.commands) == 2
    actual = scene.grasp.copy()
    actual[:3, :3] = Rotation.from_euler('z', .1, degrees=True).as_matrix() @ actual[:3, :3]
    # A measured orientation correction must retain its separate first leg.
    rebound = routes(scene, current=actual, preferred=original)[0]
    assert len(rebound.commands) == 3
    assert rebound.commands[0].radius == 10


def test_native_retiming_checks_and_scales_the_actual_merged_chain(scene):
    from efg.motion_command import preflight_with_retiming, common_cartesian_limits

    commands = routes(scene)[0].commands
    rejected = []

    def submit(*args, **kwargs):
        if args == commands[1].target and not rejected:
            rejected.append(True)
            scene.robot.arm.only_check_result = 24
            return 1
        scene.robot.arm.only_check_result = 0
        return 0

    scene.robot.arm.set_position.side_effect = submit
    accepted, scale = preflight_with_retiming(scene.robot.arm, commands, check_start=Mock())
    assert scale == .8
    for old, new in zip(common_cartesian_limits(commands), accepted):
        assert new.speed == pytest.approx(old.speed * .8)
        assert new.acceleration == pytest.approx(old.acceleration * .64)
        assert new.target == old.target and new.radius == old.radius


@pytest.mark.parametrize('invalid', ['workspace', 'offset_missing', 'short', 'off_axis', 'rotation'])
def test_invalid_axis_geometry_uses_existing_candidates_without_extending_sideways(scene, invalid):
    current = scene.grasp.copy()
    workspace = dict(scene.workspace)
    if invalid == 'workspace':
        workspace['workspace_x_m'] = [.15, .43]  # pre fits; extended upper does not.
    elif invalid == 'offset_missing':
        workspace.pop('pre_grasp_offset_m')
    elif invalid == 'short':
        current[:3, 3] += (scene.pre[:3, 3] - current[:3, 3]) * .95
    elif invalid == 'off_axis':
        current[1, 3] += .003
    else:
        current[:3, :3] = Rotation.from_euler('z', 2, degrees=True).as_matrix() @ current[:3, :3]
    candidates = routes(scene, current=current, workspace=workspace)
    assert candidates[0].name == 'lower_configured_cartesian'
    assert not any('_axis' in r.name for r in candidates)


def test_preferred_axis_is_rebuilt_from_actual_start_and_keeps_original_command_limits(scene):
    original = routes(scene)[0]
    previously_retimed = replace(original, commands=tuple(
        replace(c, speed=c.speed * .8, acceleration=c.acceleration * .64) for c in original.commands))
    actual = scene.grasp.copy()
    actual[0, 3] += .001
    rebound = routes(scene, current=actual, preferred=previously_retimed)[0]
    assert rebound.name == original.name
    assert rebound.upper[0, 3] != original.upper[0, 3]
    np.testing.assert_allclose(np.cross(rebound.pre[:3, 3] - actual[:3, 3],
                                        rebound.upper[:3, 3] - rebound.pre[:3, 3]), 0, atol=1e-14)
    assert rebound.commands[0] == replace(original.nominal_commands[0],
                                         target=tuple(se3_to_xarm_pose(rebound.upper)))
    assert rebound.commands[-1] == original.nominal_commands[-1]
    assert rebound.upper[2, 3] == original.upper[2, 3]


@pytest.mark.parametrize('failure', [None, 'native_rejection', 'actual_fault'])
def test_preferred_joint_mode_gets_fresh_checks_before_other_modes(scene, failure):
    from efg.motion_command import MotionCommand, PlanRejected
    original = routes(scene)[0]
    commands = (replace(original.commands[0], radius=-1),
                MotionCommand('joint', (0.,) * 7, 180, 420, -1, 'transfer'))
    preferred = replace(original, name=original.name.removesuffix('_cartesian'),
                        commands=commands, nominal_commands=commands,
                        phase_choice={'selected': 'stopped_joint'})
    actual = scene.grasp.copy()
    actual[0, 3] += .001
    scene.robot.get_tcp_pose.return_value = actual, None
    writes = []
    def cartesian(*args, **kwargs):
        writes.append(('cartesian', args, kwargs))
        scene.robot.arm.only_check_result = 0
        return 0
    def joint(**kwargs):
        writes.append(('joint', (), kwargs))
        if failure:
            scene.robot.arm.only_check_result = 21
            if failure == 'actual_fault':
                scene.robot.arm.get_err_warn_code.return_value = 0, [31, 0]
            return 1
        scene.robot.arm.only_check_result = 0
        return 0
    scene.robot.arm.set_position.side_effect = cartesian
    scene.robot.arm.set_servo_angle.side_effect = joint
    def prepare():
        return prepare_transfer(scene.robot, scene.pre, scene.lift, scene.robot_cfg, scene.drop,
                                preferred_route=preferred, escape_workspace=scene.workspace,
                                escape_check=lambda route: {'acceptable': True})
    if failure == 'actual_fault':
        with pytest.raises(RuntimeError) as caught:
            prepare()
        assert not isinstance(caught.value, PlanRejected)
        assert len(writes) == 2
    else:
        plan = prepare()
        assert plan.commands[-1].kind == ('cartesian' if failure else 'joint')
        if not failure:
            assert len(writes) == 2  # no discarded release-mode comparison
        else:
            assert any(k == 'cartesian' and w['only_check_type'] == 2 for k, _, w in writes)
    assert [k for k, _, _ in writes[:2]] == ['cartesian', 'joint']
    assert [w['only_check_type'] for _, _, w in writes[:2]] == [1, 2]
    assert writes[0][1] != original.commands[0].target  # rebuilt from actual start
    assert all(w['only_check_type'] > 0 for _, _, w in writes)


def test_ik_rejection_of_axis_candidate_never_submits_it_for_execution(scene):
    scene.robot.flange_ik_joints_deg.side_effect = (
        lambda target: None if target[0, 3] > .435 and target[2, 3] < .27 else np.zeros(7))
    plan = prepare_transfer(scene.robot, scene.pre, scene.lift, scene.robot_cfg, scene.drop,
                            escape_workspace=scene.workspace,
                            escape_check=lambda route: {'acceptable': True})
    # The timing comparison may choose the existing joint-release companion;
    # either execution mode must retain the established, non-axis ascent.
    assert plan.route_name.removesuffix('_cartesian') == 'lower_configured'
    assert any('axis' in rejection for rejection in plan.rejections)
    for call in scene.robot.arm.mock_calls:
        if call[0] in ('set_position', 'set_servo_angle'):
            assert call.kwargs['only_check_type'] in (1, 2, 3)


def test_rate_evidence_saves_actual_start_and_cached_ik_without_new_queries(scene):
    route = routes(scene)[0]
    cache = {}
    assert route_path_error(scene.robot, route, scene.robot_cfg, ik_cache=cache) is None
    count = scene.robot.flange_ik_joints_deg.call_count
    actual = np.array([.5, 0., 0., 0., 0., 0., 0.])
    limited = limit_cartesian_joint_rates(route, scene.robot_cfg, cache, start_joints=actual)
    assert scene.robot.flange_ik_joints_deg.call_count == count
    first = limited.joint_rate_screen[0]['path_samples']
    assert first[0]['joints_source'] == 'controller_reference_start'
    assert first[0]['joints_deg'] == actual.tolist()
    assert all(sample['joints_source'] == 'independent_ik' for sample in first[1:])
    for segment in limited.joint_rate_screen:
        assert len(segment['path_samples']) == segment['sample_intervals'] + 1
        assert all(len(sample['tcp_mm_rad']) == 6 for sample in segment['path_samples'])


def test_single_ascent_rate_screen_uses_reachable_speed_without_needless_acceleration_loss(scene):
    route = routes(scene)[0]
    cache = {}
    # 0.35 degrees/mm would reject 1000 mm/s, but stays below144 deg/s
    # at the acceleration-bounded peak of this roughly244mm ascent.
    origin = scene.grasp[:3, 3]
    scene.robot.flange_ik_joints_deg.side_effect = lambda T: np.r_[
        .35 * np.linalg.norm(T[:3, 3] - origin) * 1000, np.zeros(6)]
    assert route_path_error(scene.robot, route, scene.robot_cfg, ik_cache=cache) is None
    limited = limit_cartesian_joint_rates(route, scene.robot_cfg, cache)
    distance = np.linalg.norm(route.upper[:3, 3] - origin) * 1000
    assert limited.commands[0].speed == pytest.approx(np.sqrt(2 * 300 * distance))
    assert limited.commands[0].acceleration == 300
    assert limited.nominal_commands == route.nominal_commands
    assert limited.joint_rate_screen[0]['speed_scale'] == 1
    assert limited.joint_rate_screen[0]['original_speed_ceiling_mm_s'] == 1000
    assert limited.joint_rate_screen[1]['rest_start_speed_bound_mm_s'] is None
    assert limited.joint_rate_screen[1]['screened_speed_ceiling_mm_s'] == route.commands[1].speed


@pytest.mark.parametrize('observation', [None, {'acceptable': False, 'reason': 'new observed obstacle'}])
def test_missing_or_rejected_scene_keeps_established_path_before_any_motion(scene, observation):
    plan = prepare_transfer(
        scene.robot, scene.pre, scene.lift, scene.robot_cfg, scene.drop,
        escape_workspace=scene.workspace,
        escape_check=None if observation is None else lambda route: observation)
    assert plan.route_name.removesuffix('_cartesian') == 'lower_configured'
    assert any('axis' in text for text in plan.rejections)
    assert all(call.kwargs['only_check_type'] > 0 for call in scene.robot.arm.set_position.call_args_list)


def test_whole_pick_and_measured_transfer_both_check_the_new_axis_scene(scene):
    from efg.pick_plan import prepare_pick
    checked = []

    def inspect(route):
        checked.append(route.upper.copy())
        return {'acceptable': True, 'supported': True, 'new_observed_voxels': 0}

    cfg = dict(robot=dict(scene.robot_cfg, travel_speed_mm_s=1000, approach_speed_mm_s=200),
               selection=scene.workspace, drop=scene.drop)
    selected = SimpleNamespace(T_tcp_grasp=scene.grasp, T_tcp_pre=scene.pre, T_tcp_lift=scene.lift)
    pick = prepare_pick(scene.robot, selected, cfg, escape_check=inspect)
    actual = scene.grasp.copy()
    actual[0, 3] += .001
    scene.robot.get_tcp_pose.return_value = actual, None
    plan = prepare_transfer(
        scene.robot, scene.pre, scene.lift, scene.robot_cfg, scene.drop,
        preferred_route=pick.transfer_route, escape_workspace=scene.workspace, escape_check=inspect)
    assert len(checked) == 2
    assert not np.array_equal(checked[0], checked[1])
    assert plan.escape_evidence['new_observed_voxels'] == 0
    assert plan.route_name.removesuffix('_cartesian').endswith('_axis')
    assert all(call.kwargs['only_check_type'] > 0 for call in scene.robot.arm.set_position.call_args_list)
