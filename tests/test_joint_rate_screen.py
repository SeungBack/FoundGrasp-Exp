"""Rate screening changes command timing, never targets or blend radii."""
import numpy as np
import pytest

from efg.transfer_plan import (transfer_route_candidates, route_path_error,
                              limit_cartesian_joint_rates, limit_cartesian_command_rates,
                              cartesian_path_error)
from efg.motion_command import PlanRejected, MotionCommand
from test_cartesian_transfer import scene, cart, prepare, actual_writes, run


def sampled(s, slope):
    s.cfg['transfer_joint_speed_screen_deg_s'] = 144
    s.robot.flange_ik_joints_deg.side_effect = lambda T: [0, slope * (T[2, 3] - .1), 0, 0, 0, 0, 0]
    route = transfer_route_candidates(s.start, s.pre, s.lift, s.cfg, s.drop, np.eye(3))[0]
    cache = {}
    assert route_path_error(s.robot, route, s.cfg, ik_cache=cache) is None
    return route, cache


def test_amplified_joint_rate_retimes_connected_commands_without_new_ik(cart):
    s = cart
    s.cfg['retreat_speed_mm_s'] = 150
    route, cache = sampled(s, 500)
    calls = s.robot.flange_ik_joints_deg.call_count
    limited = limit_cartesian_joint_rates(route, s.cfg, cache)
    assert calls == s.robot.flange_ik_joints_deg.call_count
    # The first retreat stays below the rate budget. A faster neighbour must
    # not slow it, or apply a second penalty to the intervening rise.
    assert limited.commands[0] == route.commands[0]
    assert any(c.speed < n.speed for c, n in zip(limited.commands, route.commands))
    for c, n in zip(limited.commands, route.commands):
        assert (c.target, c.radius, c.kind) == (n.target, n.radius, n.kind)
        assert c.acceleration == n.acceleration
    rates = [np.array(r['estimated_joint_rates_deg_s']) for r in limited.joint_rate_screen]
    assert max(rates[1]) == pytest.approx(144)
    assert all(max(rate) <= 144 + 1e-8 for rate in rates)


def test_mild_path_keeps_original_command_limits(cart):
    route, cache = sampled(cart, 5)
    limited = limit_cartesian_joint_rates(route, cart.cfg, cache)
    assert limited.commands == route.commands


def test_severe_ik_branch_change_is_rejected_before_motion(cart):
    route, cache = sampled(cart, 100000)
    with pytest.raises(PlanRejected, match='증폭 과다'):
        limit_cartesian_joint_rates(route, cart.cfg, cache)
    assert not actual_writes(cart)


@pytest.mark.parametrize('native_overspeed', [False, True])
def test_measured_plan_executes_exact_screened_checked_commands(cart, native_overspeed):
    s = cart
    sampled(s, 500)
    # Keep the Cartesian candidate preferable in this command-identity test.
    # The companion policy itself is exercised in test_transfer_phase_choice.
    s.drop['joint_speed_deg_s'] = 1.
    write = s.robot.arm.set_position.side_effect
    rejected = False

    def check_then_write(*args, **kwargs):
        nonlocal rejected
        result = write(*args, **kwargs)
        s.robot.arm.only_check_result = 0
        if native_overspeed and not rejected and kwargs.get('only_check_type') == 3:
            rejected = True
            s.robot.arm.only_check_result = 24
            return 1
        return result

    s.robot.arm.set_position.side_effect = check_then_write
    plan = prepare(s)
    assert plan.continuous and plan.joint_rate_screen
    assert plan.speed_scale == (.8 if native_overspeed else 1.)
    # Planning may also check a slower joint companion. Use the last complete
    # Cartesian chain, rather than assuming the final checked chain was chosen.
    end = max(i for i, call in enumerate(s.writes)
              if call[0] == 'cartesian' and call[2].get('only_check_type') == 2)
    checked = s.writes[end - 2:end + 1]
    s.robot.get_tcp_pose.side_effect = lambda: (s.release if len(actual_writes(s)) == 3 else s.start, None)
    assert run(s, plan)
    assert len(checked) == len(actual_writes(s)) == len(plan.commands)
    for check, actual in zip(checked, actual_writes(s)):
        assert check[:2] == actual[:2]
        assert check[2]['speed'] == actual[2]['speed']
        assert check[2]['mvacc'] == actual[2]['mvacc']


def test_whole_pick_and_measured_plan_retime_from_original_limits(cart):
    from types import SimpleNamespace
    from efg.pick_plan import prepare_pick
    s = cart
    sampled(s, 500)
    s.drop['joint_speed_deg_s'] = 1.  # Isolate continuous-plan reuse from phase-choice policy.
    cfg = dict(robot=dict(s.cfg, travel_speed_mm_s=600, approach_speed_mm_s=300),
               drop=s.drop, selection={'j7_limit_deg': [-89., 90.]})
    pick = prepare_pick(s.robot, SimpleNamespace(T_tcp_grasp=s.start, T_tcp_pre=s.pre,
                                               T_tcp_lift=s.lift), cfg)
    plan = prepare(s, preferred_route=pick.transfer_route)
    assert plan.commands == pick.transfer_route.commands
    assert plan.nominal_commands == pick.transfer_route.nominal_commands
    assert plan.continuous


def sample_commands(commands, ik, cfg, **kwargs):
    from types import SimpleNamespace
    from efg.se3 import xarm_pose_to_se3
    robot = SimpleNamespace(T_flange_tcp=np.eye(4), flange_ik_joints_deg=ik)
    start = np.eye(4)
    poses = [start, *(xarm_pose_to_se3(c.target) for c in commands)]
    cache = {}
    assert cartesian_path_error(robot, poses, ['start'] + [c.label for c in commands],
                                cfg, ik_cache=cache) is None
    return limit_cartesian_command_rates(start, commands, cfg, cache,
                                        start_joints=np.zeros(7), **kwargs)


@pytest.mark.parametrize('change_at_end', [True, False])
def test_rate_budget_uses_braking_speed_at_end_but_peak_speed_in_middle(change_at_end):
    cfg = dict(transfer_joint_speed_screen_deg_s=144, rise_ik_step_mm=20)
    command = MotionCommand('cartesian', (200, 0, 0, 0, 0, 0), 1000, 500, -1, 'travel')
    threshold = .199 if change_at_end else .099
    def ik(T):
        return np.array([16. if T[0, 3] > threshold else 0.] + [0.] * 6)
    accepted, rates = sample_commands((command,), ik, cfg)
    if change_at_end:
        # Last 20 mm: max speed sqrt(2*500*20), so 16 deg/20 mm stays below144.
        assert accepted[0].acceleration == 500
        assert accepted[0].speed == pytest.approx(np.sqrt(500 * 200))
        assert rates[0]['speed_scale'] == 1.
    else:
        assert accepted[0].acceleration == 500
        assert accepted[0].speed == pytest.approx(180)
        assert max(rates[0]['estimated_joint_rates_deg_s']) == pytest.approx(144)
    assert accepted[0].target == command.target and accepted[0].radius == command.radius


def test_blended_middle_leg_does_not_assume_zero_entry_or_exit_speed():
    cfg = dict(transfer_joint_speed_screen_deg_s=144, rise_ik_step_mm=20)
    commands = tuple(MotionCommand('cartesian', (x, 0, 0, 0, 0, 0), 1000, 500,
                                   -1 if x == 300 else 10, 'travel') for x in (100, 200, 300))
    ik = lambda T: np.array([200 * max(0., T[0, 3] - .1)] + [0.] * 6)
    accepted, rates = sample_commands(commands, ik, cfg)
    assert not rates[1]['starts_stopped'] and not rates[1]['ends_stopped']
    assert accepted[1].speed == pytest.approx(720)
    assert accepted[1].acceleration == 500


def test_rotation_dominated_approach_uses_both_clocks_and_keeps_contact_profile():
    from scipy.spatial.transform import Rotation
    cfg = dict(transfer_joint_speed_screen_deg_s=144, rise_ik_step_mm=20, rise_ik_step_deg=5)
    yaw = np.radians(107)
    commands = (MotionCommand('cartesian', (160, 0, 0, 0, 0, yaw), 1000, 2160, -1, 'pre'),
                MotionCommand('cartesian', (260, 0, 0, 0, 0, yaw), 200, 600, -1, 'grasp'))
    def ik(T):
        return np.array([0.] * 6 + [Rotation.from_matrix(T[:3, :3]).as_euler('xyz', degrees=True)[2]])
    accepted, rates = sample_commands(commands, ik, cfg, rotation_aware=True)
    # q7 follows yaw, so the 144 deg/s budget permits command speed 800.
    # Treating 800 as actual mm/s would instead throttle this 107° turn twice.
    assert accepted[0].speed == pytest.approx(800)
    assert accepted[0].acceleration == 2160
    assert rates[0]['tcp_speed_per_command_speed'] == pytest.approx(160 * .18 / 107)
    assert max(rates[0]['estimated_joint_rates_deg_s']) == pytest.approx(144)
    assert accepted[1] == commands[1]
    assert [(c.target, c.radius) for c in accepted] == [(c.target, c.radius) for c in commands]


@pytest.mark.parametrize('yaw,radius', [(0., -1), (np.radians(100), 10)])
def test_rotation_model_does_not_relax_translation_or_blended_paths(yaw, radius):
    cfg = dict(transfer_joint_speed_screen_deg_s=144, rise_ik_step_mm=20, rise_ik_step_deg=5)
    c = MotionCommand('cartesian', (160, 0, 0, 0, 0, yaw), 1000, 2160, radius, 'pre')
    ik = lambda T: np.array([1000 * T[0, 3]] + [0.] * 6)
    old, _ = sample_commands((c,), ik, cfg)
    new, rates = sample_commands((c,), ik, cfg, rotation_aware=True)
    assert new == old
    assert rates[0]['tcp_speed_per_command_speed'] == 1.


def test_rotation_model_still_rejects_severe_ik_discontinuity():
    cfg = dict(transfer_joint_speed_screen_deg_s=144, rise_ik_step_mm=20, rise_ik_step_deg=5)
    c = MotionCommand('cartesian', (160, 0, 0, 0, 0, np.radians(100)), 1000, 2160, -1, 'pre')
    ik = lambda T: np.array([180. if T[0, 3] > .08 else 0.] + [0.] * 6)
    with pytest.raises(PlanRejected, match='증폭 과다'):
        sample_commands((c,), ik, cfg, rotation_aware=True)
