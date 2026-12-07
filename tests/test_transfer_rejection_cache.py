"""Reuse only an identified first-leg rejection at one guarded planning start."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from efg.motion_command import MotionCancelled, MotionCommand, PlanRejected
from efg.se3 import se3_to_xarm_pose, xarm_pose_to_se3
import efg.transfer_plan as planning


def route(name, *, height=.35, speed=150., acceleration=300., radius=5.):
    start = np.eye(4)
    start[2, 3] = .1
    pre = start.copy()
    pre[2, 3] = .2
    upper = pre.copy()
    upper[2, 3] = height
    commands = (
        MotionCommand('cartesian', tuple(se3_to_xarm_pose(pre)),
                      speed, acceleration, radius, '복귀'),
        MotionCommand('cartesian', tuple(se3_to_xarm_pose(upper)), 1000, 1800, -1, '상승'),
        MotionCommand('joint', (0.,) * 7, 100, 200, -1, '이송'),
    )
    return planning.TransferRoute(name, pre, upper, 1, commands, start)


def setup(monkeypatch, routes, screen):
    first = routes[0]
    arm = SimpleNamespace(mode=0, state=2, get_cmdnum=lambda: (0, 0),
                          get_err_warn_code=lambda: (0, [0, 0]))
    arm.get_state = lambda: (0, arm.state)
    robot = SimpleNamespace(
        arm=arm, T_flange_tcp=np.eye(4), R_home_tcp=np.eye(3),
        get_tcp_pose=lambda: (first.start.copy(), None),
        get_joints_deg=lambda: np.zeros(7),
        flange_ik_joints_deg=lambda _: np.zeros(7))
    path_check = Mock(return_value=None)
    rate_check = Mock(side_effect=screen)
    monkeypatch.setattr(planning, 'iter_transfer_route_candidates', lambda *a, **kw: iter(routes))
    monkeypatch.setattr(planning, 'route_path_error', path_check)
    monkeypatch.setattr(planning, 'limit_cartesian_joint_rates', rate_check)
    monkeypatch.setattr(planning, 'preflight_with_retiming',
                        lambda arm, commands, **kw: (commands, 1.))

    def prepare(**kwargs):
        return planning.prepare_transfer(
            robot, first.pre, first.upper,
            {'lift_speed_mm_s': 150., 'transfer_joint_speed_screen_deg_s': 144.},
            {}, j7_limits=(-89., 90.), **kwargs)

    return SimpleNamespace(robot=robot, path=path_check, rate=rate_check, prepare=prepare)


def test_rate_error_identifies_first_leg_even_when_a_later_leg_is_worse():
    candidate = route('candidate')
    cfg = {'rise_ik_step_mm': 20., 'rise_ik_step_deg': 5.,
           'transfer_joint_speed_screen_deg_s': 144.}
    limits = (-89., 90.)
    cache = {}
    previous = candidate.start
    for command in candidate.commands:
        if command.kind != 'cartesian':
            continue
        target = xarm_pose_to_se3(command.target)
        samples = [previous, *[T for _, T in planning._path_samples(previous, target, cfg)], target]
        for pose in samples:
            z = pose[2, 3]
            q = np.zeros(7)
            q[0] = 10000 * (z - .1) if z <= .2 else 1000 + 50000 * (z - .2)
            cache[(tuple(pose.ravel()), limits)] = q
        previous = target

    with pytest.raises(planning.JointRateRejected) as caught:
        planning.limit_cartesian_joint_rates(candidate, cfg, cache, limits,
                                             start_joints=np.zeros(7))
    assert caught.value.command_index == 0
    assert caught.value.required_scale == pytest.approx(.096)
    assert caught.value.limiting_joint == 1


@pytest.mark.parametrize('changed', [dict(speed=100.), dict(acceleration=200.), dict(radius=3.)])
def test_identical_rejection_skips_full_path_but_changed_limits_still_get_checked(monkeypatch, changed):
    original = route('first')
    repeated = route('different_upper', height=.4)
    alternative = route('different_first_limits', **changed)

    def screen(candidate, *args, **kwargs):
        if candidate.nominal_commands[0] == original.nominal_commands[0]:
            raise planning.JointRateRejected(0, .05, 2)
        return candidate

    state = setup(monkeypatch, [original, repeated, alternative], screen)
    result = state.prepare()
    assert state.path.call_count == state.rate.call_count == 2
    assert result.route_name == 'different_first_limits'
    assert result.planning_diagnostics == dict(
        routes_considered=3, routes_checked=2, skipped_same_first_leg=1,
        memoized_first_legs=1, skipped_native_retreat=0)


@pytest.mark.parametrize('error', [PlanRejected('generic rejection'),
                                 planning.JointRateRejected(1, .02, 4)])
def test_unidentified_or_later_leg_failures_do_not_prune_an_alternative(monkeypatch, error):
    calls = 0

    def screen(candidate, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise error
        return candidate

    state = setup(monkeypatch, [route('first'), route('next', height=.4)], screen)
    result = state.prepare()
    assert state.path.call_count == state.rate.call_count == 2
    assert result.planning_diagnostics['skipped_same_first_leg'] == 0


def test_a_different_single_ascent_geometry_is_checked(monkeypatch):
    candidates = []
    for name, height in [('first_axis', .35), ('next_axis', .4)]:
        base = route(name, height=height)
        commands = (replace(base.commands[1], acceleration=300, label='연속 상승'),
                    base.commands[2])
        candidates.append(replace(base, commands=commands, nominal_commands=commands))
    calls = 0

    def screen(candidate, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise planning.JointRateRejected(0, .02, 2)
        return candidate

    state = setup(monkeypatch, candidates, screen)
    result = state.prepare(escape_check=lambda _: {'acceptable': True})
    assert state.path.call_count == state.rate.call_count == 2
    assert result.route_name == 'next_axis'
    assert result.planning_diagnostics['skipped_same_first_leg'] == 0


def test_ik_path_failure_does_not_prune_an_alternative_with_the_same_first_leg(monkeypatch):
    state = setup(monkeypatch, [route('first'), route('next', height=.4)],
                  lambda candidate, *a, **kw: candidate)
    state.path.side_effect = ['IK 불가 (뒤쪽 경로)', None]
    result = state.prepare()
    assert state.path.call_count == 2
    assert state.rate.call_count == 1
    assert result.planning_diagnostics['memoized_first_legs'] == 0


def test_transport_error_propagates_without_trying_or_memoizing_an_alternative(monkeypatch):
    error = RuntimeError('IK transport disconnected')
    state = setup(monkeypatch, [route('first'), route('next', height=.4)],
                  lambda *a, **kw: (_ for _ in ()).throw(error))
    with pytest.raises(RuntimeError) as caught:
        state.prepare()
    assert caught.value is error
    assert state.path.call_count == state.rate.call_count == 1


@pytest.mark.parametrize('interruption', ['fault', 'user_stop'])
def test_stop_and_actual_state_are_checked_before_a_cache_hit(monkeypatch, interruption):
    routes = [route('first'), route('same_first', height=.4)]
    state = setup(monkeypatch, routes,
                  lambda *a, **kw: (_ for _ in ()).throw(planning.JointRateRejected(0, .02, 2)))
    stop = False

    def generate(*args, **kwargs):
        nonlocal stop
        yield routes[0]
        if interruption == 'fault':
            state.robot.arm.state = 4
        else:
            stop = True
        yield routes[1]

    def check():
        if stop:
            raise MotionCancelled('operator stop')

    monkeypatch.setattr(planning, 'iter_transfer_route_candidates', generate)
    with pytest.raises((RuntimeError, MotionCancelled)):
        state.prepare(check=check)
    assert state.path.call_count == state.rate.call_count == 1


def test_exhaustion_reports_reuse_and_does_not_reuse_it_on_another_planning_call(monkeypatch):
    state = setup(monkeypatch, [route('first'), route('same_first', height=.4)],
                  lambda *a, **kw: (_ for _ in ()).throw(planning.JointRateRejected(0, .02, 2)))
    for _ in range(2):
        with pytest.raises(PlanRejected) as caught:
            state.prepare()
        assert caught.value.planning_diagnostics['skipped_same_first_leg'] == 1
        assert caught.value.planning_diagnostics['routes_checked'] == 1
        assert len(caught.value.rejections) == 1
        assert '동일 첫 구간 기각 재사용 1개' in str(caught.value)
    assert state.path.call_count == state.rate.call_count == 2
