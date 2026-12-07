"""Order same-upper options by time; never execute an unchecked option."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from efg.motion_command import MotionCancelled, MotionCheckError, MotionCommand, common_cartesian_limits
from efg.se3 import se3_to_xarm_pose, xarm_pose_to_se3
import efg.transfer_plan as planning


@pytest.fixture
def scene(monkeypatch):
    start = np.eye(4)
    start[:3, 3] = [.4, .25, .1]
    pre = start.copy()
    pre[2, 3] = .2
    upper = pre.copy()
    upper[2, 3] = .35
    release = upper.copy()
    release[:3, 3] = [.35, -.25, .35]
    nominal = (
        MotionCommand('cartesian', tuple(se3_to_xarm_pose(upper)), 1000, 300, 10, '연속 상승'),
        MotionCommand('cartesian', tuple(se3_to_xarm_pose(release)), 1000, 1800, -1, 'Cartesian 이송'))
    commands = (replace(nominal[0], speed=350), replace(nominal[1], speed=100, acceleration=18))
    candidate = planning.TransferRoute('configured_axis_cartesian', pre, upper, 1,
                                       commands, start, nominal)
    limits = (-89., 90.)
    upper_key = (tuple(xarm_pose_to_se3(commands[0].target).ravel()), limits)
    cache = {upper_key: np.zeros(7)}
    drop = dict(joints_deg=[30., 10., -20., 30., 0., 20., 0.],
                joint_speed_deg_s=180., joint_acc_deg_s2=420., transfer_confirm_s=.05)
    path = Mock(return_value=None)

    def limit(companion, *args, **kwargs):
        return replace(companion, commands=(replace(companion.commands[0], speed=350),
                                             companion.commands[-1]))

    rates = Mock(side_effect=limit)
    monkeypatch.setattr(planning, 'route_path_error', path)
    monkeypatch.setattr(planning, 'limit_cartesian_joint_rates', rates)
    native_calls = []
    guard = Mock()

    def native(arm, commands, *, check_start, check=None):
        if check:
            check()
        check_start()
        native_calls.append(tuple(commands))
        return common_cartesian_limits(commands), 1.

    def choose(route=candidate, **kwargs):
        return planning.choose_transfer_phase(
            SimpleNamespace(arm=object()), route, {}, drop, cache, limits,
            check_start=guard, preflight=native, release_j7_limits=limits, **kwargs)

    return SimpleNamespace(route=candidate, nominal=nominal, drop=drop, cache=cache,
                           limits=limits, path=path, rates=rates, calls=native_calls,
                           guard=guard, native=native, choose=choose)


def test_slow_release_selects_one_checked_companion_without_degrading_its_ascent(scene):
    chosen, accepted, _ = scene.choose()
    assert len(scene.calls) == 1
    assert scene.path.call_count == scene.rates.call_count == 1
    assert chosen.name == 'configured_axis'
    assert chosen.phase_choice['selected'] == 'stopped_joint'
    assert chosen.commands[-1].kind == 'joint'
    assert chosen.nominal_commands[0].speed == 1000
    assert chosen.nominal_commands[0].acceleration == 300
    assert accepted[0].speed == 350
    assert accepted[0].acceleration == 300
    assert accepted[0].radius == -1
    assert accepted[0].target == scene.route.commands[0].target
    assert accepted[-1].target == tuple(scene.drop['joints_deg'])
    estimates = chosen.phase_choice['estimates']
    assert estimates['stopped_joint']['total_s'] < estimates['continuous_cartesian']['total_s']
    assert estimates['stopped_joint']['upper_confirm_s'] == .05


def test_equal_profiles_do_not_evaluate_a_companion(scene):
    commands = (scene.route.commands[0], replace(scene.nominal[1], speed=350, acceleration=300))
    route = replace(scene.route, commands=commands)
    chosen, accepted, _ = scene.choose(route)
    assert chosen.commands[-1].kind == 'cartesian'
    assert chosen.phase_choice is None
    assert len(scene.calls) == 1
    scene.path.assert_not_called()
    scene.rates.assert_not_called()


@pytest.mark.parametrize('limiting_profile', ['speed', 'acceleration'])
def test_single_ascent_penalty_on_release_also_compares_the_same_upper(scene, limiting_profile):
    first = scene.route.commands[0]
    release = replace(scene.nominal[1], speed=first.speed, acceleration=first.acceleration)
    release = (replace(release, speed=1000) if limiting_profile == 'speed'
               else replace(release, acceleration=1800))
    route = replace(scene.route, commands=(first, release))
    chosen, accepted, _ = scene.choose(route)
    assert len(scene.calls) == 1
    assert chosen.phase_choice['trigger'] == 'ascent_limits_reduce_release'
    assert chosen.phase_choice['selected'] == 'stopped_joint'
    assert accepted[0].target == first.target
    assert accepted[0].acceleration == first.acceleration
    assert accepted[-1].target == tuple(scene.drop['joints_deg'])


def test_legacy_slow_retreat_does_not_force_long_release_to_same_speed(scene):
    pre = MotionCommand('cartesian', tuple(se3_to_xarm_pose(scene.route.pre)),
                        150, 300, 10, '복귀')
    upper = replace(scene.nominal[0], speed=500, acceleration=1800, label='상승')
    release = replace(scene.nominal[1], speed=600)
    commands = (pre, upper, release)
    route = replace(scene.route, name='configured_cartesian', commands=commands,
                    nominal_commands=commands)
    scene.rates.side_effect = lambda companion, *args, **kwargs: companion
    chosen, accepted, _ = scene.choose(route)
    assert len(scene.calls) == 1
    assert chosen.phase_choice['trigger'] == 'ascent_limits_reduce_release'
    assert chosen.phase_choice['selected'] == 'stopped_joint'
    assert accepted[0] == pre
    assert accepted[1].target == upper.target
    assert accepted[1].radius == -1
    assert accepted[-1].kind == 'joint'


def test_companion_is_not_selected_when_its_accepted_estimate_is_slower(scene):
    scene.drop['joint_speed_deg_s'] = 1.
    chosen, _, _ = scene.choose()
    assert len(scene.calls) == 1
    assert chosen.commands[-1].kind == 'cartesian'
    assert chosen.phase_choice['selected'] == 'continuous_cartesian'


def test_selected_companion_receives_the_whole_pick_prefix(scene):
    prefix = (MotionCommand('cartesian', (400, 250, 100, 0, 0, 0), 160, 384, -1, '접근'),)
    chosen, accepted, _ = scene.choose(prefix_commands=prefix)
    assert all(chain[:1] == prefix for chain in scene.calls)
    assert accepted[:1] == prefix
    assert chosen.commands[-1].kind == 'joint'


@pytest.mark.parametrize('prefer_companion', [False, True])
def test_selected_cartesian_path_owns_the_displayed_ik_samples(scene, prefer_companion):
    primary_samples = [np.array([0.] * 6 + [70.])]
    companion_samples = [np.array([0.] * 6 + [20.])]

    def path(*args, joint_samples, **kwargs):
        joint_samples.extend(companion_samples)
        return None

    scene.path.side_effect = path
    if not prefer_companion:
        scene.drop['joint_speed_deg_s'] = 1.
    selected_samples = list(primary_samples)
    scene.choose(joint_samples=selected_samples)
    expected = companion_samples if prefer_companion else primary_samples
    np.testing.assert_array_equal(selected_samples, expected)


def test_companion_ik_rejection_keeps_accepted_primary_without_another_search(scene):
    scene.path.return_value = 'IK 불가 (상방)'
    chosen, _, _ = scene.choose()
    assert len(scene.calls) == 1
    assert chosen.commands[-1].kind == 'cartesian'
    assert chosen.phase_choice['companion_rejection'] == 'IK 불가 (상방)'
    scene.rates.assert_not_called()


@pytest.mark.parametrize('failure', ['path', 'transport', 'cancel'])
def test_companion_native_failure_is_bounded_and_only_path_rejection_is_usable(scene, failure):
    error = (MotionCheckError('companion native rejected', command_index=1,
                              code=1, result=23 if failure == 'path' else None)
             if failure != 'cancel' else MotionCancelled('operator stop'))
    calls = 0

    def native(*args, **kwargs):
        nonlocal calls
        calls += 1
        if args[1][-1].kind == 'joint':
            raise error
        return scene.native(*args, **kwargs)

    def choose():
        return planning.choose_transfer_phase(
            SimpleNamespace(arm=object()), scene.route, {}, scene.drop, scene.cache,
            scene.limits, check_start=scene.guard, preflight=native)

    if failure == 'path':
        chosen, _, _ = choose()
        assert chosen.commands[-1].kind == 'cartesian'
        assert 'companion native rejected' in chosen.phase_choice['companion_rejection']
    else:
        with pytest.raises(type(error)) as caught:
            choose()
        assert caught.value is error
    assert calls == (2 if failure == 'path' else 1)


def test_both_native_rejections_return_to_outer_route_search(scene):
    error = MotionCheckError('native rejected', command_index=0, code=1, result=24)
    native = Mock(side_effect=error)
    with pytest.raises(MotionCheckError) as caught:
        planning.choose_transfer_phase(
            SimpleNamespace(arm=object()), scene.route, {}, scene.drop, scene.cache,
            scene.limits, check_start=scene.guard, preflight=native)
    assert caught.value is error
    assert native.call_count == 2


def test_native_retiming_of_fast_option_triggers_check_of_other_option(scene):
    prefix = (MotionCommand('cartesian', (400, 250, 100, 0, 0, 0), 160, 384, -1, 'approach'),)
    def native(arm, commands, **kwargs):
        accepted, scale = scene.native(arm, commands, **kwargs)
        if commands[-1].kind == 'joint':
            accepted = (*accepted[:-1], replace(accepted[-1], speed=.1))
        return accepted, scale
    chosen, accepted, _ = planning.choose_transfer_phase(
        SimpleNamespace(arm=object()), scene.route, {}, scene.drop, scene.cache,
        scene.limits, check_start=scene.guard, preflight=native, prefix_commands=prefix)
    assert len(scene.calls) == 2
    assert all(chain[:1] == prefix for chain in scene.calls)
    assert accepted[:1] == prefix
    assert chosen.commands[-1].kind == 'cartesian'
    assert chosen.phase_choice['native_checked'] == ['stopped_joint', 'continuous_cartesian']


def test_actual_start_is_checked_again_after_native_acceptance(scene):
    # Guard before companion IK, guard inside fake native, final guard.
    scene.guard.side_effect = [None, None, RuntimeError('actual start changed')]
    with pytest.raises(RuntimeError, match='actual start changed'):
        scene.choose()
    assert len(scene.calls) == 1


def test_a_later_stopped_phase_does_not_trigger_a_first_phase_companion(scene):
    commands = (replace(scene.route.commands[0], radius=-1), scene.route.commands[1])
    # The production iterator only creates Cartesian final destinations with
    # upper blending; use a lightweight route replacement to verify the guard
    # against a disconnected first phase nevertheless.
    route = replace(scene.route, commands=commands,
                    nominal_commands=(replace(scene.nominal[0], radius=-1), scene.nominal[1]))
    chosen, _, _ = scene.choose(route)
    assert len(scene.calls) == 1
    assert chosen.phase_choice is None
    scene.path.assert_not_called()
