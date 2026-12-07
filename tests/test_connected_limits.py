"""Connected motion limits: checked values must also be the submitted values."""
from dataclasses import replace
from unittest.mock import Mock

import pytest

from efg.motion_command import (MotionCommand, cartesian_phases, common_cartesian_limits,
                                preflight_commands, preflight_with_retiming,
                                require_common_cartesian_limits, approach_commands)
from test_continuous_transfer import scene, prepare, actual_writes, run


def cart(speed, acceleration, radius, x=1):
    return MotionCommand('cartesian', (x, 0, 0, 0, 0, 0), speed, acceleration, radius, 'test')


def test_native_retiming_checks_and_returns_same_common_limits_with_geometry_unchanged():
    original = (cart(310, 192, 10), cart(82, 12, -1, x=2))
    arm = Mock(version_number=[2, 7, 1], only_check_result=0)
    calls = []

    def submit(*args, **kwargs):
        calls.append((args, kwargs))
        arm.only_check_result = 24 if len(calls) == 2 else 0
        return int(arm.only_check_result != 0)

    arm.set_position.side_effect = submit
    accepted, scale = preflight_with_retiming(arm, original, check_start=Mock())
    assert scale == .8
    assert len(calls) == 4
    for before, command, (args, kwargs) in zip(original, accepted, calls[-2:]):
        assert command.target == before.target == args
        assert command.radius == before.radius == kwargs['radius']
        assert command.speed == pytest.approx(82 * .8) == kwargs['speed']
        assert command.acceleration == pytest.approx(12 * .64) == kwargs['mvacc']
    assert [c[1]['only_check_type'] for c in calls] == [1, 2, 1, 2]


def test_exact_stop_zero_radius_and_joint_units_define_separate_groups():
    joint = MotionCommand('joint', (0,) * 7, 90, 120, -1, 'joint')
    commands = (cart(800, 2000, 0), cart(160, 600, -1),
                cart(390, 300, 10), cart(1000, 1800, -1), joint,
                cart(500, 800, 0), joint)
    assert cartesian_phases(commands) == ((0, 1), (2, 3), (5,))
    compiled = common_cartesian_limits(commands)
    assert [(c.speed, c.acceleration) for c in compiled] == [
        (160, 600), (160, 600), (390, 300), (390, 300), (90, 120), (500, 800), (90, 120)]
    assert common_cartesian_limits(compiled) == compiled


@pytest.mark.parametrize('changed', ['speed', 'acceleration'])
def test_direct_native_check_rejects_uncompiled_commands_before_any_write(changed):
    first = cart(300, 200, 10)
    second = replace(first, radius=-1, **{changed: 100})
    arm = Mock(version_number=[2, 7, 1], only_check_result=0)
    with pytest.raises(RuntimeError, match='공통 상한'):
        preflight_commands(arm, (first, second))
    arm.set_position.assert_not_called()
    require_common_cartesian_limits(common_cartesian_limits((first, second)))


def test_stale_prepared_transfer_is_rejected_before_execution(scene):
    plan = prepare(scene)
    commands = (replace(plan.commands[0], speed=plan.commands[0].speed / 2), *plan.commands[1:])
    assert not run(scene, replace(plan, commands=commands))
    assert actual_writes(scene) == []
    scene.robot.stop_motion.assert_called_once()


@pytest.mark.parametrize('rejected_index', [0, 1])
def test_travel_and_contact_retime_independently_with_same_targets(rejected_index):
    import numpy as np
    start, pre, grasp = (np.eye(4) for _ in range(3))
    start[2, 3], pre[2, 3], grasp[2, 3] = .5, .2, .1
    cfg = dict(travel_speed_mm_s=1000, travel_acc_mm_s2=2160,
               approach_speed_mm_s=200, approach_acc_mm_s2=600, pregrasp_blend_radius_mm=10)
    commands = approach_commands(start, pre, grasp, cfg)
    assert [(c.speed, c.acceleration, c.radius) for c in commands] == [
        (1000, 2160, -1), (200, 600, -1)]
    assert commands[0].target[:3] == (0, 0, 200)
    assert commands[1].target[:3] == (0, 0, 100)
    arm = Mock(version_number=[2, 7, 1], only_check_result=0)
    calls = []

    def submit(*args, **kwargs):
        calls.append((args, kwargs))
        arm.only_check_result = 24 if len(calls) == rejected_index + 1 else 0
        return int(arm.only_check_result != 0)

    arm.set_position.side_effect = submit
    accepted, scale = preflight_with_retiming(arm, commands, check_start=Mock())
    assert scale == .8
    assert accepted[1 - rejected_index] == commands[1 - rejected_index]
    assert accepted[rejected_index].speed == commands[rejected_index].speed * .8
    for command, (args, kwargs) in zip(accepted, calls[-2:]):
        assert args == command.target
        assert (kwargs['speed'], kwargs['mvacc'], kwargs['radius']) == (
            command.speed, command.acceleration, command.radius)
