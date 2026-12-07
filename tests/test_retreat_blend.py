"""Isolated first retreat corner; no inference, native IK, or real motion."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from efg.config import load_config
from efg.motion_command import approach_commands
from efg.transfer_plan import transfer_route_candidates, transfer_commands


def test_integrated_profile_keeps_grasp_contract_and_bounds_the_run(tmp_path):
    from efg.experiment_runner import RunnerController

    cfg = load_config('configs/base.yaml')
    ctl = RunnerController(cfg, tmp_path, lambda *a, **kw: None)
    for index in range(10):
        assert not ctl.should_stop
        ctl.begin()
        ctl.complete('success', 'synthetic_only', executed=True)
    assert ctl.should_stop and ctl.reason == 'max_attempts'


@pytest.mark.parametrize('tilt', [0, 11.38, 17.06, 25])
def test_every_route_preserves_later_guards_targets_and_limits(tilt):
    baseline = load_config(overrides=['robot.first_retreat_blend_radius_mm=0'])
    trial = load_config('configs/base.yaml')
    grasp = np.eye(4)
    grasp[:3,:3] = Rotation.from_euler('xyz', [180., tilt, 0.], degrees=True).as_matrix()
    grasp[:3,3] = [.526, -.163, .045]
    pre = grasp.copy()
    pre[:3,3] -= .1 * grasp[:3,2]
    lift = grasp.copy()
    lift[2,3] += .1
    home_rotation = Rotation.from_euler('x', 180., degrees=True).as_matrix()
    before, after = [transfer_route_candidates(grasp, pre, lift, c['robot'], c['drop'],
                                             home_rotation) for c in (baseline, trial)]
    assert len(before) == len(after) > 1
    for old, new in zip(before, after):
        assert old.name == new.name
        np.testing.assert_array_equal(old.pre, new.pre)
        np.testing.assert_array_equal(old.upper, new.upper)
        assert old.commands[0].radius == -1
        assert 0 < new.commands[0].radius <= 10
        assert replace(old.commands[0], radius=new.commands[0].radius) == new.commands[0]
        assert old.commands[1:] == new.commands[1:]
        assert all(command.radius == -1 for command in new.commands[1:])
    assert approach_commands(lift, pre, grasp, baseline['robot']) == approach_commands(
        lift, pre, grasp, trial['robot'])


@pytest.mark.parametrize('radius', [-1, float('nan'), float('inf')])
def test_invalid_first_retreat_override_is_not_ignored(radius):
    cfg = load_config('configs/base.yaml')
    cfg['robot']['first_retreat_blend_radius_mm'] = radius
    with pytest.raises(RuntimeError, match='블렌딩'):
        transfer_commands(np.eye(4), np.eye(4), np.eye(4), 0, cfg['robot'], cfg['drop'])
