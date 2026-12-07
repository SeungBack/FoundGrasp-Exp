"""Measured-volume regressions; synthetic scenes, no hardware access."""
import copy
from dataclasses import replace

import numpy as np
import pytest

from efg.execution_geometry import ExecutionScene, FingerGeometry, commanded_gap
from efg.motion_command import PlanRejected
from efg.selection import SelectedGrasp


@pytest.fixture
def cfg():
    return dict(gripper=dict(tip_length_mm=80., finger_width_mm=25.,
                            finger_thickness_mm=6., pad_thickness_mm=1.,
                            stroke_mm=120., pre_open_margin_mm=0.),
                execution_collision=dict(voxel_size_m=.003, clearance_m=.003,
                                         min_points=3, insertion_policy='reject'),
                floor_limit=dict(min_insertion_m=.010))


def candidate(width=.04, insertion=.06, reference=.02):
    t = np.eye(4)
    t[2, 3] = .5
    pre = t.copy(); pre[2, 3] -= .1
    lift = pre.copy()
    return SelectedGrasp(0, 1., width, width, 1, t, pre, lift,
                         np.array([0., 0., .5-insertion]), reference_insertion_m=reference)


def patch(y=.023, z=-.04):
    return np.array([[x, y, .5+z+d] for x in (-.0045, -.0015, .0015, .0045)
                     for d in (-.0045, -.0015, .0015, .0045)])


def scene(cfg, points, camera=None):
    # Observed background keeps an otherwise empty test corridor valid.
    background = patch() + [.3, .3, .1]
    return ExecutionScene(np.vstack([background, points]),
                          np.eye(4) if camera is None else camera, cfg)


def test_final_command_catches_obstacle_missed_at_predicted_tip(cfg):
    check = scene(cfg, patch(z=-.02))
    final = candidate()
    old_tip = final.T_tcp_grasp.copy(); old_tip[2, 3] -= .05
    old_pre = final.T_tcp_pre.copy(); old_pre[2, 3] -= .05
    predicted = replace(final, T_tcp_grasp=old_tip, T_tcp_pre=old_pre)
    assert check.inspect(predicted)['clear']
    with pytest.raises(PlanRejected, match='실물 핑거'):
        check.prepare(final)


def test_grasp_object_inside_open_gap_is_not_an_obstacle(cfg):
    result = scene(cfg, patch(y=0.)).prepare(candidate())
    assert result.execution_geometry['clear']
    assert result.execution_geometry['backoff_m'] == 0.


@pytest.mark.parametrize('insertion,reference', [(.07, .02), (.03, .025)])
@pytest.mark.parametrize('radius', [0., 20.])
def test_report_keeps_overlapping_goal_and_plans_without_relabelling_clear(cfg, insertion, reference, radius):
    cfg['execution_collision']['insertion_policy'] = 'report'
    cfg['robot'] = dict(pregrasp_blend_radius_mm=radius)
    original = candidate(insertion=insertion, reference=reference)
    original.pick_plan = object()
    original.j7_range_deg = (-20., 20.)
    check = scene(cfg, patch(z=-.04))
    snapshot = copy.deepcopy(original)
    result = check.prepare(original)
    for key in ('T_tcp_grasp', 'T_tcp_pre', 'T_tcp_lift', 'p_base'):
        np.testing.assert_array_equal(getattr(result, key), getattr(snapshot, key))
        np.testing.assert_array_equal(getattr(original, key), getattr(snapshot, key))
    assert result.pick_plan is original.pick_plan
    assert result.j7_range_deg == original.j7_range_deg
    assert result.open_width_m == original.open_width_m
    assert result.closing_sign == original.closing_sign
    assert result.reference_insertion_m == reference
    assert original.execution_geometry is None
    info = result.execution_geometry
    assert info['policy'] == 'report' and info['enforced'] is False
    assert info['configured_pregrasp_blend_radius_mm'] == radius
    assert info['blended_entry_modeled'] is False
    assert info['clear'] is False and info['finger_occupied_voxels'] >= 3
    assert info['required_backoff_m'] > 0. and info['backoff_m'] == 0.
    assert info['executed_insertion_m'] == pytest.approx(insertion)
    assert check.prepare(result).execution_geometry == info
    # Explicit enforcement still rejects the same overlapping target.
    check.policy = 'reject'
    with pytest.raises(PlanRejected, match='실물 핑거'):
        check.prepare(original)


def test_straight_sweep_checks_between_pre_and_final_fingers(cfg):
    check = scene(cfg, patch(z=-.12))
    assert not check.inspect(candidate())['clear']


def test_real_breadth_and_metal_plus_pad_are_used(cfg):
    # 11 mm from centre: outside legacy 20 mm breadth, inside measured 25 mm.
    points = patch(y=.026) + [.011, 0, 0]
    assert not scene(cfg, points).inspect(candidate())['clear']
    assert FingerGeometry.from_config(cfg).thickness == pytest.approx(.007)


def test_isolated_speckle_does_not_reject(cfg):
    check = scene(cfg, np.array([[0., .023, .46]]))
    assert check.inspect(candidate())['clear']


def test_trim_rechecks_and_preserves_predictions_and_orientation(cfg):
    cfg['execution_collision']['insertion_policy'] = 'trim'
    original = candidate(insertion=.07)
    original.pick_plan = 'stale plan'
    original.j7_range_deg = (-10., 20.)
    check = scene(cfg, patch(z=-.03))
    revised = check.prepare(original)
    assert revised.pick_plan is None and revised.j7_range_deg is None
    assert original.pick_plan == 'stale plan'
    back = revised.execution_geometry['backoff_m']
    assert .03 < back < .045
    for key in ('T_tcp_grasp', 'T_tcp_pre', 'T_tcp_lift'):
        np.testing.assert_allclose(getattr(revised, key)[:3, :3], getattr(original, key)[:3, :3])
        np.testing.assert_allclose(getattr(revised, key)[:3, 3]-getattr(original, key)[:3, 3], [0, 0, -back])
    np.testing.assert_array_equal(revised.p_base, original.p_base)
    assert revised.width_m == original.width_m and revised.score == original.score
    assert check.inspect(revised)['clear']
    # Rechecking a candidate must retain the recorded correction.
    assert check.prepare(revised).execution_geometry['backoff_m'] == back


def test_trim_rejects_when_minimum_insertion_cannot_be_kept(cfg):
    cfg['execution_collision']['insertion_policy'] = 'trim'
    with pytest.raises(PlanRejected, match='하한'):
        scene(cfg, patch(z=-.04)).prepare(candidate(insertion=.04))


def test_trim_cannot_save_a_collision_by_retreating_behind_predicted_tip(cfg):
    # The failed trial kept 18.6 mm despite a predicted depth of 25.3 mm;
    # the old 10 mm absolute floor admitted this loss of the predicted grasp.
    cfg['execution_collision']['insertion_policy'] = 'trim'
    original = candidate(insertion=.0735568, reference=.0252856)
    with pytest.raises(PlanRejected, match='검출 depth'):
        scene(cfg, patch(z=-.047)).prepare(original)
    assert original.T_tcp_grasp[2, 3] == .5


@pytest.mark.parametrize('policy', ['reject', 'trim', 'report'])
def test_clear_scene_cannot_revalidate_an_already_shortened_grasp(cfg, policy):
    cfg['execution_collision']['insertion_policy'] = policy
    with pytest.raises(PlanRejected, match='검출 depth보다 얕'):
        scene(cfg, patch(y=0.)).prepare(candidate(insertion=.0186, reference=.0253))


def test_trim_requires_a_known_reference_depth(cfg):
    cfg['execution_collision']['insertion_policy'] = 'trim'
    with pytest.raises(PlanRejected, match='기준 삽입량 없음'):
        scene(cfg, patch()).prepare(candidate(reference=None))


def test_clearance_only_overlap_remains_rejected_but_is_distinguished(cfg):
    check = scene(cfg, patch(y=.019))  # inside open gap, within 3 mm of a finger
    result = check.inspect(candidate())
    assert result['finger_occupied_voxels'] == 0
    assert result['clearance_only_voxels'] >= 3
    assert not result['clear']
    with pytest.raises(PlanRejected, match='여유만'):
        check.prepare(candidate())


def test_opening_margin_and_stroke_match_real_command(cfg):
    cfg['gripper']['pre_open_margin_mm'] = 30.
    assert commanded_gap(.1, cfg) == pytest.approx(.12)
    check = scene(cfg, patch(y=.063))
    result = check.inspect(candidate(width=.1))
    assert result['gap_m'] == pytest.approx(.12)
    assert not result['clear']


def test_reframing_camera_and_robot_together_preserves_check(cfg):
    c = candidate()
    world = np.array([[0., -1., 0., .3], [1., 0., 0., -.2],
                      [0., 0., 1., .1], [0., 0., 0., 1.]])
    moved = replace(c, T_tcp_grasp=world@c.T_tcp_grasp, T_tcp_pre=world@c.T_tcp_pre,
                    T_tcp_lift=world@c.T_tcp_lift,
                    p_base=world[:3, :3]@c.p_base+world[:3, 3])
    a = scene(cfg, patch()).inspect(c)
    b = scene(cfg, patch(), world).inspect(moved)
    assert a['occupied_voxels'] == b['occupied_voxels']
    assert a['required_backoff_m'] == pytest.approx(b['required_backoff_m'])


@pytest.mark.parametrize('policy', ['reject', 'report'])
def test_empty_or_invalid_depth_is_not_certified_as_free(cfg, policy):
    cfg['execution_collision']['insertion_policy'] = policy
    with pytest.raises(RuntimeError, match='점군 부족'):
        ExecutionScene(np.full((10, 3), np.nan), np.eye(4), cfg)


@pytest.mark.parametrize('key,value', [('voxel_size_m', .01), ('clearance_m', -.01),
                                     ('min_points', 1.5), ('insertion_policy', 'ignore')])
def test_invalid_checker_configuration_fails(cfg, key, value):
    cfg['execution_collision'][key] = value
    with pytest.raises(ValueError, match='execution_collision'):
        scene(cfg, patch())


def test_nonstraight_approach_is_rejected(cfg):
    c = candidate()
    c.T_tcp_pre[0, 3] += .01
    with pytest.raises(PlanRejected, match='직선'):
        scene(cfg, patch(y=0.)).prepare(c)
