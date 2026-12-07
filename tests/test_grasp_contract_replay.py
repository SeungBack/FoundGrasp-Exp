"""Catch target/stroke regressions without connecting to equipment."""
import copy

import numpy as np
import pytest

from scripts.replay_grasp_contract import candidate_from_record, compare_command


def record(sign=1):
    # Analytic downward grasp: depth 20 mm + extra 50 mm -> base z 130 mm.
    row = [1., .09, .02, .02, 0., 0., 1., 0., 1., 0., -1., 0., 0., .3, -.1, .2, 0.]
    pose = np.diag([sign, -sign, -1., 1.])
    # Grasp Y above is +base Y; the selected closing sign is therefore -sign.
    pose[:3, 3] = [.3, -.1, .13]
    meta = dict(grasp_camera=row, T_base_tcp_grasp=pose.tolist(), open_width_m=.09)
    # Explicit old policy isolates target/stroke checks from the new default margin.
    cfg = dict(detector=dict(name='foundgrasp'), postprocess=dict(max_open_m=.12, open_multiplier=1.),
               selection=dict(use_grasp_depth=True, approach_extra_m=.05,
                              pre_grasp_offset_m=.1, lift_height_m=.1),
               robot=dict(tcp_offset_mm_deg=[0, 0, 203, 0, 0, 0]),
               gripper=dict(stroke_mm=100., pre_open_margin_mm=0.))
    return meta, cfg


@pytest.mark.parametrize('sign', [-1, 1])
def test_recorded_symmetry_and_commands_are_preserved(sign):
    meta, cfg = record(sign)
    snapshot = copy.deepcopy((meta, cfg))
    _, candidate = candidate_from_record(meta, np.eye(4), cfg)
    result = compare_command(meta, candidate, cfg, cfg)
    assert result['tcp_equal'] and result['flange_equal'] and result['opening_command_equal']
    assert candidate.closing_sign == -sign
    assert result['current_open_percent'] == pytest.approx(90.)
    assert (meta, cfg) == snapshot


def test_extra_reduction_detects_50mm_upward_regression():
    meta, old = record()
    changed = copy.deepcopy(old)
    changed['selection']['approach_extra_m'] = 0.
    _, candidate = candidate_from_record(meta, np.eye(4), changed)
    result = compare_command(meta, candidate, old, changed)
    np.testing.assert_allclose(result['tcp_delta_mm'], [0, 0, 50], atol=1e-10)
    assert not result['tcp_equal']


def test_tcp_offset_change_is_visible_even_with_identical_tcp_goal():
    meta, old = record()
    changed = copy.deepcopy(old)
    changed['robot']['tcp_offset_mm_deg'][2] = 197.
    _, candidate = candidate_from_record(meta, np.eye(4), changed)
    result = compare_command(meta, candidate, old, changed)
    assert result['tcp_equal'] and not result['flange_equal']
    np.testing.assert_allclose(result['flange_delta_mm'], [0, 0, -6], atol=1e-10)


def test_stroke_change_changes_command_even_when_requested_width_matches():
    meta, old = record()
    changed = copy.deepcopy(old)
    changed['gripper']['stroke_mm'] = 120.
    _, candidate = candidate_from_record(meta, np.eye(4), changed)
    result = compare_command(meta, candidate, old, changed)
    assert result['tcp_equal'] and result['flange_equal']
    assert result['recorded_open_percent'] == pytest.approx(90.)
    assert result['current_open_percent'] == pytest.approx(75.)
    assert not result['opening_command_equal']


def test_unexplained_recorded_rotation_is_not_silently_replaced():
    meta, cfg = record()
    meta['T_base_tcp_grasp'] = np.eye(4).tolist()
    with pytest.raises(ValueError, match='symmetry'):
        candidate_from_record(meta, np.eye(4), cfg)
