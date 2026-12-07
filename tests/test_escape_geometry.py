"""Relative geometry evidence only; no claim about a real robot or hidden space."""
import json
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from efg.escape_geometry import inspect_axis_extension
from efg.execution_geometry import FingerGeometry


def fixture(points, camera=None):
    pre = np.eye(4)
    pre[2, 3] = .2
    upper = pre.copy()
    upper[:3, 3] = [.1, 0., .3]
    camera = np.eye(4) if camera is None else camera
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    points_cam = (points - camera[:3, 3]) @ camera[:3, :3]
    scene = SimpleNamespace(
        points=points_cam, tree=cKDTree(points_cam), T_base_cam=camera,
        geometry=FingerGeometry(.08, .025, .007), clearance=.003, min_points=3,
        cfg=dict(gripper=dict(stroke_mm=120., pre_open_margin_mm=0.)))
    return scene, SimpleNamespace(pre=pre, upper=upper)


def test_new_extension_overlap_in_closing_jaw_envelope_vetoes_only_alternative():
    # These points are inside the open gap, outside either open finger, but
    # fingers can occupy them during closure. Baseline vertical never reaches x.
    points = [[.09, y, .25] for y in (-.004, 0., .004)]
    scene, route = fixture(points)
    pre, upper = route.pre.copy(), route.upper.copy()
    result = inspect_axis_extension(scene, route, .04)
    assert result['supported'] and not result['acceptable']
    assert result['new_observed_voxels'] == result['axis_voxels'] == 3
    assert result['baseline_voxels'] == 0
    np.testing.assert_array_equal(route.pre, pre)
    np.testing.assert_array_equal(route.upper, upper)
    # Changing only coordinate representation cannot change the comparison.
    camera = np.array([[0., -1., 0., .03], [1., 0., 0., -.05],
                       [0., 0., 1., .02], [0., 0., 0., 1.]])
    transformed, _ = fixture(points, camera)
    assert inspect_axis_extension(transformed, route, .04)['new_observed_voxels'] == 3
    json.dumps(result, allow_nan=False)


def test_existing_overlap_is_not_used_to_reject_grasp_or_claim_free_space():
    scene, route = fixture([[0., y, .16] for y in (-.004, 0., .004)])
    result = inspect_axis_extension(scene, route, .04)
    assert result['supported'] and result['acceptable']
    assert result['baseline_voxels'] == result['axis_voxels'] == result['common_voxels'] == 3
    assert result['new_observed_voxels'] == 0
    assert any('occluded space is unknown' in text for text in result['limitations'])
    assert any('not a collision-free certificate' in text for text in result['limitations'])


def test_missing_or_malformed_observations_and_rotation_are_not_clear():
    scene, route = fixture([[.4, 0., .2], [.4, .01, .2], [.4, -.01, .2]])
    unsupported = [None, SimpleNamespace(), fixture([])[0]]
    for bad_scene in unsupported:
        result = inspect_axis_extension(bad_scene, route, .04)
        assert not result['supported'] and not result['acceptable']
        assert result['new_observed_voxels'] is None
        assert result['reason']
    route.upper[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    result = inspect_axis_extension(scene, route, .04)
    assert not result['supported'] and not result['acceptable']
    assert 'rotating' in result['reason']
