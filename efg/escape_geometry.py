"""Observed-scene veto for an optional extension of the extraction axis.

This does not certify a collision-free escape. It compares two nominal linear
segments above the unchanged pre-grasp pose, using the already captured scene.
No device access, scene reconstruction or inference is performed here.
"""
import numpy as np

from .execution_geometry import commanded_gap


_LIMITATIONS = (
    'Only already observed surfaces are represented; occluded space is unknown.',
    'Observed surfaces are assumed stationary after the original capture.',
    'The envelope covers fingers at any jaw gap from zero to the commanded open gap; '
    'it does not estimate a carried object.',
    'No gripper housing, camera, robot links or actual rounded controller path is modeled.',
    'Depth and calibration errors remain; acceptable is a relative observed-point veto, '
    'not a collision-free certificate or grasp-success prediction.',
    'Existing grasp-to-pre geometry and its contacts are not modified or accepted by this check.',
    'The changed upper-to-release segment is outside this observed-scene comparison.',
)


def _pose(value):
    pose = np.asarray(value, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0., 0., 0., 1.], atol=1e-8)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-6)):
        raise ValueError('invalid rigid pose')
    return pose


def _swept_box_mask(points, displacement, lower, upper):
    """Exact intersection with a translating box; no trajectory sampling."""
    enter = np.zeros(len(points))
    leave = np.ones(len(points))
    possible = np.ones(len(points), dtype=bool)
    for axis in range(3):
        velocity = displacement[axis]
        if abs(velocity) <= 1e-12:
            possible &= (points[:, axis] >= lower[axis]) & (points[:, axis] <= upper[axis])
        else:
            a = (points[:, axis] - upper[axis]) / velocity
            b = (points[:, axis] - lower[axis]) / velocity
            enter = np.maximum(enter, np.minimum(a, b))
            leave = np.minimum(leave, np.maximum(a, b))
    return possible & (enter <= leave)


def inspect_axis_extension(scene, route, open_width_m):
    """Veto only newly intersected observed points versus the vertical baseline.

    ``acceptable=False, supported=False`` means the diagnostic could not be
    evaluated; missing or malformed observations never become clear space.
    The caller should retain the separately checked original route in that case.
    """
    result = dict(supported=False, acceptable=False, new_observed_voxels=None,
                  baseline_voxels=None, axis_voxels=None,
                  scope='observed_finger_closure_envelope_pre_to_upper',
                  method='exact fixed-orientation translating-box slab intersection',
                  limitations=list(_LIMITATIONS))
    try:
        if scene is None:
            raise ValueError('observed scene unavailable')
        pre, upper = _pose(route.pre), _pose(route.upper)
        camera = _pose(scene.T_base_cam)
        if not np.allclose(pre[:3, :3], upper[:3, :3], atol=1e-8, rtol=0):
            raise ValueError('rotating upper segment is unsupported')
        if upper[2, 3] <= pre[2, 3]:
            raise ValueError('upper segment must ascend above pre-grasp')
        points = np.asarray(scene.points, dtype=float)
        minimum = int(scene.min_points)
        margin = float(scene.clearance)
        geometry = scene.geometry
        dimensions = np.array([geometry.breadth, geometry.thickness, geometry.length], dtype=float)
        if (minimum < 1 or minimum != scene.min_points or isinstance(scene.min_points, bool)
                or not np.isfinite(margin) or margin < 0
                or dimensions.shape != (3,) or not np.isfinite(dimensions).all()
                or np.any(dimensions <= 0) or points.ndim != 2 or points.shape[1] != 3
                or len(points) < minimum or not np.isfinite(points).all()):
            raise ValueError('malformed or insufficient observed scene/geometry')
        if not callable(getattr(scene.tree, 'query_ball_point', None)):
            raise ValueError('observed scene spatial index unavailable')
        gap = commanded_gap(open_width_m, scene.cfg)
        # Union of both fingers over all closure positions. Filling the open
        # centre is conservative for jaw placement, not an object shape model.
        lower = np.array([-geometry.breadth / 2, -gap / 2 - geometry.thickness,
                          -geometry.length]) - margin
        upper_box = np.array([geometry.breadth / 2, gap / 2 + geometry.thickness, 0.]) + margin
        baseline_target = pre[:3, 3].copy()
        baseline_target[2] = upper[2, 3]
        delta_axis = pre[:3, :3].T @ (upper[:3, 3] - pre[:3, 3])
        delta_baseline = pre[:3, :3].T @ (baseline_target - pre[:3, 3])
        endpoints = np.stack([np.zeros(3), delta_axis, delta_baseline])
        extent_low = lower + endpoints.min(axis=0)
        extent_high = upper_box + endpoints.max(axis=0)
        centre = (extent_low + extent_high) / 2
        radius = np.linalg.norm((extent_high - extent_low) / 2) + 1e-12
        camera_pre = np.linalg.solve(camera, pre)
        centre_cam = camera_pre[:3, :3] @ centre + camera_pre[:3, 3]
        indices = np.asarray(scene.tree.query_ball_point(centre_cam, radius), dtype=int)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(points)):
            raise ValueError('malformed observed scene spatial index')
        local = (points[indices] - camera_pre[:3, 3]) @ camera_pre[:3, :3]
        baseline = _swept_box_mask(local, delta_baseline, lower, upper_box)
        extension = _swept_box_mask(local, delta_axis, lower, upper_box)
        new_count = int(np.count_nonzero(extension & ~baseline))
        result.update(supported=True, acceptable=new_count < minimum,
                      new_observed_voxels=new_count, baseline_voxels=int(baseline.sum()),
                      axis_voxels=int(extension.sum()),
                      common_voxels=int(np.count_nonzero(extension & baseline)),
                      removed_observed_voxels=int(np.count_nonzero(baseline & ~extension)),
                      min_points=minimum, clearance_m=margin, open_gap_m=gap,
                      jaw_gap_range_m=[0., gap],
                      baseline_upper_xyz_m=baseline_target.tolist(),
                      axis_upper_xyz_m=upper[:3, 3].tolist())
        if not result['acceptable']:
            result['reason'] = f'축 연장에만 새 관측 간섭 {new_count} voxel (기준 {minimum})'
    except (AttributeError, TypeError, ValueError, IndexError, OverflowError,
            np.linalg.LinAlgError) as exc:
        result['reason'] = str(exc)
    return result
