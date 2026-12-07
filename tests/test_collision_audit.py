"""Coordinate and volume checks for the offline collision diagnosis."""
import numpy as np
import pytest

from scripts.audit_grasp_collision import command_grasp, fingers, tool_points


def test_open_gap_is_not_counted_as_a_finger():
    points = np.array([[0, 0, -.04], [0, .02, -.04], [0, .023, -.04],
                       [0, -.023, -.04], [0, .028, -.04], [.013, .023, -.04],
                       [0, .023, .001], [0, .023, -.081]])
    np.testing.assert_array_equal(fingers(points, .04),
                                  [False, False, True, True, False, False, False, False])


def test_sweep_counts_transit_obstacle_but_not_object_between_jaws():
    points = np.array([[0, .023, -.12], [0, 0, -.12]])
    assert not fingers(points, .04).any()
    np.testing.assert_array_equal(fingers(points, .04, sweep=.1), [True, False])


def test_inset_distinguishes_boundary_points_from_deep_overlap():
    points = np.array([[0, .0205, -.04], [0, .023, -.04], [0, .023, -.0005]])
    assert fingers(points, .04).all()
    np.testing.assert_array_equal(fingers(points, .04, inset=.001), [False, True, False])


@pytest.mark.parametrize('sign', [-1, 1])
def test_command_conversion_preserves_world_fingers_and_chosen_symmetry(sign):
    # Camera is rotated and translated; selected TCP also has a nontrivial
    # rotation. Check world points directly, rather than round-tripping only.
    camera = np.eye(4)
    camera[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    camera[:3, 3] = [.4, -.1, .6]
    tcp = np.eye(4)
    tcp[:3, :3] = [[sign, 0, 0], [0, -sign, 0], [0, 0, -1]]
    tcp[:3, 3] = [.3, -.2, .05]
    original = np.arange(17, dtype=float)
    snapshot = original.copy()
    row = command_grasp(original, camera, tcp, .04)
    np.testing.assert_array_equal(original, snapshot)
    assert row[1] == .04 and row[3] == 0
    R = row[4:13].reshape(3, 3)
    assert np.linalg.det(R) == pytest.approx(1.)
    # In GraspNet axes: 40 mm behind tip, 23 mm to a side, 5 mm in height.
    p_cam = np.array([[-.04, .023, .005]]) @ R.T + row[13:16]
    np.testing.assert_allclose(tool_points(p_cam, camera, tcp), [[-.005, .023, -.04]], atol=1e-14)
    assert fingers(tool_points(p_cam, camera, tcp), .04)[0]


def test_saved_prediction_can_miss_an_obstacle_at_commanded_tip():
    # Predicted tip at grasp x=10 mm, executed tip at x=60 mm. Keep depth
    # settings untouched; show a specific scene point missed by the old pose.
    row = np.zeros(17)
    row[0:4] = [1., .04, .02, .01]
    row[4:13] = np.eye(3).ravel()
    row[13:16] = [0, 0, .5]
    tcp = np.eye(4)
    tcp[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    tcp[:3, 3] = [.06, 0, .5]
    point_cam = np.array([[.03, .023, .5]])
    assert fingers(tool_points(point_cam, np.eye(4), tcp), .04)[0]
    predicted_tcp = tcp.copy()
    predicted_tcp[0, 3] = .01
    assert not fingers(tool_points(point_cam, np.eye(4), predicted_tcp), .04)[0]


def test_opening_change_moves_finger_volume_without_filling_gap():
    points = np.array([[0, .023, -.04], [0, .053, -.04]])
    np.testing.assert_array_equal(fingers(points, .04), [True, False])
    np.testing.assert_array_equal(fingers(points, .10), [False, True])
