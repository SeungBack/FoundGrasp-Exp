"""Physical-tip comparison with synthetic RGB-D and a getter-only robot stub."""
from contextlib import nullcontext
import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from efg.se3 import xarm_pose_to_se3
from scripts import check_geometry as check


@pytest.fixture
def scene():
    tool = xarm_pose_to_se3([0, 0, 197, 0, 0, 0])
    flange = xarm_pose_to_se3([300, -200, 500, np.pi, 0, 0])
    controller_tool = xarm_pose_to_se3([0, 0, 203, 0, 0, 0])
    arm = Mock(mode=0, tcp_offset=[0, 0, 203, 0, 0, 0], world_offset=[0]*6)
    arm.get_err_warn_code.return_value = 0, [0, 0]
    arm.get_state.return_value = 0, 2
    arm.get_cmdnum.return_value = 0, 0
    robot = Mock(arm=arm, tcp_offset=arm.tcp_offset.copy())
    robot.get_tcp_pose.return_value = flange @ controller_tool, [300, -200, 297, np.pi, 0, 0]
    pose = check.read_pose(robot)
    reference = {'kind': 'geometry_reference_v1', 'pose': pose,
                 'T_flange_physical_tip': tool.tolist(), 'point': {'p_base_m': [.3, -.2, .283]}}
    return SimpleNamespace(robot=robot, arm=arm, pose=pose, reference=reference, tool=tool)


def test_physical_tip_uses_measured_offset_without_changing_controller(scene):
    s = scene
    result = check.compare_point(s.reference, s.pose, s.tool, 20.)
    np.testing.assert_allclose(result['physical_tip_base_mm'], [300, -200, 303], atol=1e-10)
    np.testing.assert_allclose(result['residual_measured_minus_camera_mm'], [0, 0, 0], atol=1e-10)
    assert s.arm.tcp_offset == [0, 0, 203, 0, 0, 0]
    assert {c[0] for c in s.robot.mock_calls} <= {'arm.get_err_warn_code', 'arm.get_state',
                                               'arm.get_cmdnum', 'get_tcp_pose'}


def test_residual_sign_and_gap_are_explicit(scene):
    scene.reference['point']['p_base_m'] = [.29, -.22, .30]
    result = check.compare_point(scene.reference, scene.pose, scene.tool, 20.)
    np.testing.assert_allclose(result['residual_measured_minus_camera_mm'], [10, 20, -17], atol=1e-10)


@pytest.mark.parametrize('gap', [0, -1, float('nan'), float('inf')])
def test_gap_must_be_positive_finite_measurement(scene, gap):
    with pytest.raises(ValueError, match='실측한 양수'):
        check.compare_point(scene.reference, scene.pose, scene.tool, gap)


@pytest.mark.parametrize('change', ['world', 'tool', 'tilt', 'missing_point'])
def test_incomparable_frames_are_rejected(scene, change):
    s = scene
    pose = copy.deepcopy(s.pose)
    if change == 'world':
        pose['world_offset_mm_rad'][2] = 10
    elif change == 'tool':
        s.reference['T_flange_physical_tip'][2][3] = .203
    elif change == 'tilt':
        pose['T_base_flange'] = xarm_pose_to_se3([300, -200, 500, np.pi-.1, 0, 0]).tolist()
    else:
        s.reference['point']['p_base_m'] = [0, 0, float('nan')]
    with pytest.raises(ValueError):
        check.compare_point(s.reference, pose, s.tool, 20.)


def test_local_depth_median_resists_isolated_outlier_and_uses_recorded_transform():
    depth = np.full((11, 11), .6)
    depth[3, 3] = .9
    K = np.array([[100, 0, 5], [0, 100, 5], [0, 0, 1.]])
    T = xarm_pose_to_se3([300, -200, 900, np.pi, 0, 0])
    p = check.reference_point(depth, K, T, [5, 5])
    np.testing.assert_allclose(p['p_base_m'], [.3, -.2, .3], atol=1e-12)
    assert p['valid_depth_pixels'] == 25


@pytest.mark.parametrize('bad', ['holes', 'edge', 'pixel', 'nan'])
def test_unreliable_depth_not_silently_accepted(bad):
    depth = np.full((11, 11), .6)
    pixel = [5, 5]
    if bad == 'holes':
        depth[3:5, 3:6] = 0
    elif bad == 'edge':
        depth[:, :5] = .5
    elif bad == 'pixel':
        pixel = [0, 0]
    else:
        depth[:] = np.nan
    with pytest.raises(ValueError):
        check.reference_point(depth, np.eye(3), np.eye(4), pixel)


@pytest.mark.parametrize('change', ['motion', 'queue', 'fault', 'tcp_change'])
def test_read_pose_stops_on_uncertain_robot_state(scene, change):
    if change == 'motion':
        scene.arm.get_state.return_value = 0, 1
    elif change == 'queue':
        scene.arm.get_cmdnum.return_value = 0, 1
    elif change == 'fault':
        scene.arm.get_err_warn_code.return_value = 0, [31, 0]
    else:
        scene.arm.tcp_offset = [0, 0, 197, 0, 0, 0]
    with pytest.raises(RuntimeError):
        check.read_pose(scene.robot)


def test_pose_change_between_samples_is_rejected(scene):
    after = copy.deepcopy(scene.pose)
    after['T_base_flange'][0][3] += .001
    with pytest.raises(RuntimeError, match='위치가 변했'):
        check.require_stationary(scene.pose, after)


@pytest.mark.parametrize('camera_failure', [False, True])
def test_capture_uses_getters_and_cleans_up_without_robot_configuration(scene, monkeypatch, camera_failure):
    from efg import robot, camera_process, experiment_runner, transforms
    factory = Mock(return_value=scene.robot)
    stream = Mock()
    frame = (np.zeros((11, 11, 3), np.uint8), np.full((11, 11), .6), np.eye(3))
    stream.snapshot.return_value = frame
    if camera_failure:
        stream.snapshot.side_effect = RuntimeError('camera unavailable')
    monkeypatch.setattr(robot, 'XArm7', factory)
    monkeypatch.setattr(camera_process, 'ProcessCameraStream', Mock(return_value=stream))
    monkeypatch.setattr(experiment_runner, 'EquipmentLease', nullcontext)
    monkeypatch.setattr(transforms, 'load_hand_eye', lambda _: np.eye(4))
    monkeypatch.setattr(check.time, 'sleep', lambda _: None)
    cfg = {'robot': {'ip': 'unused'}, 'calib': {'undistort': True, 'hand_eye': 'unused'}}
    if camera_failure:
        with pytest.raises(RuntimeError, match='camera unavailable'):
            check.capture_stationary(cfg)
    else:
        captured, pose = check.capture_stationary(cfg)
        np.testing.assert_allclose(captured[3], scene.pose['T_base_flange'])
        assert pose == scene.pose
    scene.robot.disconnect.assert_called_once()
    stream.stop.assert_called_once()
    assert {c[0] for c in scene.robot.mock_calls} <= {'arm.get_err_warn_code', 'arm.get_state',
        'arm.get_cmdnum', 'get_tcp_pose', 'disconnect'}


def test_cli_compare_writes_numeric_result_only(scene, tmp_path, monkeypatch):
    path = tmp_path/'reference.json'
    path.write_text(json.dumps(scene.reference))
    cfg = {'robot': {'tcp_offset_mm_deg': [0, 0, 197, 0, 0, 0]}}
    monkeypatch.setattr(check, 'config_from_args', lambda _: cfg)
    monkeypatch.setattr(check, 'sample_stationary', lambda _: scene.pose)
    monkeypatch.setattr(check.sys, 'argv', ['check_geometry.py', '--compare', str(path), '--gap-mm', '20', '--out', str(tmp_path/'result')])
    check.main()
    result = json.loads((tmp_path/'result/comparison.json').read_text())
    assert result['residual_norm_mm'] < 1e-10
    assert json.loads(path.read_text()) == scene.reference
