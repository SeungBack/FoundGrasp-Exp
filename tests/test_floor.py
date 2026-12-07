"""floor_limit — 높이맵 하강 제한 로직 (하드웨어 불필요)."""
import numpy as np
import pytest

from efg.floor import FloorMap, FloorPlane, clamp_to_floor, load_floor_surface
from efg.se3 import xarm_pose_to_se3
from efg.selection import SelectedGrasp
from efg.transforms import lifted, offset_along_tool_z

CFG = {"floor_limit": {"clearance_m": 0.008, "min_insertion_m": 0.010},
       "selection": {"approach_extra_m": 0.04, "use_grasp_depth": True}}


class G:  # graspnetAPI Grasp 대역
    width, depth = 0.04, 0.02


def flat_map(z=0.0, size=0.4, cell=0.005):
    n = int(size / cell)
    return FloorMap(np.full((n, n), z), x0=0.0, y0=-size / 2, cell=cell)


def vertical_sel(tip_z):
    """접근 = base -z (툴 z축 아래), 개폐 = base y."""
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = [-1, 0, 0], [0, 1, 0], [0, 0, -1]
    T[:3, 3] = [0.2, 0.0, tip_z]
    return SelectedGrasp(0, 0.9, 0.04, 0.048, 1, T, offset_along_tool_z(T, 0.1),
                         lifted(T, 0.15), T[:3, 3] - .06*T[:3, 2])


def test_above_surface_untouched():
    original = vertical_sel(0.05)
    original.j7_range_deg = (-20., 30.)
    sel, back = clamp_to_floor(original, G(), flat_map(0.0), CFG)
    assert sel is not None and back == 0.0
    assert np.isclose(sel.T_tcp_grasp[2, 3], 0.05)
    assert sel.j7_range_deg == original.j7_range_deg


def test_below_surface_backs_off_to_clearance():
    original = vertical_sel(0.0)
    original.j7_range_deg = (-20., 30.)
    original.pick_plan = "previously checked route"
    sel, back = clamp_to_floor(original, G(), flat_map(0.0), CFG)
    assert sel is not None and np.isclose(back, 0.008, atol=1e-4)
    assert sel.j7_range_deg is None
    assert sel.pick_plan is None
    assert original.pick_plan == "previously checked route"
    assert original.j7_range_deg == (-20., 30.)
    assert np.isclose(sel.T_tcp_grasp[2, 3], 0.008, atol=1e-4)
    # pre/lift 자세도 같은 양만큼 함께 이동
    assert np.isclose(sel.T_tcp_pre[2, 3], 0.1 + 0.008, atol=1e-4)
    assert np.isclose(sel.T_tcp_lift[2, 3], 0.15 + 0.008, atol=1e-4)


def test_exceeding_budget_rejects():
    # 삽입 0.06, 하한 0.01 → 예산 0.05. 표면이 0.06 위면 후퇴 0.068 필요 → 탈락
    sel, back = clamp_to_floor(vertical_sel(0.0), G(), flat_map(0.06), CFG)
    assert sel is None and back > 0.05


def test_finger_tip_checked_not_only_tcp():
    """개폐 방향(base y) 한쪽 핑거 아래만 높은 벽 → 핑거 끝 기준으로 후퇴."""
    fm = flat_map(0.0)
    half = 0.048 / 2 + 0.005  # 실행 개방 폭(open_width_m) 기준 핑거 끝
    i = np.round((0.0 + half - fm.y0) / fm.cell).astype(int)  # +y 핑거 끝 셀
    fm.z[i, :] = 0.03
    sel, back = clamp_to_floor(vertical_sel(0.0), G(), fm, CFG)
    assert sel is not None and np.isclose(back, 0.038, atol=1e-3)


def test_plane_uses_base_height_without_loading_stale_map(tmp_path):
    plane = load_floor_surface(dict(source="plane", plane_z_m=0.,
                                   map_path=tmp_path / "missing.npz"))
    np.testing.assert_array_equal(plane.surface_z([[.27, -.12], [10., -10.]]), [0., 0.])
    assert "base Z 0.0 mm" in plane.description
    higher = load_floor_surface(dict(source="plane", plane_z_m=.03))
    assert higher.surface_z([[.27, -.12]])[0] == pytest.approx(.03)


@pytest.mark.parametrize("source", [None, "map"])
def test_explicit_and_legacy_map_configs_still_load(tmp_path, source):
    path = tmp_path / "floor.npz"
    np.savez(path, z=[[.045]], x0=0., y0=0., cell=.005)
    cfg = dict(map_path=path)
    if source is not None:
        cfg["source"] = source
    surface = load_floor_surface(cfg)
    assert isinstance(surface, FloorMap)
    assert surface.surface_z([[.27, -.12]])[0] == pytest.approx(.045)


@pytest.mark.parametrize("key,value", [
    ("plane_z_m", float("nan")), ("plane_z_m", float("inf")),
    ("clearance_m", -.001), ("clearance_m", float("nan")),
    ("min_insertion_m", -.001), ("min_insertion_m", float("inf")),
    ("source", "unknown"),
])
def test_invalid_floor_settings_rejected(key, value):
    cfg = dict(source="plane", plane_z_m=0.)
    cfg[key] = value
    with pytest.raises(ValueError, match="floor_limit"):
        load_floor_surface(cfg)


@pytest.mark.parametrize("width", [.02, .048, .1])
def test_reported_c31_pose_is_raised_above_base_floor(width):
    # Real stop log, RPY in degrees; keep conversion consistent with xArm commands.
    pose = np.array([272.647919, -125.140091, 3.647913,
                     179.661917, .880407, -12.345292])
    pose[3:] = np.radians(pose[3:])
    target = xarm_pose_to_se3(pose)
    original = vertical_sel(0.)
    original.open_width_m = width
    original.T_tcp_grasp = target
    original.T_tcp_pre = offset_along_tool_z(target, .1)
    original.T_tcp_lift = lifted(target, .15)
    original.p_base = target[:3, 3] - .05 * target[:3, 2]
    original.pick_plan = "old route"
    original.j7_range_deg = (-20., 30.)
    cfg = dict(CFG, selection=dict(approach_extra_m=.05, use_grasp_depth=False))
    sel, back = clamp_to_floor(original, G(), FloorPlane(0.), cfg)
    assert sel is not None and .004 < back < .005
    half = width / 2 + .005
    for side in (-1, 0, 1):
        tip = sel.T_tcp_grasp[:3, 3] + side * half * sel.T_tcp_grasp[:3, 1]
        assert tip[2] >= .008 - 1e-12
    insertion = np.dot(sel.T_tcp_grasp[:3, 3] - sel.p_base, sel.T_tcp_grasp[:3, 2])
    assert .010 <= insertion < .05
    assert insertion == pytest.approx(.05 - back)
    assert sel.pick_plan is None and sel.j7_range_deg is None
    for name in ("T_tcp_grasp", "T_tcp_pre", "T_tcp_lift"):
        np.testing.assert_allclose(getattr(sel, name)[:3, :3], target[:3, :3])
        np.testing.assert_allclose(getattr(sel, name)[:3, 3] - getattr(original, name)[:3, 3],
                                   -back * target[:3, 2])
    assert original.T_tcp_grasp[2, 3] == pytest.approx(.003647913)


def test_tilted_finger_below_floor_limits_even_when_tcp_has_clearance():
    original = vertical_sel(.01)
    original.T_tcp_grasp = xarm_pose_to_se3([200, 0, 10, np.radians(160), 0, 0])
    original.p_base = original.T_tcp_grasp[:3, 3] - .06*original.T_tcp_grasp[:3, 2]
    original.open_width_m = .1
    sel, back = clamp_to_floor(original, G(), FloorPlane(0.), CFG)
    assert sel is not None and back > .01
    tip = sel.T_tcp_grasp[:3, 3] - .055 * sel.T_tcp_grasp[:3, 1]
    assert tip[2] == pytest.approx(.008)


def test_plane_rejects_candidate_without_minimum_insertion():
    sel, back = clamp_to_floor(vertical_sel(-.05), G(), FloorPlane(0.), CFG)
    assert sel is None and back > .05


def test_measured_finger_outer_corners_and_opening_margin_clear_floor():
    from efg.execution_geometry import FingerGeometry, commanded_gap
    from efg.config import load_config
    cfg = load_config()
    cfg['gripper']['pre_open_margin_mm'] = 12.
    # This fixture starts with 20 mm predicted depth + 40 mm extra insertion.
    cfg['selection']['approach_extra_m'] = .04
    original = vertical_sel(.012)
    original.open_width_m = .08
    original.T_tcp_grasp = xarm_pose_to_se3([200, 0, 12, np.radians(165), np.radians(12), 0])
    original.p_base = original.T_tcp_grasp[:3, 3] - .06*original.T_tcp_grasp[:3, 2]
    result, back = clamp_to_floor(original, G(), FloorPlane(0.), cfg)
    assert result is not None and back > 0.
    local = FingerGeometry.from_config(cfg).corners(commanded_gap(result.open_width_m, cfg))
    world = local @ result.T_tcp_grasp[:3, :3].T + result.T_tcp_grasp[:3, 3]
    assert world[:, 2].min() == pytest.approx(.008, abs=1e-7)


def test_floor_does_not_regrant_budget_after_an_earlier_scene_adjustment():
    original = vertical_sel(.0)
    original.p_base = original.T_tcp_grasp[:3, 3] - .012*original.T_tcp_grasp[:3, 2]
    result, _ = clamp_to_floor(original, G(), FloorPlane(0.), CFG)
    assert result is None  # 8 mm backoff would leave 4 mm insertion, below 10.


def test_floor_must_preserve_detector_depth_even_above_absolute_insertion_minimum():
    original = vertical_sel(-.035)  # Needs 43 mm backoff from 60 mm insertion.
    result, back = clamp_to_floor(original, G(), FloorPlane(0.), CFG)
    assert result is None  # 17 mm exceeds old 10 mm floor but loses 20 mm depth.
    assert back == pytest.approx(.043)


def test_floor_rejects_prior_depth_loss_even_if_the_floor_is_clear():
    original = vertical_sel(.1)
    original.p_base = original.T_tcp_grasp[:3, 3] - .018*original.T_tcp_grasp[:3, 2]
    result, _ = clamp_to_floor(original, G(), FloorPlane(0.), CFG)
    assert result is None
