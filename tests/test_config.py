"""설정 로드·상속·--set 오버라이드·경로 해석·YAML 한 줄 치환."""
from pathlib import Path

import pytest
import yaml

from efg.config import apply_overrides, load_config, set_yaml_line
from efg.paths import DEFAULT_CONFIG, PROJECT_ROOT


def test_default_config_loads_and_resolves_paths():
    cfg = load_config()
    assert cfg["detector"]["name"] == "foundgrasp"
    assert Path(cfg["calib"]["hand_eye"]).is_absolute()
    assert Path(cfg["calib"]["hand_eye"]).exists()
    assert Path(cfg["detector"]["foundgrasp"]["config"]).exists()
    assert cfg["_config_path"] == str(DEFAULT_CONFIG)


def test_grasp_result_checks_default_off():
    cfg = load_config()
    assert cfg["payload_check"]["enabled"] is False
    assert cfg["grip_check"]["enabled"] is False  # 파지 판정 미적용이 기본 (플렉스 팁)


@pytest.mark.parametrize("path", [None, "configs/base.yaml"])
def test_base_height_floor_limit_and_separate_retreat_are_inherited(path):
    cfg = load_config(path)
    assert cfg["floor_limit"]["enabled"] is True
    assert cfg["floor_limit"]["source"] == "plane"
    assert cfg["floor_limit"]["plane_z_m"] == 0.
    assert cfg["floor_limit"]["clearance_m"] == .008
    assert cfg["robot"]["retreat_blend_radius_mm"] == 0


def test_fast_profile_compiles_into_approach_and_retreat_commands():
    import numpy as np
    from efg.motion_command import approach_commands
    from efg.transfer_plan import transfer_commands

    cfg = load_config('configs/base.yaml')
    start, pre, grasp, upper = (np.eye(4) for _ in range(4))
    start[2, 3], pre[2, 3], grasp[2, 3], upper[2, 3] = .5, .15, .05, .26
    approach = approach_commands(start, pre, grasp, cfg['robot'])
    retreat = transfer_commands(grasp, pre, upper, 0, cfg['robot'], cfg['drop'])
    assert [c.speed for c in approach] == [1000, 200]
    assert [c.speed for c in retreat] == [150, 1000, 180]
    assert approach[0].acceleration == 2160
    assert approach[-1].acceleration == 600
    assert [c.radius for c in approach] == [10, -1]
    assert retreat[0].acceleration == 300
    assert retreat[-1].acceleration == 420
    assert retreat[0].radius == 10
    assert retreat[1].radius == -1


def test_reproduced_mixed_blend_fault_is_disabled_in_shared_defaults():
    assert load_config()['drop']['transfer_blend_radius_mm'] == 0
    assert load_config('configs/base.yaml')['drop']['transfer_blend_radius_mm'] == 0


@pytest.mark.parametrize('path', [None, 'configs/base.yaml'])
def test_scene_report_policy_is_inherited_without_changing_insertion(path):
    cfg = load_config(path)
    assert cfg['execution_collision']['enabled'] is True
    assert cfg['execution_collision']['insertion_policy'] == 'report'
    assert cfg['selection']['approach_extra_m'] == .05
    assert cfg['selection']['use_grasp_depth'] is True


@pytest.mark.parametrize('policy', ['trim', 'reject'])
def test_scene_policy_requires_explicit_override(policy):
    cfg = load_config(overrides=[f'execution_collision.insertion_policy={policy}'])
    assert cfg['execution_collision']['insertion_policy'] == policy


def test_set_override_parses_yaml_values():
    cfg = load_config(overrides=["floor_limit.enabled=true",
                                 "selection.approach_max_tilt_deg=30",
                                 "robot.home_joints_deg=[0,0,0,0,0,0,0]",
                                 "detector.name=foo"])
    assert cfg["floor_limit"]["enabled"] is True
    assert cfg["selection"]["approach_max_tilt_deg"] == 30
    assert cfg["robot"]["home_joints_deg"] == [0] * 7
    assert cfg["detector"]["name"] == "foo"
    with pytest.raises(SystemExit):
        apply_overrides({}, ["novalue"])


def test_base_inheritance_and_null(tmp_path):
    child = tmp_path / "exp.yaml"
    child.write_text(f"base: {DEFAULT_CONFIG}\n"
                     "selection: {approach_max_tilt_deg: 15, lift_height_m: null}\n"
                     "live: {enabled: true}\n")
    cfg = load_config(child)
    assert cfg["selection"]["approach_max_tilt_deg"] == 15
    assert cfg["selection"]["lift_height_m"] == load_config()["selection"]["lift_height_m"]
    assert cfg["live"]["enabled"] is True
    assert cfg["robot"]["ip"]  # 나머지는 base에서


def test_detector_cli_alias_overrides_only_name():
    import argparse
    from efg.config import add_config_args, config_from_args
    args = add_config_args(argparse.ArgumentParser()).parse_args([
        '--config', 'configs/base.yaml', '--grasp-detector', 'foundgrasp'])
    cfg = config_from_args(args)
    assert cfg['detector']['name'] == 'foundgrasp'
    assert cfg['detector']['foundgrasp']['top_k'] == 50
    assert cfg['detector']['foundgrasp']['nms'] is True
    assert '--no-nms' not in cfg['detector']['anygrasp']['args']
    assert cfg['postprocess']['collision']['enabled'] is True
    assert cfg['robot'] == load_config()['robot']
    assert cfg['postprocess']['protocol'] == 'common'


def test_set_yaml_line_keeps_indent_and_other_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("robot:\n  ip: x\n  home_joints_deg: [1, 2]\ndrop:\n  joints_deg: [3]\n")
    assert set_yaml_line(p, "home_joints_deg", [7, 8, 9])
    assert set_yaml_line(p, "joints_deg", [4, 5])
    d = yaml.safe_load(p.read_text())
    assert d["robot"]["home_joints_deg"] == [7, 8, 9]
    assert d["drop"]["joints_deg"] == [4, 5]
    assert d["robot"]["ip"] == "x"
    assert not set_yaml_line(p, "missing_key", 1)


def test_no_generic_toplevel_dirs():
    """FoundGrasp 루트의 utils/·model/ 과 충돌하는 디렉터리를 만들지 않았는지."""
    for name in ("utils", "model"):
        assert not (PROJECT_ROOT / name).exists()
