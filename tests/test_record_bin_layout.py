"""Relocation evidence must neither move the arm nor double the release offset."""
from types import SimpleNamespace
import numpy as np
import pytest

from scripts import record_bin_layout as record


class GetterOnlyRobot:
    def __init__(self, moving_joint=False):
        self.arm = SimpleNamespace(mode=0, tcp_offset=[0,0,197,0,0,0], world_offset=[0]*6,
            get_err_warn_code=lambda: (0,[0,0]), get_state=lambda: (0,2), get_cmdnum=lambda: (0,0))
        self.tcp_offset = self.arm.tcp_offset.copy()
        self.count = 0
        self.moving_joint = moving_joint

    def get_tcp_pose(self):
        from efg.se3 import xarm_pose_to_se3
        raw = [390,260,400,np.pi,0,0]
        return xarm_pose_to_se3(raw), raw

    def get_joints_deg(self):
        self.count += 1
        return np.array([0,0,0,0,0,0,.2 if self.moving_joint and self.count>1 else 0])


def test_read_only_capture_with_fresh_frame(monkeypatch):
    monkeypatch.setattr(record.time, 'sleep', lambda _: None)
    calls = []
    def snapshot(**kwargs):
        calls.append(kwargs)
        return 'frame'
    result, frame = record.record_stationary(GetterOnlyRobot(), SimpleNamespace(snapshot=snapshot))
    assert result['joints_deg'] == [0]*7 and frame == 'frame'
    assert calls == [dict(timeout=5, fresh=True)]


def test_joint_motion_rejected_even_when_tcp_stays_fixed(monkeypatch):
    monkeypatch.setattr(record.time, 'sleep', lambda _: None)
    with pytest.raises(RuntimeError, match='관절이 움직'):
        record.record_stationary(GetterOnlyRobot(moving_joint=True))


def test_taught_final_release_does_not_add_old_height_again(monkeypatch):
    monkeypatch.setattr(record.time, 'sleep', lambda _: None)
    pose, _ = record.record_stationary(GetterOnlyRobot())
    cfg = dict(robot=dict(tcp_offset_mm_deg=[0,0,197,0,0,0]), drop=dict(height_offset_mm=100))
    review = record.review_values(cfg, pose, pose, [10,20,500,600], 60)
    assert review['drop_height_offset_mm'] == 0
    assert review['previous_drop_height_offset_mm'] == 100
    assert review['reported_pick_raise_mm'] == 60
    assert review['intended_release_physical_tcp_mm_rad'][2] == pytest.approx(400)
    assert cfg['drop']['height_offset_mm'] == 100
    assert 'floor_limit' not in review
