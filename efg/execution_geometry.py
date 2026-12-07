"""Observed-scene check of the fingers at the final commanded TCP.

TCP z points towards the grasp, y opens the jaws. Check the union of the
finger volumes along the straight, fixed-orientation pre->grasp segment.
The open gap is not an obstacle volume. No CAD of the bin is required: use
the full captured scene, including points outside the detector ROI.

This is an observed-surface screen, not certification of free space. It does
not model occlusions, the housing/camera/arm, jaw closing, carried objects,
the scan->pre leg, or the post-grasp route. Depth/calibration errors remain.
"""
from dataclasses import dataclass, replace
import itertools

import numpy as np

from .motion_command import PlanRejected


@dataclass(frozen=True)
class FingerGeometry:
    length: float
    breadth: float
    thickness: float  # Metal + full-face rubber envelope; gap is pad-to-pad.

    @classmethod
    def from_config(cls, cfg):
        g = cfg['gripper']
        values = np.array([g['tip_length_mm'], g['finger_width_mm'],
                           g['finger_thickness_mm'], g['pad_thickness_mm']], dtype=float)
        if not np.isfinite(values).all() or np.any(values[:3] <= 0) or values[3] < 0:
            raise ValueError('실물 핑거 치수는 유한한 양수, 패드 두께는 0 이상이어야 합니다')
        return cls(values[0]/1000, values[1]/1000, (values[2]+values[3])/1000)

    def corners(self, gap):
        return np.array([p for side in (-1, 1) for p in itertools.product(
            [-self.breadth/2, self.breadth/2],
            [side*gap/2, side*(gap/2+self.thickness)], [-self.length, 0.])])


def commanded_gap(open_width_m, cfg):
    """Same pad-to-pad command as Gripper.pre_open, including legacy margin."""
    g = cfg['gripper']
    stroke = float(g['stroke_mm'])
    margin = float(g.get('pre_open_margin_mm', float(g.get('pre_open_margin_pct', 10.))/100*stroke))
    width = float(open_width_m)*1000
    if not np.isfinite([stroke, margin, width]).all() or stroke <= 0 or min(margin, width) < 0:
        raise ValueError('실행 개방 폭/스트로크/여유 설정 오류')
    return min(stroke, width+margin)/1000


def _pose(value):
    t = np.asarray(value, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1., atol=1e-5)):
        raise ValueError('실행 충돌 검사 좌표 변환 오류')
    return t


class ExecutionScene:
    def __init__(self, points_cam, T_base_cam, cfg):
        from scipy.spatial import cKDTree
        import open3d as o3d

        self.cfg = cfg
        self.geometry = FingerGeometry.from_config(cfg)
        ec = cfg['execution_collision']
        self.voxel = float(ec.get('voxel_size_m', .003))
        self.clearance = float(ec.get('clearance_m', .003))
        n = ec.get('min_points', 3)
        if (not np.isfinite([self.voxel, self.clearance, n]).all()
                or self.voxel <= 0 or self.voxel > self.geometry.thickness
                or self.clearance < 0 or int(n) != n or n < 1):
            raise ValueError('execution_collision 해상도/여유/점 개수 설정 오류')
        self.min_points = int(n)
        self.policy = ec.get('insertion_policy', 'reject')
        if self.policy not in ('reject', 'trim', 'report'):
            raise ValueError('execution_collision.insertion_policy는 reject, trim 또는 report이어야 합니다')
        self.T_base_cam = _pose(T_base_cam).copy()
        points = np.asarray(points_cam, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('실행 충돌 검사 점군 형상 오류')
        points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
        if len(points) < self.min_points:
            raise RuntimeError('실행 충돌 검사 장면 점군 부족 — 빈 공간으로 처리하지 않습니다')
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.ascontiguousarray(points)))
        points = np.asarray(cloud.voxel_down_sample(self.voxel).points)
        # Suppress isolated voxel speckles, without fitting a floor/box plane.
        tree = cKDTree(points)
        support = tree.query_ball_point(points, 2*self.voxel, return_length=True)
        self.points = points[support >= self.min_points].copy()
        if len(self.points) < self.min_points:
            raise RuntimeError('실행 충돌 검사 유효 표면 부족')
        self.tree = cKDTree(self.points)

    @classmethod
    def from_frame(cls, depth, K, T_base_cam, cfg):
        from .postprocess import backproject
        k = np.asarray(K, dtype=float)
        if (k.shape != (3, 3) or not np.isfinite(k).all()
                or min(k[0, 0], k[1, 1]) <= 0):
            raise ValueError('실행 충돌 검사 카메라 내부 파라미터 오류')
        return cls(backproject(depth, k), T_base_cam, cfg)

    def inspect(self, candidate):
        grasp, pre = _pose(candidate.T_tcp_grasp), _pose(candidate.T_tcp_pre)
        if not np.allclose(grasp[:3, :3], pre[:3, :3], atol=1e-5):
            raise PlanRejected('실행 충돌 검사: 회전하는 최종 접근은 지원하지 않습니다')
        displacement = grasp[:3, :3].T @ (pre[:3, 3]-grasp[:3, 3])
        if np.linalg.norm(displacement[:2]) > 1e-6 or displacement[2] >= 0:
            raise PlanRejected('실행 충돌 검사: pre→grasp가 툴 접근축의 직선이 아닙니다')
        sweep = float(-displacement[2])
        gap = commanded_gap(candidate.open_width_m, self.cfg)
        t = np.linalg.solve(self.T_base_cam, grasp)
        length, breadth, thickness = self.geometry.length, self.geometry.breadth, self.geometry.thickness
        half_length = (length+sweep)/2
        centre = t[:3, 3] - t[:3, 2]*half_length
        radius = np.linalg.norm([breadth/2+self.clearance,
                                 gap/2+thickness+self.clearance, half_length+self.clearance])
        near = self.points[self.tree.query_ball_point(centre, radius)]
        q = (near-t[:3, 3]) @ t[:3, :3]
        c = self.clearance
        def occupied(margin):
            return ((np.abs(q[:, 0]) <= breadth/2+margin)
                    & (np.abs(q[:, 1]) >= max(0., gap/2-margin))
                    & (np.abs(q[:, 1]) <= gap/2+thickness+margin)
                    & (q[:, 2] >= -length-sweep-margin) & (q[:, 2] <= margin))

        hit = occupied(c)
        points = q[hit]
        count = len(points)
        core_count = int(np.count_nonzero(occupied(0.)))
        back = max(0., c-float(points[:, 2].min())+1e-6) if count >= self.min_points else 0.
        return dict(clear=count < self.min_points, occupied_voxels=count,
                    finger_occupied_voxels=core_count, clearance_only_voxels=count-core_count,
                    required_backoff_m=back, gap_m=gap, sweep_m=sweep,
                    clearance_m=c, voxel_size_m=self.voxel, min_points=self.min_points,
                    scope='observed_fingers_straight_pre_to_grasp',
                    configured_pregrasp_blend_radius_mm=float(
                        self.cfg.get('robot', {}).get('pregrasp_blend_radius_mm', 5.)),
                    blended_entry_modeled=False,
                    finger_dimensions_m=dict(length=length, breadth=breadth, thickness=thickness))

    def prepare(self, candidate):
        """Inspect the final target with explicit report/reject/trim policies.

        Report records overlap without rejecting or changing a valid target.
        It is diagnostic only: an accepted candidate can have clear=False.
        Trim only added insertion; never erase the detector's grasp depth.

        Absence of observed finger overlap is not proof of a viable grasp.
        A candidate needing retreat behind its predicted tip must be rejected.
        The same bound survives repeated floor/scene passes and both symmetries.
        """
        reference = candidate.reference_insertion_m
        axis = candidate.T_tcp_grasp[:3, 2]
        insertion = float((candidate.T_tcp_grasp[:3, 3]-candidate.p_base) @ axis)
        if reference is not None:
            if not np.isfinite(reference) or reference < 0:
                raise ValueError('파지 기준 삽입량은 유한한 0 이상의 값이어야 합니다')
            if insertion < reference - 1e-9:
                raise PlanRejected('회피 후 목표가 검출 depth보다 얕습니다 — 후보 기각')
        result = self.inspect(candidate)
        original = result.copy()
        back = 0.
        if not result['clear'] and self.policy != 'report':
            if self.policy != 'trim':
                raise PlanRejected(f"실물 핑거 접근 간섭: {result['occupied_voxels']} voxel "
                                   f"(체적 {result['finger_occupied_voxels']}, "
                                   f"여유만 {result['clearance_only_voxels']}) "
                                   f"(개방 {result['gap_m']*1000:.1f}mm)")
            if reference is None:
                raise PlanRejected('파지 기준 삽입량 없음 — depth를 확인할 수 없어 후퇴하지 않습니다')
            minimum = float(self.cfg.get('floor_limit', {}).get('min_insertion_m', .010))
            if not np.isfinite(minimum) or minimum < 0:
                raise ValueError('삽입 하한 설정 오류')
            minimum = max(minimum, reference)
            back = result['required_backoff_m']
            if insertion-back < minimum - 1e-9:
                raise PlanRejected(f'실물 핑거 간섭 회피 후 삽입 {(insertion-back)*1000:.1f}mm '
                                   f'< 하한 {minimum*1000:.1f}mm '
                                   f'(검출 depth {reference*1000:.1f}mm 보존)')
            poses = {}
            for name in ('T_tcp_grasp', 'T_tcp_pre', 'T_tcp_lift'):
                t = getattr(candidate, name).copy()
                t[:3, 3] -= back*axis
                poses[name] = t
            candidate = replace(candidate, **poses, pick_plan=None, j7_range_deg=None)
            result = self.inspect(candidate)
            if not result['clear']:
                raise PlanRejected('삽입 조정 후에도 실물 핑거 접근 간섭')
        previous = candidate.execution_geometry or {}
        return replace(candidate, execution_geometry=dict(
            result, policy=self.policy, enforced=self.policy != 'report',
            backoff_m=back+previous.get('backoff_m', 0.),
            reference_insertion_m=reference, executed_insertion_m=insertion-back,
            original_finger_occupied_voxels=previous.get('original_finger_occupied_voxels', original['finger_occupied_voxels']),
            original_clearance_only_voxels=previous.get('original_clearance_only_voxels', original['clearance_only_voxels']),
            original_occupied_voxels=previous.get('original_occupied_voxels', original['occupied_voxels'])))
