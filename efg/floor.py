"""평면 바닥 또는 빈 박스 높이맵 기반 하강 제한.

scripts/scan_box_floor.py 가 빈 박스를 스캔해 base 좌표 2.5D 높이맵(셀별
최고 표면 z)을 저장하면, 실행 시 선정 그립의 TCP 끝 + 양 핑거 끝이
`표면 z + clearance` 아래로 내려가지 않도록 삽입량을 줄인다.
검출 depth를 보존하는 범위에서 추가 삽입만 줄인다. 부족하면 후보를 탈락시킨다.
"""
import copy

import numpy as np


class FloorMap:
    """base 좌표 xy 격자 → 표면 최고 z (m). 격자 밖은 최근접 셀 값 사용."""

    def __init__(self, z, x0, y0, cell):
        self.z = np.asarray(z, dtype=np.float64)
        self.x0, self.y0, self.cell = float(x0), float(y0), float(cell)

    @classmethod
    def load(cls, path):
        try:
            d = np.load(path, allow_pickle=True)
        except FileNotFoundError:
            raise SystemExit(
                f"높이맵 없음: {path} — scripts/scan_box_floor.py 로 빈 박스를 "
                "스캔하거나 floor_limit.enabled: false 로 끄세요")
        return cls(d["z"], d["x0"], d["y0"], d["cell"])

    def surface_z(self, xy):
        """(N,2) base xy → (N,) 표면 z. 격자 밖은 가장자리 셀로 클램프."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        i = np.clip(np.round((xy[:, 1] - self.y0) / self.cell).astype(int),
                    0, self.z.shape[0] - 1)
        j = np.clip(np.round((xy[:, 0] - self.x0) / self.cell).astype(int),
                    0, self.z.shape[1] - 1)
        return self.z[i, j]

    @property
    def description(self):
        return f"높이맵 {self.z.shape}"


class FloorPlane:
    """로봇 base 기준 수평 바닥 (m). 높이맵이나 카메라 ROI에 의존하지 않는다."""

    def __init__(self, z_m):
        self.z_m = float(z_m)
        if not np.isfinite(self.z_m):
            raise ValueError("floor_limit.plane_z_m은 유한한 base 기준 높이(m)여야 합니다")

    def surface_z(self, xy):
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return np.full(len(xy), self.z_m)

    @property
    def description(self):
        return f"평면 바닥 base Z {self.z_m * 1000:.1f} mm"


def load_floor_surface(cfg):
    """하강 제한 설정 검증 및 표면 로드. source 없는 기존 설정은 높이맵 사용."""
    for key, default in (("clearance_m", 0.008), ("min_insertion_m", 0.010)):
        value = float(cfg.get(key, default))
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"floor_limit.{key}는 유한한 0 이상의 값이어야 합니다")
    source = cfg.get("source", "map")
    if source == "plane":
        return FloorPlane(cfg["plane_z_m"])
    if source == "map":
        return FloorMap.load(cfg["map_path"])
    raise ValueError("floor_limit.source는 plane 또는 map이어야 합니다")


def clamp_to_floor(sel, g, fmap, cfg):
    """선정 그립(sel)의 삽입량을 평면 바닥/높이맵에 맞춰 축소.

    검사점: TCP 끝 + 실측 핑거 외곽 꼭짓점(실제 개방 여유 포함).
    실측 치수가 없는 과거 설정은 기존 TCP/양 핑거 끝 3점 근사를 유지한다.
    반환: (조정된 SelectedGrasp 또는 None, 줄인 거리 m).
    None = 삽입 하한(min_insertion_m)까지 줄여도 여유 부족 — 후보 탈락 권고.
    """
    fl = cfg["floor_limit"]
    s_cfg = cfg["selection"]
    clearance = float(fl.get("clearance_m", 0.008))
    reference = float(g.depth) if s_cfg.get("use_grasp_depth", True) else 0.
    min_ins = max(float(fl.get("min_insertion_m", 0.010)), reference)
    if not np.isfinite(reference) or reference < 0:
        raise ValueError('파지 기준 depth는 유한한 0 이상의 값이어야 합니다')
    insertion = float(s_cfg.get("approach_extra_m", 0.0))
    if s_cfg.get("use_grasp_depth", True):
        insertion += float(g.depth)
    # An earlier scene check may already have shortened this candidate. Never
    # grant the original insertion budget again on a subsequent floor check.
    executed = float((sel.T_tcp_grasp[:3, 3]-sel.p_base) @ sel.T_tcp_grasp[:3, 2])
    if executed < reference - 1e-9:
        return None, 0.0
    budget = min(insertion, executed) - min_ins

    sel = copy.deepcopy(sel)
    sel.reference_insertion_m = reference
    gripper = cfg.get('gripper', {})
    measured = all(k in gripper for k in (
        'tip_length_mm', 'finger_width_mm', 'finger_thickness_mm', 'pad_thickness_mm', 'stroke_mm'))
    if measured:
        from .execution_geometry import FingerGeometry, commanded_gap
        geometry = FingerGeometry.from_config(cfg)
        local = np.vstack([np.zeros((1, 3)), geometry.corners(commanded_gap(sel.open_width_m, cfg))])
    else:
        # Compatibility for historical configurations without measured geometry.
        half = float(getattr(sel, 'open_width_m', g.width))/2 + .005
        local = np.array([[0, 0, 0], [0, half, 0], [0, -half, 0]])
    total_back = 0.0
    for _ in range(5):  # 후퇴 시 xy도 변해 표면 z가 달라질 수 있어 반복 수렴
        T = sel.T_tcp_grasp
        a = T[:3, 2]
        pts = local @ T[:3, :3].T + T[:3, 3]
        v = float(np.max(fmap.surface_z(pts[:, :2]) + clearance - pts[:, 2]))
        if v <= 1e-4:
            return sel, total_back
        d_back = v / max(-a[2], 0.2)  # 접근 하향 성분으로 환산 (tilt 제한 내 ≥0.9)
        if total_back + d_back > budget:
            return None, total_back + d_back
        total_back += d_back
        sel.j7_range_deg = None  # IK 표본은 조정 전 경로의 값이므로 재사용하지 않는다.
        sel.pick_plan = None     # 변경된 목표는 전체 경로 검사를 다시 받아야 한다.
        shift = -d_back * a
        for name in ("T_tcp_grasp", "T_tcp_pre", "T_tcp_lift"):
            M = getattr(sel, name).copy()
            M[:3, 3] = M[:3, 3] + shift
            setattr(sel, name, M)
    return None, total_back  # 수렴 실패 — 보수적으로 탈락
