"""시각화 전용 그리퍼 근사 메쉬. TCP z=접근, y=개폐; 단위 m.

제조사 CAD가 아닌 치수 기반 근사다. 핑거 접촉면은 y=±width/2, 끝은 TCP z=0.
"""
import itertools

import numpy as np
import trimesh


def bevel_box(size, center, radius=0.003):
    half = np.asarray(size) / 2
    r = min(radius, float(half.min()) * .8)
    points = []
    # 모서리와 꼭짓점을 깎은 26면 하우징.
    for signs in itertools.product((-1, 1), repeat=3):
        for axis in range(3):
            v = half - r
            v[axis] = half[axis]
            points.append(v * signs)
    mesh = trimesh.convex.convex_hull(points)
    mesh.apply_translation(center)
    return mesh


def gripper_parts(tcp_z, tip_length_m=.080, *, finger_width_m=.025,
                  finger_thickness_m=.006, pad_thickness_m=.001, stroke_m=.120):
    """(경로, 메쉬, RGB). left/right는 개폐 시 이동할 자식 그룹.

    Metal fingers extend from z=-tip_length_m to TCP z=0. Rubber sits on
    their inner faces along y and does not add to the finger's axial length.
    Width is the gap between rubber faces, so both faces start at y=0 here;
    the caller translates each jaw by +/- half the opening.
    Pad coverage is unmeasured: a full-face envelope is used. Housing/mount
    dimensions remain approximate. A front rail and moving carriages connect
    the housing to the measured fingers; they do not extend the fingertip.
    """
    tcp_z, tip_length_m, finger_width_m, finger_thickness_m, pad_thickness_m = map(
        float, (tcp_z, tip_length_m, finger_width_m, finger_thickness_m, pad_thickness_m))
    stroke_m = float(stroke_m)
    dimensions = [tcp_z, tip_length_m, finger_width_m, finger_thickness_m, pad_thickness_m, stroke_m]
    if (not np.isfinite(dimensions).all() or min(dimensions) <= 0
            or tcp_z <= tip_length_m + .027):
        raise ValueError("그리퍼 그림 치수는 양수이고 TCP 길이에 팁·장착부가 들어가야 합니다")
    dark, metal, rubber = (45, 52, 62), (178, 188, 198), (38, 42, 48)
    mount = trimesh.creation.cylinder(radius=.033, height=.012, sections=48)
    mount.apply_translation([0, 0, -tcp_z + .006])
    parts = [('mount', mount, metal)]
    length = tcp_z - tip_length_m - .015 - .012
    # The 15 mm reserved after the housing is 9 mm rail + 6 mm carriage.
    # Previously the face was inside the housing and this entire gap was empty.
    rail_width = max(.094, stroke_m + 2 * (pad_thickness_m + finger_thickness_m))
    parts += [('housing', bevel_box([.068, .106, length], [0, 0, -tcp_z + .012 + length/2], .007), dark),
              ('face', bevel_box([.058, rail_width, .009], [0, 0, -tip_length_m - .0105], .001), metal),
              ('inset', bevel_box([.002, .063, length*.52], [.034, 0, -tcp_z + .012 + length*.52], .0005), (72, 82, 94))]
    for side, sign in [('left', 1), ('right', -1)]:
        carriage = trimesh.creation.box(extents=[finger_width_m, finger_thickness_m, .006])
        carriage.apply_translation([0, sign*(pad_thickness_m + finger_thickness_m/2),
                                    -tip_length_m - .003])
        finger = trimesh.creation.box(extents=[finger_width_m, finger_thickness_m, tip_length_m])
        finger.apply_translation([0, sign*(pad_thickness_m + finger_thickness_m/2), -tip_length_m/2])
        pad = trimesh.creation.box(extents=[finger_width_m, pad_thickness_m, tip_length_m])
        pad.apply_translation([0, sign*pad_thickness_m/2, -tip_length_m/2])
        parts += [(f'{side}/carriage', carriage, metal),
                  (f'{side}/finger', finger, metal), (f'{side}/tip', pad, rubber)]
    return parts
