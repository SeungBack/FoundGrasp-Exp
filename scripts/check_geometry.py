#!/usr/bin/env python3
"""One-point, noncontact camera/physical-tip comparison. Never commands motion.

1. Put a small mark on a stationary rigid horizontal surface in view.
   --capture freezes a new RGB-D frame; click the mark and press Enter.
2. Using Studio, manually align the CLOSED fingertip centre above that same
   mark. Stop, measure its vertical gap, then --compare reference.json --gap-mm N.

The robot's reported TCP offset is removed and the measured physical tool offset
is applied in software only. No controller settings, errors or gripper state are
changed. A one-point residual cannot uniquely identify hand-eye, depth or TCP
error, nor validate the entire workspace. The reference must remain stationary.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from efg.config import add_config_args, config_from_args
from efg.se3 import inv_se3, pose_delta, xarm_pose_to_se3
from efg.worker_protocol import validate_camera_pose


def vector6(values):
    value = np.asarray(values, dtype=float)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError('유한한 6개 좌표가 필요합니다')
    return value


def physical_tool(cfg):
    value = vector6(cfg['robot']['tcp_offset_mm_deg']).copy()
    value[3:] = np.radians(value[3:])
    return xarm_pose_to_se3(value)


def read_pose(robot):
    """Only fresh getters. Cached offset must still match this connection."""
    arm = robot.arm
    code, errors = arm.get_err_warn_code()
    scode, state = arm.get_state()
    qcode, pending = arm.get_cmdnum()
    if (code != 0 or not isinstance(errors, (list, tuple)) or len(errors) != 2
            or errors[0] != 0 or scode != 0 or state not in (2, 4, 5)
            or qcode != 0 or pending != 0 or arm.mode != 0):
        raise RuntimeError(f'정지·빈 큐·오류 없음 확인 실패: state={state}, pending={pending}, error/warn={errors}')
    offset = vector6(arm.tcp_offset)
    if not np.allclose(offset, robot.tcp_offset, atol=1e-6, rtol=0):
        raise RuntimeError('측정 중 TCP 설정이 변경됐습니다. 다시 캡처하세요')
    world = vector6(arm.world_offset)
    if np.max(np.abs(world[3:5])) > 1e-6:
        raise RuntimeError('World offset에 기울임이 있어 수직 간격 비교를 적용할 수 없습니다')
    T_tcp, raw = robot.get_tcp_pose()
    T_flange = validate_camera_pose(T_tcp @ inv_se3(xarm_pose_to_se3(offset)))
    return {'T_base_flange': T_flange.tolist(), 'raw_tcp_mm_rad': list(raw),
            'controller_tcp_offset_mm_rad': offset.tolist(), 'world_offset_mm_rad': world.tolist(),
            'state': state, 'warning': errors[1]}


def require_same_frame(before, after):
    for key in ('controller_tcp_offset_mm_rad', 'world_offset_mm_rad'):
        if not np.allclose(vector6(before[key]), vector6(after[key]), atol=1e-6, rtol=0):
            raise RuntimeError('측정 도중 좌표계 설정이 변경됐습니다')


def require_stationary(before, after):
    require_same_frame(before, after)
    distance, angle = pose_delta(np.asarray(before['T_base_flange']), np.asarray(after['T_base_flange']))
    if distance > .0002 or angle > .05:
        raise RuntimeError(f'측정 도중 로봇 위치가 변했습니다 ({distance*1000:.2f}mm, {angle:.2f}deg)')


def reference_point(depth, K, T_base_cam, pixel):
    """Median axial depth on a small, locally smooth patch; no hole filling."""
    depth, K = np.asarray(depth), np.asarray(K, dtype=float)
    if (depth.ndim != 2 or K.shape != (3, 3) or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], [0, 0, 1])):
        raise ValueError('깊이 영상 또는 K가 잘못되었습니다')
    T = validate_camera_pose(T_base_cam)
    u, v = pixel
    if not (int(u) == u and int(v) == v and 2 <= u < depth.shape[1]-2 and 2 <= v < depth.shape[0]-2):
        raise ValueError('화면 안쪽의 표식을 선택하세요')
    u, v = int(u), int(v)
    patch = depth[v-2:v+3, u-2:u+3]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if len(valid) < 20:
        raise ValueError('표식 주변 깊이가 부족합니다. 평평하고 깊이가 보이는 지점을 선택하세요')
    lo, hi = np.percentile(valid, [10, 90])
    if hi - lo > .005:
        raise ValueError('표식 주변 깊이 차이가 큽니다. 물체·모서리를 피해서 선택하세요')
    z = float(np.median(valid))
    p_cam = np.linalg.solve(K, [u, v, 1.]) * z
    p_base = T[:3, :3] @ p_cam + T[:3, 3]
    return {'pixel_uv': [u, v], 'p_cam_m': p_cam.tolist(), 'p_base_m': p_base.tolist(),
            'depth_median_mm': z*1000, 'depth_p10_p90_mm': [lo*1000, hi*1000],
            'valid_depth_pixels': len(valid)}


def compare_point(reference, pose, tool, gap_mm):
    if not np.isfinite(gap_mm) or gap_mm <= 0:
        raise ValueError('--gap-mm에는 정지 후 실측한 양수 수직 간격(mm)이 필요합니다')
    if reference.get('kind') != 'geometry_reference_v1':
        raise ValueError('이 도구에서 캡처한 reference.json이 필요합니다')
    # Controller TCP may legitimately differ between capture and comparison;
    # each pose has its own removed offset. The world frame must remain fixed.
    if not np.allclose(vector6(reference['pose']['world_offset_mm_rad']),
                       vector6(pose['world_offset_mm_rad']), atol=1e-6, rtol=0):
        raise ValueError('캡처 이후 World offset이 변경됐습니다. 기준점을 다시 캡처하세요')
    if not np.allclose(validate_camera_pose(reference['T_flange_physical_tip']),
                       validate_camera_pose(tool), atol=1e-8, rtol=0):
        raise ValueError('캡처 이후 실측 TCP 설정이 변경됐습니다. 기준점을 다시 캡처하세요')
    actual = validate_camera_pose(pose['T_base_flange']) @ tool
    tilt = np.degrees(np.arccos(np.clip(-actual[2, 2], -1, 1)))
    if tilt > 2.:
        raise ValueError(f'팁이 수직 아래 방향에서 {tilt:.1f}도 기울었습니다. 수직 자세에서 비교하세요')
    camera_point = np.asarray(reference['point']['p_base_m'], dtype=float)
    if camera_point.shape != (3,) or not np.isfinite(camera_point).all():
        raise ValueError('기준점 좌표가 잘못되었습니다')
    surface = actual[:3, 3] - [0, 0, gap_mm/1000]
    error = (surface - camera_point)*1000
    return {'measured_vertical_gap_mm': float(gap_mm), 'physical_tip_tilt_deg': float(tilt),
            'physical_tip_base_mm': (actual[:3, 3]*1000).tolist(),
            'surface_from_tip_and_gap_mm': (surface*1000).tolist(),
            'camera_reference_base_mm': (camera_point*1000).tolist(),
            'residual_measured_minus_camera_mm': error.tolist(),
            'residual_norm_mm': float(np.linalg.norm(error)),
            'interpretation': 'One-point residual including manual alignment/gap uncertainty; no automatic calibration or pass/fail.'}


def capture_stationary(cfg):
    from efg.camera_process import ProcessCameraStream
    from efg.experiment_runner import EquipmentLease
    from efg.robot import XArm7
    from efg.transforms import load_hand_eye

    if not cfg.get('calib', {}).get('undistort', False):
        raise ValueError('이 점검은 calib.undistort=true인 보정 영상을 사용합니다')
    with EquipmentLease():
        robot = XArm7(cfg['robot']['ip'])  # No connect_robot(): that would configure TCP/payload.
        stream = None
        try:
            read_pose(robot)
            stream = ProcessCameraStream(cfg, live=False)
            stream.start()
            stream.snapshot(timeout=10, fresh=True)
            before = read_pose(robot)
            time.sleep(.35)
            rgb, depth, K = stream.snapshot(timeout=5, fresh=True)
            after = read_pose(robot)
            require_stationary(before, after)
            T = np.asarray(after['T_base_flange']) @ load_hand_eye(cfg['calib']['hand_eye'])
            return (rgb, depth, K, T), after
        finally:
            try:
                if stream is not None:
                    stream.stop()
            finally:
                robot.disconnect()


def sample_stationary(cfg):
    from efg.experiment_runner import EquipmentLease
    from efg.robot import XArm7

    with EquipmentLease():
        robot = XArm7(cfg['robot']['ip'])
        try:
            before = read_pose(robot)
            time.sleep(.3)
            after = read_pose(robot)
            require_stationary(before, after)
            return after
        finally:
            robot.disconnect()


def select_pixel(rgb, depth, K, T):
    import cv2
    window = 'Geometry reference: click mark, Enter save, Q cancel'
    selected = []
    def click(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected[:] = [x, y]
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, click)
    try:
        while True:
            vis = np.ascontiguousarray(rgb[:, :, ::-1]).copy()
            if selected:
                cv2.drawMarker(vis, tuple(selected), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.imshow(window, vis)
            key = cv2.waitKey(30) & 0xff
            if key in (27, ord('q')) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt
            if key in (10, 13) and selected:
                try:
                    return reference_point(depth, K, T, selected)
                except ValueError as exc:
                    print(exc, flush=True)
    finally:
        cv2.destroyAllWindows()


def main():
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--capture', action='store_true')
    mode.add_argument('--compare', type=Path, metavar='REFERENCE_JSON')
    parser.add_argument('--gap-mm', type=float, help='표식과 닫힌 팁 중앙 사이의 실측 수직 간격')
    parser.add_argument('--out', type=Path, help='새 결과 디렉터리')
    args = parser.parse_args()
    if args.compare and (args.gap_mm is None or not np.isfinite(args.gap_mm) or args.gap_mm <= 0):
        parser.error('--compare에는 양수 --gap-mm 실측값이 필요합니다')
    if args.capture and args.gap_mm is not None:
        parser.error('--gap-mm는 --compare에서만 사용합니다')
    cfg = config_from_args(args)
    tool = physical_tool(cfg)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = args.out or ROOT / 'outputs' / f'geometry_check_{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    created = datetime.now(timezone.utc).isoformat()
    if args.capture:
        print('평평하고 단단한 면의 표식이 보이는 정지 자세에서 캡처합니다. 이동 명령은 보내지 않습니다.', flush=True)
        (rgb, depth, K, T), pose = capture_stationary(cfg)
        point = select_pixel(rgb, depth, K, T)
        np.savez_compressed(out/'frame.npz', rgb=rgb, depth_m=depth, K=K, T_base_cam=T, rectified=True)
        result = {'kind': 'geometry_reference_v1', 'created_utc': created,
                  'point': point, 'pose': pose, 'T_flange_physical_tip': tool.tolist(),
                  'hand_eye_file': cfg['calib']['hand_eye'],
                  'hand_eye_sha256': hashlib.sha256(Path(cfg['calib']['hand_eye']).read_bytes()).hexdigest(),
                  'assumptions': 'Rigid horizontal reference remains fixed; later tip centre aligned manually above same mark.'}
        path = out/'reference.json'
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
        print(f'카메라 기준점 XYZ: {np.round(np.array(point["p_base_m"])*1000, 2).tolist()} mm')
        print(f'저장: {path}')
        print('다음: Studio에서 닫힌 팁 중앙을 같은 표식의 수직 위에 정렬하고 정지한 뒤 간격을 실측하세요.')
        print(f'비교: python scripts/check_geometry.py --compare {path} --gap-mm <실측값>')
    else:
        reference = json.loads(args.compare.read_text())
        # Validate reference, tool and numeric inputs before opening hardware.
        if reference.get('kind') != 'geometry_reference_v1':
            raise ValueError('이 도구에서 캡처한 reference.json이 필요합니다')
        pose = sample_stationary(cfg)
        result = compare_point(reference, pose, tool, args.gap_mm)
        result.update(created_utc=created, reference=str(args.compare.resolve()), pose=pose)
        path = out/'comparison.json'
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
        print('차이(실측 기준 − 카메라 예측) XYZ:', np.round(result['residual_measured_minus_camera_mm'], 2).tolist(), 'mm')
        print(f'거리 차이: {result["residual_norm_mm"]:.2f} mm · 수동 정렬·간격 측정 오차 포함')
        print(f'저장: {path}')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('취소됨 — 이동 명령을 보내지 않았습니다')
        raise SystemExit(130)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f'점검 중단: {exc}', file=sys.stderr)
        raise SystemExit(1)
