#!/usr/bin/env python3
"""Record relocated bins in one manual session; never move or configure hardware.

Studio positions the arm. S freezes the scan pose/frame, then select its ROI;
Enter records the actual desired release pose. Writes evidence and a review
draft to outputs only. Insertion, calibration and base.yaml are untouched.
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
from efg.se3 import se3_to_xarm_pose
from scripts.check_geometry import physical_tool, read_pose, require_same_frame, require_stationary


def read_joints(robot):
    q = np.asarray(robot.get_joints_deg(), dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise RuntimeError('현재 관절각 7개를 읽지 못했습니다')
    return q


def record_stationary(robot, stream=None):
    before = read_pose(robot)
    q0 = read_joints(robot)
    time.sleep(.3)
    frame = stream.snapshot(timeout=5, fresh=True) if stream is not None else None
    q1 = read_joints(robot)
    after = read_pose(robot)
    require_stationary(before, after)
    # Redundant joints can move even if the camera/TCP remains stationary.
    if np.max(np.abs(q1-q0)) > .1:
        raise RuntimeError('기록 중 관절이 움직였습니다. Studio에서 정지한 뒤 다시 기록하세요')
    return dict(pose=after, joints_deg=q1.tolist(),
                created_utc=datetime.now(timezone.utc).isoformat()), frame


def review_values(cfg, scan, release, roi, raise_mm):
    """The taught pose is the actual final release, not a +100mm reference."""
    require_same_frame(scan['pose'], release['pose'])
    tip = np.asarray(release['pose']['T_base_flange']) @ physical_tool(cfg)
    return dict(
        status='recorded_for_review_not_applied',
        robot_home_joints_deg=scan['joints_deg'], scan_roi_px=list(roi),
        drop_joints_deg=release['joints_deg'], drop_height_offset_mm=0,
        intended_release_physical_tcp_mm_rad=list(se3_to_xarm_pose(tip)),
        previous_drop_height_offset_mm=cfg.get('drop', {}).get('height_offset_mm', 0),
        release_interpretation='Recorded pose is the actual desired release; adding the old height offset again would double-count it.',
        reported_pick_raise_mm=raise_mm,
        floor_and_workspace='Unresolved until recorded scene is reviewed; do not equate relative raise with absolute floor Z.',
        requires_review=['New scene, scan posture, workspace and floor/transport heights',
                         'Approach and transfer paths; taught endpoints are not path validation'])


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def scan_ui(robot, stream):
    import cv2
    name = 'New pick view: Studio move / S capture / Q cancel'
    print('1/2 Studio에서 새 pick 박스 내부가 보이도록 카메라를 옮기세요.', flush=True)
    print('정지 후 위치 제어 모드로 돌아와 영상 창에서 S. Q는 취소입니다.', flush=True)
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            rgb, _, _ = stream.snapshot(timeout=5, fresh=True)
            view = np.ascontiguousarray(rgb[:, :, ::-1]).copy()
            h, w = view.shape[:2]
            cv2.drawMarker(view, (w//2, h//2), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.imshow(name, view)
            key = cv2.waitKey(20) & 0xff
            if key in (27, ord('q')) or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                raise KeyboardInterrupt
            if key in (ord('s'), ord('S')):
                try:
                    return record_stationary(robot, stream)
                except RuntimeError as exc:
                    stream.raise_if_failed()
                    print(f'기록 보류: {exc}', flush=True)
    finally:
        cv2.destroyWindow(name)


def main():
    parser = add_config_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument('--pick-raise-mm', type=float, default=None,
                        help='사용자가 확인한 이전 대비 높이 증가량(mm); 절대 바닥 높이는 아님')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.pick_raise_mm is not None and (not np.isfinite(args.pick_raise_mm) or args.pick_raise_mm < 0):
        parser.error('--pick-raise-mm는 유한한 0 이상의 값이어야 합니다')
    cfg = config_from_args(args)
    if not cfg.get('calib', {}).get('undistort', False):
        parser.error('기존 보정 영상 설정 calib.undistort=true가 필요합니다')
    physical_tool(cfg)
    config_bytes = Path(cfg['_config_path']).read_bytes()
    calib_path = Path(cfg['calib']['hand_eye'])
    calib_hash = hashlib.sha256(calib_path.read_bytes()).hexdigest()

    import cv2
    from efg.camera_process import ProcessCameraStream
    from efg.experiment_runner import EquipmentLease
    from efg.robot import XArm7
    from efg.transforms import load_hand_eye

    out = args.out or ROOT/'outputs'/('bin_layout_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/'session.json', dict(status='started', config_path=cfg['_config_path'],
        config_sha256=hashlib.sha256(config_bytes).hexdigest(), hand_eye_path=str(calib_path),
        hand_eye_sha256=calib_hash, reported_pick_raise_mm=args.pick_raise_mm,
        hardware_commands='read only; manual Studio motion remains under user control'))
    print(f'새 배치 기록: {out}', flush=True)
    print('이 도구는 로봇·그리퍼 이동, 오류 해제, 설정 저장 명령을 보내지 않습니다.', flush=True)
    stream = None
    with EquipmentLease():
        robot = XArm7(cfg['robot']['ip'])
        try:
            stream = ProcessCameraStream(cfg, live=False)
            stream.start()
            scan, (rgb, depth, K) = scan_ui(robot, stream)
            stream.stop()
            stream = None
            T_base_cam = np.asarray(scan['pose']['T_base_flange']) @ load_hand_eye(str(calib_path))
            np.savez_compressed(out/'scan_frame.npz', rgb=rgb, depth_m=depth, K=K,
                                T_base_cam=T_base_cam, rectified=True)
            if not cv2.imwrite(str(out/'scan_rgb.png'), np.ascontiguousarray(rgb[:, :, ::-1])):
                raise OSError('스캔 이미지 저장 실패')
            save_json(out/'scan_pose.json', scan)
            print('정지 영상에서 실제 파지할 pick 박스 내부를 드래그하고 Enter를 누르세요.', flush=True)
            x, y, w, h = cv2.selectROI('New pick ROI: drag / Enter save / C cancel',
                np.ascontiguousarray(rgb[:, :, ::-1]), showCrosshair=True)
            cv2.destroyAllWindows()
            if w <= 0 or h <= 0:
                raise KeyboardInterrupt
            roi = [int(x), int(y), int(x+w), int(y+h)]
            save_json(out/'scan_roi.json', dict(scan_roi_px=roi))
            print('2/2 Studio에서 새 place 박스 위의 실제 놓을 위치·높이·방향으로 옮기세요.', flush=True)
            print('기존 +10cm를 여기서 따로 더하거나 빼지 마세요. 원하는 최종 자세 자체를 기록합니다.', flush=True)
            while True:
                input('정지 후 위치 제어 모드에서 터미널 Enter (취소 Ctrl+C): ')
                try:
                    release, _ = record_stationary(robot)
                    require_same_frame(scan['pose'], release['pose'])
                    break
                except RuntimeError as exc:
                    print(f'기록 보류: {exc}', flush=True)
            save_json(out/'release_pose.json', release)
        finally:
            try:
                if stream is not None:
                    stream.stop()
            finally:
                try:
                    robot.disconnect()
                finally:
                    cv2.destroyAllWindows()
    if Path(cfg['_config_path']).read_bytes() != config_bytes or hashlib.sha256(calib_path.read_bytes()).hexdigest() != calib_hash:
        raise RuntimeError('기록 중 설정/캘리브레이션 파일이 변경됐습니다. 원본 자료는 보존했고 통합은 보류합니다')
    review = review_values(cfg, scan, release, roi, args.pick_raise_mm)
    save_json(out/'layout_record.json', dict(kind='manual_bin_layout_v1', scan=scan, release=release,
        review=review, config_sha256=hashlib.sha256(config_bytes).hexdigest(), hand_eye_sha256=calib_hash))
    print(f'기록 완료: {out / "layout_record.json"}', flush=True)
    print('base.yaml은 유지했습니다. 이 기록으로 새 위치와 높이를 검토한 뒤 한 번에 반영합니다.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\n취소 — 완료된 기록은 보존하며 실행 설정은 바꾸지 않았습니다')
        raise SystemExit(130)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f'배치 기록 중단: {exc}', file=sys.stderr)
        raise SystemExit(1)
