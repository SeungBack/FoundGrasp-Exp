#!/usr/bin/env python3
"""Offline intrinsic/hand-eye fit, held-out validation, RGB-D plane comparison.

Writes candidates and evidence inside the collection folder, never the active
calibration. No device connection or motion. Every fifth view is held out.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from efg.config import load_config


def camera_fit(detector, images, indices, factory):
    objects, pixels = [], []
    for i in indices:
        corners, ids, _, _ = detector.detector.detectBoard(cv2.cvtColor(images[i], cv2.COLOR_BGR2GRAY))
        if ids is None or len(ids) < 12:
            raise ValueError(f'훈련 view {i}의 코너 부족')
        obj, uv = detector.board.matchImagePoints(corners, ids)
        objects.append(obj.astype(np.float32))
        pixels.append(uv.astype(np.float32))
    rms, K, D, _, _ = cv2.calibrateCamera(
        objects, pixels, (factory['width'], factory['height']),
        np.asarray(factory['K'], dtype=float), np.asarray(factory['D'], dtype=float),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3)
    result = dict(factory, K=K.tolist(), D=D.ravel().tolist(),
                  projection_model='opencv_brown_conrady', calibration_rms_px=float(rms),
                  source='calibrate_intrinsics.py method, held-out views excluded')
    return K, D, result


def validation(flange, camera_board, X, train, held_out):
    boards = [a @ X @ b for a, b in zip(flange, camera_board)]
    centre = np.mean([boards[i][:3, 3] for i in train], axis=0)
    rot = Rotation.from_matrix(np.stack([boards[i][:3, :3] for i in train])).mean()
    distances = [float(np.linalg.norm(boards[i][:3, 3]-centre)*1000) for i in held_out]
    angles = [float(np.degrees((rot.inv()*Rotation.from_matrix(boards[i][:3, :3])).magnitude()))
              for i in held_out]
    return dict(training_board_origin_base_m=centre.tolist(), held_out_translation_mm=distances,
                held_out_translation_rms_mm=float(np.sqrt(np.mean(np.square(distances)))),
                held_out_translation_max_mm=max(distances), held_out_rotation_deg=angles)


def depth_check(session, entries, detections, K, D, board, metadata):
    # Aligned Z16 retains native depth-camera Z; account for depth/color axes.
    extr = metadata['depth_to_color']
    R = np.array(extr['rotation']).reshape(3, 3, order='F')
    t = np.array(extr['translation'])
    s = board['square_len_m']
    xs = np.linspace(.3*s, (board['squares_x']-.3)*s, 13)
    ys = np.linspace(.3*s, (board['squares_y']-.3)*s, 17)
    obj = np.array([[x, y, 0.] for y in ys for x in xs])
    results = []
    for entry, det in zip(entries, detections):
        frame = np.load(session/'depth'/f"sample_{entry['index']:03d}.npz")
        T = det.T_cam_board
        uv = cv2.projectPoints(obj, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, D)[0].reshape(-1, 2)
        pixels = np.rint(uv).astype(int)
        rays = cv2.undistortPoints(pixels.astype(float).reshape(-1, 1, 2), K, D).reshape(-1, 2)
        rays = np.c_[rays, np.ones(len(rays))]
        n = T[:3, 2]
        expected = (n @ T[:3, 3]) / (rays @ n)
        item = dict(index=entry['index'], rgb_median_plane_depth_mm=float(np.median(expected)*1000))
        for name, unit in [('aligned_raw_z16', 'raw_units'), ('aligned_filtered_z16', 'filtered_units')]:
            depth = frame[name].astype(float) * float(frame[unit])
            errors, measured = [], []
            for (u, v), ray, predicted in zip(pixels, rays, expected):
                if not (2 <= u < depth.shape[1]-2 and 2 <= v < depth.shape[0]-2):
                    continue
                patch = depth[v-2:v+3, u-2:u+3]
                valid = patch[np.isfinite(patch) & (patch > 0)]
                if len(valid) < 20 or np.ptp(np.percentile(valid, [10, 90])) > .005:
                    continue
                z = (np.median(valid)+(R.T @ t)[2])/(R.T @ ray)[2]
                errors.append((z-predicted)*1000)
                measured.append(z*1000)
            item[name] = dict(valid_patches=len(errors),
                              median_measured_minus_rgb_mm=float(np.median(errors)) if errors else None,
                              median_color_axis_depth_mm=float(np.median(measured)) if measured else None)
        results.append(item)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    args = ap.parse_args()
    session = args.session.resolve()
    source = Path(load_config()['calib']['hand_eye']).parent.parent
    sys.path.insert(0, str(source))
    from heye.board import CharucoBoardDetector
    from heye.solver import solve_all_methods, leave_one_out, write_result_yaml
    cfg = yaml.safe_load((session.parent/'config.yaml').read_text())
    factory = yaml.safe_load((session/'intrinsics.yaml').read_text())
    entries = json.loads((session/'poses.json').read_text())
    if len(entries) < 20:
        raise ValueError('훈련/검증 분리에 필요한 20개 view 미만')
    images = [cv2.imread(str(session/'images'/f"sample_{e['index']:03d}.png")) for e in entries]
    if any(i is None for i in images):
        raise ValueError('저장 RGB 읽기 실패')
    flange = [np.array(e['T_base_flange']) for e in entries]
    held = list(range(4, len(entries), 5))
    train = [i for i in range(len(entries)) if i not in held]
    detector = CharucoBoardDetector(cfg['board'])
    K, D, intr = camera_fit(detector, images, train, factory)
    dets = [detector.detect(im, K, D, 12) for im in images]
    if any(d is None for d in dets):
        raise ValueError('새 내부 보정값으로 보드 검출 실패')
    cb = [d.T_cam_board for d in dets]
    results, best = solve_all_methods([flange[i] for i in train], [cb[i] for i in train])
    X = results[best]['X']
    if not np.isfinite(X).all():
        raise ValueError('유효하지 않은 손-눈 보정 결과')
    loo = leave_one_out([flange[i] for i in train], [cb[i] for i in train], best)
    summary = {name:r.get('spread', r) for name,r in results.items()}
    candidate = session.parent/'hand_eye_candidate.yaml'
    write_result_yaml(candidate, X, best, len(train), results[best]['spread'], loo,
                      summary, intr, cfg['board'])
    previous = yaml.safe_load((session.parent/'previous_hand_eye.yaml').read_text())
    old_intr = previous['camera_intrinsics']
    old_dets = [detector.detect(im, np.array(old_intr['K']), np.array(old_intr['D']), 12) for im in images]
    old_check = None
    if all(d is not None for d in old_dets):
        old_check = validation(flange, [d.T_cam_board for d in old_dets],
                               np.array(previous['T_flange_cam']['matrix']), train, held)
    metadata = json.loads((session/'rgbd_metadata.json').read_text())
    depths = depth_check(session, entries, dets, K, D, cfg['board'], metadata)
    report = dict(session=str(session), candidate=str(candidate), train_indices=train,
                  held_out_indices=held, intrinsics_rms_px=intr['calibration_rms_px'],
                  training_spread=results[best]['spread'],
                  new_validation=validation(flange, cb, X, train, held),
                  old_validation=old_check, depth_by_view=depths,
                  limits=['Held-out consistency is not independent physical metrology.',
                          'Depth comparison relies on board dimensions and newly fitted RGB intrinsics.',
                          'No active calibration or device parameters changed.'])
    path = session.parent/'validation.json'
    path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'depth_by_view'}, ensure_ascii=False, indent=2))
    for name in ('aligned_raw_z16','aligned_filtered_z16'):
        errors=[d[name]['median_measured_minus_rgb_mm'] for d in depths]
        errors=[e for e in errors if e is not None]
        print(name, 'view median error mm p10/median/p90:', np.percentile(errors,[10,50,90]).tolist())
    print('저장:',path)


if __name__ == '__main__':
    main()
