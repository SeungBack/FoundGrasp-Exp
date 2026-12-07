#!/usr/bin/env python3
"""Run the existing hand-eye collector with RGB-D recording and fault stops.

--collect moves the robot using the existing calibration pose generator.
Starts from the current raised pose, returns there only on normal completion.
Never clears errors or writes the active calibration. q/ESC stops collection.
"""
import argparse
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from efg.camera import D435
from efg.config import load_config
from efg.experiment_runner import EquipmentLease
from efg.robot import XArm7
from efg.se3 import pose_delta
from scripts.check_geometry import read_pose


class CalibrationRobot(XArm7):
    """Legacy collector interface, without automatic fault reset/retry."""
    def check_flange_ik(self, target):
        return self.flange_ik_joints_deg(target) is not None

    def move_flange_async(self, target, speed_mm_s=60):
        self._require_no_controller_error()
        scode, state = self.arm.get_state()
        qcode, pending = self.arm.get_cmdnum()
        if scode or qcode or state not in (0, 2) or pending or self.arm.mode != 0:
            raise RuntimeError(f'이동 전 준비 상태 실패: state={state}, pending={pending}')
        tcp = target @ self.T_flange_tcp
        if not np.isfinite(tcp).all() or tcp[2, 3] < .25:
            raise RuntimeError('캘리브레이션 TCP 높이 250mm 하한 위반')
        self._target = tcp
        self._sent_at = time.monotonic()
        p = self._flange_to_tcp_pose(target)
        code = self.arm.set_position(
            x=p[0], y=p[1], z=p[2], roll=p[3], pitch=p[4], yaw=p[5],
            speed=min(float(speed_mm_s), 60.), mvacc=200., is_radian=True, wait=False)
        if code:
            raise RuntimeError(f'캘리브레이션 이동 거부: code={code}; 재시도 없음')
        return True

    def is_moving(self):
        ecode, errors = self.arm.get_err_warn_code()
        scode, state = self.arm.get_state()
        qcode, pending = self.arm.get_cmdnum()
        if ecode or scode or qcode or errors[0] or state not in (0, 1, 2):
            raise RuntimeError(f'캘리브레이션 중단: state={state}, error/warn={errors}')
        elapsed = time.monotonic() - self._sent_at
        if elapsed > 90:
            raise RuntimeError('캘리브레이션 이동 시간 초과')
        if state == 1 or pending:
            return True
        measured, _ = self.get_tcp_pose()
        distance, angle = pose_delta(measured, self._target)
        if distance > .001 or angle > .2:
            if elapsed < 2:
                return True
            raise RuntimeError(f'목표 미도착: {distance*1000:.2f}mm, {angle:.2f}deg')
        return False

    def resume_after_stop(self):
        raise RuntimeError('중단 후 자동 재활성화하지 않습니다')

    def __exit__(self, exc_type, *_):
        if exc_type is not None:
            self.stop_motion()
        self.disconnect()


def intrinsics(profile):
    v = profile.as_video_stream_profile().get_intrinsics()
    return dict(width=v.width, height=v.height, fx=v.fx, fy=v.fy,
                ppx=v.ppx, ppy=v.ppy, coeffs=list(v.coeffs), model=str(v.model))


class RGBDCamera:
    def __init__(self, width=1280, height=720, fps=30, warmup_frames=30):
        import pyrealsense2 as rs
        self.cam = D435(width, height, fps, postprocess=False,
                        warmup_frames=max(warmup_frames, 30))
        try:
            self.K = self.cam.K.astype(float)
            profile = self.cam.pipeline.get_active_profile()
            cp, dp = profile.get_stream(rs.stream.color), profile.get_stream(rs.stream.depth)
            ci = cp.as_video_stream_profile().get_intrinsics()
            self.D = np.asarray(ci.coeffs, dtype=float)
            self.width, self.height = width, height
            self.filters = [rs.disparity_transform(True), rs.spatial_filter(),
                            rs.temporal_filter(), rs.disparity_transform(False)]
            ex = dp.get_extrinsics_to(cp)
            self.metadata = dict(color=intrinsics(cp), depth=intrinsics(dp),
                                 depth_scale=self.cam.depth_scale,
                                 depth_to_color=dict(rotation=list(ex.rotation),
                                                     translation=list(ex.translation)),
                                 distortion_model=str(ci.model))
            self.packet = None
        except BaseException:
            self.cam.close()
            raise

    def get_frame(self):
        frames = self.cam.pipeline.wait_for_frames(2000)
        native = frames.get_depth_frame()
        aligned = self.cam.align.process(frames)
        color, raw = aligned.get_color_frame(), aligned.get_depth_frame()
        if not color or not raw or not native:
            raise RuntimeError('동일 frameset의 RGB-D 수신 실패')
        processed = raw
        for f in self.filters:
            processed = f.process(processed)
        self.packet = dict(
            image=np.asanyarray(color.get_data()).copy(),
            native_z16=np.asanyarray(native.get_data()).copy(),
            aligned_raw_z16=np.asanyarray(raw.get_data()).copy(),
            aligned_filtered_z16=np.asanyarray(processed.get_data()).copy(),
            native_units=float(native.get_units()), raw_units=float(raw.get_units()),
            filtered_units=float(processed.as_depth_frame().get_units()),
            color_number=color.get_frame_number(), depth_number=raw.get_frame_number(),
            color_timestamp_ms=color.get_timestamp(), depth_timestamp_ms=raw.get_timestamp())
        return self.packet['image']

    def get_fresh_frame(self):
        deadline = time.monotonic() + 2.
        while self.cam.pipeline.poll_for_frames():
            if time.monotonic() > deadline:
                raise RuntimeError('카메라 프레임 큐 비우기 시간 초과')
        return self.get_frame()

    def intrinsics_dict(self):
        return dict(K=self.K.tolist(), D=self.D.tolist(), width=self.width,
                    height=self.height, distortion_model=self.metadata['distortion_model'])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cam.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--collect', action='store_true', required=True,
                    help='현재 촬영 자세에서 실제 로봇을 움직이며 자동 수집')
    ap.add_argument('--num-poses', type=int, default=35)
    args = ap.parse_args()
    if not 15 <= args.num_poses <= 60:
        ap.error('--num-poses는 15~60')
    project = load_config()
    source = Path(project['calib']['hand_eye']).parent.parent
    sys.path.insert(0, str(source))
    from heye.storage import SampleSession
    spec = importlib.util.spec_from_file_location('handeye_auto', source/'scripts/collect_samples_auto.py')
    auto = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auto)
    out = ROOT/'outputs'/('recalibration_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=False)
    cfg = yaml.safe_load((source/'configs/handeye.yaml').read_text())
    cfg['output_dir'] = str(out)
    cfg['robot']['ip'] = project['robot']['ip']
    cfg['robot']['tcp_payload']['weight_kg'] = None
    cfg['auto_collection'].update(look_down_start=False, start_joints_deg=None,
                                  speed_mm_s=60, settle_s=1.0)
    path = out/'config.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    shutil.copy2(project['calib']['hand_eye'], out/'previous_hand_eye.yaml')
    active = {}

    class Camera(RGBDCamera):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            active['camera'] = self

    class Robot(CalibrationRobot):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            active['robot'] = self

    class Session(SampleSession):
        def append_sample(self, image, flange, raw):
            cam, robot = active['camera'], active['robot']
            if image is not cam.packet['image']:
                raise RuntimeError('RGB와 깊이의 캡처 불일치')
            pose = read_pose(robot)
            d, a = pose_delta(flange, np.asarray(pose['T_base_flange']))
            if d > .0002 or a > .05:
                raise RuntimeError('촬영 중 로봇 자세 변경')
            folder = Path(self.dir)/'depth'
            folder.mkdir(exist_ok=True)
            index = self.count()
            np.savez_compressed(folder/f'sample_{index:03d}.npz',
                                **{k:v for k,v in cam.packet.items() if k != 'image'})
            (Path(self.dir)/'rgbd_metadata.json').write_text(json.dumps(cam.metadata, indent=2)+'\n')
            return super().append_sample(image, flange, raw)

        def remove_last(self):
            removed = super().remove_last()
            if removed is not None:
                (Path(self.dir)/'depth'/f'sample_{removed:03d}.npz').unlink(missing_ok=True)
            return removed

    auto.XArm7, auto.RealSenseColorCamera, auto.SampleSession = Robot, Camera, Session
    # An interrupted calibration stays stopped at its current location.
    auto.ask_return_to_start = lambda *a, **kw: print('중단 — 현재 위치 유지, 자동 복귀 없음')
    sys.argv = [str(source/'scripts/collect_samples_auto.py'), '--config', str(path),
                '--num-poses', str(args.num_poses), '--no-look-down']
    print(f'기록 폴더: {out}', flush=True)
    with EquipmentLease():
        auto.main()


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError) as exc:
        print(f'재캘리브레이션 중단: {exc}', file=sys.stderr)
        raise SystemExit(1)
