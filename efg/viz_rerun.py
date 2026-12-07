"""rerun 시각화 — 실시간 뷰어 + .rrd 기록.

  3D (base 좌표계, Z-up)
    world/robot/<link>     xArm7 메쉬 (MJCF 기구학, 로봇 관절각 폴링으로 실시간 갱신)
    world/robot/tcp        그리퍼 근사 형상 (본체·핑거 박스, 개방 폭 반영)
    world/camera           스캔 시 카메라 자세 · 점군
    world/live_clouds      이동 중 최신 N개 프레임 (프레임별 카메라 자세, 시각화 전용)
    world/camera/grasps    필터 통과 후보와 최종 선정 TOP 1 (동일 검출 기하)
  2D  world/camera/image   컬러 + ROI + 동일 후보 투영
  status / log / metrics    동작 단계, 실측 개방 폭, 검출 시간·후보 수 (성공 판정 미표시)
타임라인: elapsed(실행 후 경과 시간). 모든 기록 스레드가 같은 시간축을 쓴다.

뷰어 (rerun.viewer):
  web     rerun 웹 서버 프로세스를 띄우고(이미 있으면 재사용) 브라우저 주소를 출력.
          실행이 끝나도 서버는 남아 마지막 기록을 계속 볼 수 있다.
  native  rerun 네이티브 뷰어 실행 (디스플레이 필요)
  none    파일 기록만
"""
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from .console import row
from urllib.parse import urlencode

import numpy as np

from .config import get
from .postprocess import backproject
from .se3 import xarm_pose_to_se3
from .viz import gripper_segments_3d, score_colors

APP_ID = "exp_foundgrasp"
POINT_STRIDE = 2                # 점군 픽셀 간격
COL_SELECTED = (65, 215, 255)

def _port_open(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
        return True
    except OSError:
        return False


def _ensure_web_viewer(grpc, web, log_path, memory_limit):
    """고정 포트의 서버 재사용. 웹/데이터 서버 중 하나만 살아 있어도 복구한다."""
    if not (1 <= grpc <= 65535 and 1 <= web <= 65535) or grpc == web:
        raise ValueError("rerun.grpc_port/web_port는 서로 다른 고정 포트(1~65535)여야 합니다")
    grpc_ready, web_ready = _port_open(grpc), _port_open(web)
    if grpc_ready and web_ready:
        return
    command = [sys.executable, "-m", "rerun"]
    if not web_ready:
        command += ["--serve-web", "--web-viewer-port", str(web)]
        if grpc_ready:
            # URI가 있으면 웹 뷰어만 제공하고 기존 gRPC 서버에 연결한다.
            command += [f"rerun+http://127.0.0.1:{grpc}/proxy"]
    else:
        command += ["--serve-grpc"]
    command += ["--port", str(grpc), "--server-memory-limit", str(memory_limit)]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
    for _ in range(100):
        if _port_open(grpc) and _port_open(web):
            return
        if process.poll() is not None:
            break
        time.sleep(0.1)
    if process.poll() is None:
        # python -m rerun은 별도 CLI 자식을 실행하므로 프로세스 그룹을 정리한다.
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    raise RuntimeError(f"rerun 고정 포트 서버 시작 실패 ({web}/{grpc}). 로그: {log_path}")


def _project_segments(seg, K):
    p = np.asarray(seg).reshape(-1, 3)
    if not np.isfinite(p).all() or np.any(p[:, 2] <= 0):
        return None
    uv = p @ np.asarray(K).T
    return (uv[:, :2] / uv[:, 2:3]).reshape(-1, 2, 2)


class RerunViz:
    """rerun.enabled=false 면 모든 메서드가 아무것도 하지 않는다."""

    def __init__(self, cfg, run_name, out_dir=None):
        self.rr = None
        self.cfg = cfg
        self._robot_thread = None
        self._live_cloud_stream = None
        self._live_cloud_history = get(cfg, "rerun.live_cloud_history", 0)
        if (isinstance(self._live_cloud_history, bool)
                or not isinstance(self._live_cloud_history, (int, np.integer))
                or self._live_cloud_history < 0):
            raise ValueError("rerun.live_cloud_history는 0 이상의 정수여야 합니다")
        self._stop = threading.Event()
        self._open_width = 0.05
        self._gripper_mesh_tcp = None
        self._has_gripper_feedback = False
        self._stage = "Initializing"
        self._width_text = "No gripper measurement"
        self._score_text = "No candidates"
        self._epoch = time.monotonic()
        self._cycle = 0
        tcp = get(cfg, "robot.tcp_offset_mm_deg")
        if tcp is not None:
            tcp = np.asarray(tcp, dtype=float).copy()
            if tcp.shape != (6,) or not np.isfinite(tcp).all():
                raise ValueError("robot.tcp_offset_mm_deg는 유한한 6개 값이어야 합니다")
            tcp[3:] = np.radians(tcp[3:])
            self._tcp_offset = xarm_pose_to_se3(tcp)
        else:
            self._tcp_offset = np.eye(4)
            self._tcp_offset[2, 3] = float(get(cfg, "rerun.tcp_offset_m", 0.215))
        self._tip_length_m = float(get(cfg, "gripper.tip_length_mm", 80.)) / 1000
        if not np.isfinite(self._tip_length_m) or self._tip_length_m <= 0:
            raise ValueError("gripper.tip_length_mm는 유한한 양수여야 합니다")
        self._finger_dimensions = {}
        for name, default_mm in (("finger_width", 25.), ("finger_thickness", 6.),
                                 ("pad_thickness", 1.), ("stroke", 120.)):
            value_m = float(get(cfg, f"gripper.{name}_mm", default_mm)) / 1000
            if not np.isfinite(value_m) or value_m <= 0:
                raise ValueError(f"gripper.{name}_mm는 유한한 양수여야 합니다")
            self._finger_dimensions[f"{name}_m"] = value_m
        if not get(cfg, "rerun.enabled", True):
            return
        import rerun as rr
        import rerun.blueprint as rrb

        self.rr = rr
        rr.init(APP_ID, recording_id=run_name)
        grpc = int(get(cfg, "rerun.grpc_port", 9876))
        viewer = get(cfg, "rerun.viewer", "native")
        sinks = []
        if viewer == "web":
            web = int(get(cfg, "rerun.web_port", 9090))
            log_dir = Path(out_dir or get(cfg, "output.dir", "outputs"))
            _ensure_web_viewer(grpc, web, log_dir / "rerun_server.log",
                               get(cfg, "rerun.server_memory_limit", "2GiB"))
            query = urlencode({"url": f"rerun+http://127.0.0.1:{grpc}/proxy"})
            self.viewer_url = f"http://127.0.0.1:{web}/?{query}"
            row("Rerun", f"웹 뷰어 · {self.viewer_url}")
        elif viewer == "native":
            # rr.spawn reuses an existing listener; keep it separate from the
            # persistent web server so switching modes actually opens a window.
            grpc = int(get(cfg, "rerun.native_grpc_port", 9877))
            import rerun_cli
            executable = os.environ.get("RERUN_CLI_PATH") or str(
                Path(rerun_cli.__file__).parent / ("rerun.exe" if os.name == "nt" else "rerun"))
            rr.spawn(port=grpc, connect=False, hide_welcome_screen=True,
                     executable_path=executable)
            row("Rerun", "데스크톱 뷰어 · 별도 창")
        if viewer in ("web", "native"):
            sinks.append(rr.GrpcSink(f"rerun+http://127.0.0.1:{grpc}/proxy"))
        if get(cfg, "rerun.save_rrd", True) and out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            self.rrd_path = Path(out_dir) / f"{run_name}.rrd"
            sinks.append(rr.FileSink(str(self.rrd_path)))
            row("기록", str(self.rrd_path))
        blueprint = rrb.Blueprint(rrb.Horizontal(
            rrb.Tabs(
                rrb.Spatial3DView(origin="world", name="Robot / scene"),
                rrb.Spatial3DView(origin="world/camera", name="Grasp detail",
                                  contents=["world/camera/points", "world/camera/grasps/**"])),
            rrb.Vertical(
                rrb.Spatial2DView(origin="world/camera/image", name="Scan snapshot (not live)"),
                rrb.TextDocumentView(origin="status", name="Motion / gripper / score"),
                rrb.TimeSeriesView(origin="metrics", name="metrics"),
                rrb.TextLogView(origin="log", name="log"),
                row_shares=[5, 2, 2, 1]),
            column_shares=[3, 2]),
            rrb.TimePanel(timeline="elapsed", play_state="Following", expanded=False),
            rrb.SelectionPanel(expanded=False))
        rr.set_sinks(*sinks, default_blueprint=blueprint)
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        self._init_robot()

    def _stamp(self):
        # Rerun의 시간 설정은 스레드별이므로 각 기록 진입점에서 지정한다.
        self.rr.set_time("elapsed", duration=time.monotonic() - self._epoch)

    # ------------------------------------------------------------ 로봇
    def _init_robot(self):
        from .robot_model import XArm7Model

        rr = self.rr
        self.model = XArm7Model()
        for link in self.model.links:
            if link.mesh is not None:
                # GLB의 부품별 재질을 그대로 사용한다. albedo_factor를 주면
                # 제조사 모델의 흰 외장/회색 금속 구분이 덮어써진다.
                asset = (rr.Asset3D(path=str(link.mesh)) if link.mesh.suffix == ".glb"
                         else rr.Asset3D(path=str(link.mesh), albedo_factor=[0.85, 0.85, 0.88]))
                rr.log(f"world/robot/{link.name}",
                       asset,
                       static=True)
        self._log_gripper_shape()

    def _log_gripper_shape(self):
        """강성 핑거·안쪽 고무 패드 근사 (TCP 좌표계: z=접근, y=개폐)."""
        rr = self.rr
        self._stamp()
        tcp_z = float(self._tcp_offset[2, 3])
        geometry = (tcp_z, self._tip_length_m, tuple(self._finger_dimensions.items()))
        if self._gripper_mesh_tcp != geometry:
            from .gripper_visual import gripper_parts
            for name, mesh, color in gripper_parts(tcp_z, self._tip_length_m, **self._finger_dimensions):
                rr.log(f"world/robot/tcp/gripper/{name}", rr.Mesh3D(
                    vertex_positions=mesh.vertices, triangle_indices=mesh.faces,
                    vertex_normals=mesh.vertex_normals, albedo_factor=[c/255 for c in color]))
            self._gripper_mesh_tcp = geometry
        for name, sign in (("left", 1), ("right", -1)):
            rr.log(f"world/robot/tcp/gripper/{name}", rr.Transform3D(
                translation=[0, sign*self._open_width/2, 0]))

    def _log_status(self):
        if self.rr is None:
            return
        self._stamp()
        self.rr.log("status", self.rr.TextDocument(
            f"**{self._stage}** · Cycle {self._cycle}\n\n{self._width_text}\n\n{self._score_text}",
            media_type="text/markdown"))

    def log_stage(self, stage):
        self._stage = stage
        if self.rr is not None and stage in ('Returning for replanning', 'Stopped'):
            self._stamp()
            for path in ('world/targets', 'world/camera/grasps', 'world/camera/image/grasps'):
                self.rr.log(path, self.rr.Clear(recursive=True))
            self._score_text = 'No active target'
        self._log_status()


    def log_robot(self, q_rad, T_flange_tcp=None, *, T_base_tcp=None):
        if self.rr is None:
            return
        rr = self.rr
        q_rad = np.asarray(q_rad, dtype=float)
        if q_rad.shape != (7,) or not np.isfinite(q_rad).all():
            raise ValueError("로봇 관절각은 유한한 rad 값 7개여야 합니다")
        if T_flange_tcp is not None:
            self._tcp_offset = np.asarray(T_flange_tcp, dtype=float).copy()
        self._stamp()
        poses = self.model.link_poses(q_rad)
        for name, T in poses:
            rr.log(f"world/robot/{name}", rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]))
        # Links use the nominal display model; the live tool uses the cached
        # controller TCP. Do not apply the tool offset again to that report.
        T_tcp = (poses[-1][1] @ self._tcp_offset if T_base_tcp is None
                 else np.asarray(T_base_tcp, dtype=float))
        if T_tcp.shape != (4, 4) or not np.isfinite(T_tcp).all():
            raise ValueError('로봇 시각화 TCP는 유한한 4x4 자세여야 합니다')
        rr.log("world/robot/tcp", rr.Transform3D(translation=T_tcp[:3, 3], mat3x3=T_tcp[:3, :3]))

    def set_gripper_open(self, width_m):
        if self.rr is None:
            return
        self._open_width = float(width_m)
        self._log_gripper_shape()

    def start_robot_stream(self, robot, hz=10.0, gripper=None):
        """로봇 관절각 폴링 스레드 (xArm SDK 보고 스트림의 캐시 값 — 명령 송신 없음)."""
        if self.rr is None:
            return
        if hz <= 0:
            raise ValueError("로봇 시각화 갱신 주기는 양수여야 합니다")
        if self._robot_thread is not None:
            raise RuntimeError("로봇 시각화 스트림이 이미 시작되었습니다")
        self._tcp_offset = np.asarray(robot.T_flange_tcp, dtype=float).copy()
        self._log_gripper_shape()

        self._has_gripper_feedback = gripper is not None

        def loop():
            last_error = None
            last_gripper_stamp = None
            while not self._stop.is_set():
                try:
                    if not robot.arm.connected:
                        raise RuntimeError("Robot disconnected")
                    q = list(robot.arm.angles)[:7]
                    reported = getattr(robot.arm, 'position', None)
                    T_tcp = None
                    if reported is not None:
                        pose = np.asarray(reported, dtype=float).copy()
                        if pose.shape != (6,) or not np.isfinite(pose).all():
                            raise ValueError('Cached robot TCP must contain six finite values')
                        if not getattr(robot.arm, 'default_is_radian', True):
                            pose[3:] = np.radians(pose[3:])
                        T_tcp = xarm_pose_to_se3(pose)
                    self.log_robot(q, robot.T_flange_tcp, T_base_tcp=T_tcp)
                    if gripper is not None:
                        reading = gripper.visual_status
                        if reading is not None and reading[1] != last_gripper_stamp:
                            width, last_gripper_stamp = reading
                            self.set_gripper_open(width)
                            self._stamp()
                            self.rr.log("metrics/gripper_width_mm", self.rr.Scalars(width*1000))
                        if reading is not None:
                            age = max(0., time.monotonic()-reading[1])
                            self._width_text = f"Measured opening: **{reading[0]*1000:.1f} mm** · {age:.1f}s ago"
                            self._log_status()
                    if last_error is not None:
                        self.log_text("Robot pose visualization resumed")
                    last_error = None
                except Exception as exc:
                    message = f"Robot pose visualization update failed: {type(exc).__name__}: {exc}"
                    if message != last_error:
                        print(message, flush=True)
                        try:
                            self.log_text(f'Robot pose visualization update failed: {type(exc).__name__}; '
                                          'see terminal for details', level="WARN")
                        except Exception:
                            pass  # 시각화 오류가 로봇 제어를 중단하지 않게 한다.
                    last_error = message
                self._stop.wait(1.0 / hz)

        self._robot_thread = threading.Thread(target=loop, daemon=True)
        self._robot_thread.start()

    def start_live_cloud_stream(self, camera, robot, T_flange_cam):
        """Add a display-only stream; detector snapshots keep their own frame."""
        if self.rr is None or self._live_cloud_history == 0:
            return
        if self._live_cloud_stream is not None:
            raise RuntimeError("라이브 점군 스트림이 이미 시작되었습니다")
        from .live_pointcloud import LivePointCloudStream
        stream = LivePointCloudStream(
            self, camera, robot, T_flange_cam,
            history=self._live_cloud_history,
            hz=get(self.cfg, "rerun.live_cloud_hz", 5.),
            stride=get(self.cfg, "rerun.live_cloud_stride", 4))
        try:
            stream.start()
        except Exception as exc:
            try:
                stream.close()
            except Exception as cleanup_error:
                print(f"라이브 점군 정리 실패: {cleanup_error}", flush=True)
            message = f"라이브 점군 시작 실패: {exc}"
            print(message, flush=True)
            self.log_text(f'Live point cloud startup failed: {type(exc).__name__}; '
                          'see terminal for details', level="WARN")
            return
        self._live_cloud_stream = stream
        row("라이브 점군", f"최근 {self._live_cloud_history}프레임 · "
            f"{get(self.cfg, 'rerun.live_cloud_hz', 5):g} Hz · 파지용 스캔 별도 유지")

    def log_live_cloud(self, rgb, depth_m, K, T_base_cam, slot, captured_at):
        """One bounded history slot in its own capture frame, never under camera."""
        if self.rr is None:
            return
        if not 0 <= slot < self._live_cloud_history:
            raise ValueError("라이브 점군 슬롯이 설정한 이력 범위를 벗어났습니다")
        depth = np.where(np.isfinite(depth_m) & (depth_m > 0), depth_m, 0.)
        valid = depth > 0
        pts = backproject(depth, K)
        self._stamp()
        self.rr.log(f"world/live_clouds/frame_{slot}",
                    self.rr.Transform3D(translation=T_base_cam[:3, 3],
                                        mat3x3=T_base_cam[:3, :3]),
                    self.rr.Points3D(pts, colors=rgb[valid],
                                    radii=float(get(self.cfg, "rerun.point_radius_m", .0005))))
        self.rr.log("metrics/live_cloud_age_ms", self.rr.Scalars(
            max(0., time.monotonic() - captured_at) * 1000))

    def clear_live_clouds(self):
        if self.rr is not None:
            self._stamp()
            self.rr.log("world/live_clouds", self.rr.Clear(recursive=True))

    # ------------------------------------------------------------ 사이클
    def set_cycle(self, n):
        if self.rr is not None:
            self._cycle = int(n)
            self._stamp()
            self.rr.log("metrics/cycle", self.rr.Scalars(float(n)))

    def log_text(self, msg, level="INFO"):
        if self.rr is not None:
            self._stamp()
            self.rr.log("log", self.rr.TextLog(msg, level=level))

    def log_scan(self, rgb, depth_m, K, T_base_cam, roi_px=None):
        if self.rr is None:
            return
        rr = self.rr
        self._stamp()
        H, W = depth_m.shape
        rr.log("world/camera", rr.Transform3D(translation=T_base_cam[:3, 3],
                                              mat3x3=T_base_cam[:3, :3]))
        rr.log("world/camera/image", rr.Pinhole(image_from_camera=K, width=W, height=H,
                                                camera_xyz=rr.ViewCoordinates.RDF,
                                                image_plane_distance=0.1))
        rr.log("world/camera/image/rgb", rr.Image(rgb))
        rr.log("world/camera/image/roi", rr.Clear(recursive=True))
        if roi_px is not None:
            x1, y1, x2, y2 = [float(v) for v in roi_px]
            rr.log("world/camera/image/roi", rr.Boxes2D(
                array=[x1, y1, x2, y2], array_format=rr.Box2DFormat.XYXY,
                colors=[0, 200, 0], labels="ROI"))
        d = depth_m[::POINT_STRIDE, ::POINT_STRIDE]
        Ks = K.copy().astype(np.float64)
        Ks[:2] /= POINT_STRIDE
        valid = d > 0
        pts = backproject(d, Ks)
        cols = rgb[::POINT_STRIDE, ::POINT_STRIDE][valid]
        rr.log("world/camera/points", rr.Points3D(
            pts, colors=cols, radii=float(get(self.cfg, "rerun.point_radius_m", 0.0005))))
        for p in ("world/camera/grasps", "world/camera/image/grasps", "world/targets"):
            rr.log(p, rr.Clear(recursive=True))

    def log_candidates(self, gg, K, counts=None, detect_ms=None):
        """Record detector statistics, never draw unchecked candidate poses."""
        if self.rr is None:
            return
        rr = self.rr
        self._stamp()
        for path in ('world/camera/grasps', 'world/camera/image/grasps', 'world/targets'):
            rr.log(path, rr.Clear(recursive=True))
        self._score_text = f'Checking {len(gg)} candidates' if len(gg) else 'No candidates'
        self._log_status()
        for k, v in (counts or {}).items():
            rr.log(f"metrics/candidates/{k}", rr.Scalars(float(v)))
        if detect_ms is not None:
            rr.log("metrics/detect_ms", rr.Scalars(float(detect_ms)))

    def log_selected(self, gg_remaining, sel, K):
        """Show the selected grasp first, followed by remaining filtered candidates.

        The caller removes already rejected score ranks. All symbols use the
        original scan-camera grasp geometry; insertion-adjusted TCP geometry is
        deliberately not mixed into this candidate view. Only sel has undergone
        the robot checks, not every remaining candidate.
        """
        if self.rr is None:
            return
        rr = self.rr
        self._stamp()
        for path in ('world/targets', 'world/camera/grasps', 'world/camera/image/grasps'):
            rr.log(path, rr.Clear(recursive=True))
        count = min(len(gg_remaining), max(1, int(get(self.cfg, 'rerun.max_candidates', 50))))
        if not count:
            self._score_text = 'No candidates'
            self._log_status()
            return
        scores = np.array([float(gg_remaining[i].score) for i in range(count)])
        colors = score_colors(scores)
        # Reuse the same four-segment grasp symbol as the saved camera image.
        for i in range(count - 1, -1, -1):
            g = gg_remaining[i]
            selected = i == 0
            name = 'top1' if selected else f'candidate_{i + 1:02d}'
            path = f'world/camera/grasps/{name}'
            path_2d = f'world/camera/image/grasps/{name}'
            segments = gripper_segments_3d(g).reshape(-1, 2, 3)
            color = COL_SELECTED if selected else colors[i]
            rr.log(path, rr.LineStrips3D(
                segments, colors=color, radii=rr.Radius.ui_points(3.5 if selected else 1.)))
            uv = _project_segments(segments, K)
            if uv is not None:
                if selected:
                    rr.log(path_2d + '/halo', rr.LineStrips2D(
                        uv, colors=[250, 250, 250], radii=5., draw_order=49))
                rr.log(path_2d, rr.LineStrips2D(
                    uv, colors=color, radii=3. if selected else 1.,
                    draw_order=50 if selected else 0))
                if selected:
                    rr.log(path_2d + '/label', rr.Points2D(
                        [uv[-1, 1] + [10, -12]], colors=color,
                        radii=2., labels='TOP 1', draw_order=51))
            if selected:
                rr.log(path + '/label', rr.Points3D(
                    [g.translation], colors=color, radii=rr.Radius.ui_points(2), labels='TOP 1'))
        checked = getattr(sel, 'pick_plan', None) is not None
        check_text = 'motion checked' if checked else 'preview: motion unchecked'
        self._score_text = (f'{count} filtered candidates | TOP 1: score {sel.score:.3f}'
                            f' ({check_text})\n\nScore colors: {scores.min():.3f} - {scores.max():.3f}')
        if not self._has_gripper_feedback:
            self.set_gripper_open(sel.open_width_m)
            self._width_text = f"Preview opening (target): {sel.open_width_m*1000:.1f} mm"
        self._log_status()

    def log_outcome(self, gg_single, sel, outcome, reason=None):
        # 성공 판정은 신뢰도가 낮으므로 색/라벨/지표에 노출하지 않는다.
        self.log_stage("Stopped" if outcome == "abort" else "Cycle complete")

    def close(self):
        if self._live_cloud_stream is not None:
            try:
                self._live_cloud_stream.close()
            except Exception as exc:
                print(f"라이브 점군 종료 실패: {exc}", flush=True)
            self._live_cloud_stream = None
        self._stop.set()
        if self._robot_thread is not None:
            self._robot_thread.join(timeout=1)
        if self.rr is not None:
            try:
                self.rr.get_data_recording().flush()
            except Exception:
                pass
