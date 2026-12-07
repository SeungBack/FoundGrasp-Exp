"""xArm7 wrapper (xArm-Python-SDK, non-ROS).

Calibration records the FLANGE pose: the SDK reports the TCP pose including
any configured TCP offset, so the offset is read once and removed. This makes
the result (T_flange_cam) independent of whatever tool is mounted later.
"""

import time

import numpy as np

from .se3 import inv_se3, pose_delta, xarm_pose_to_se3
from .console import row
from .robot_status import RobotSetupError, controller_diagnostic, controller_fault_detail
from .motion_evidence import attach_motion_evidence


class XArm7:
    def __init__(self, ip):
        from xarm.wrapper import XArmAPI

        self.arm = XArmAPI(ip, is_radian=True, do_not_open=True)
        self._motion_initialized = False
        self._last_ik_failure = None
        self.motion_evidence = None
        try:
            underlying = self.arm._arm
            if (not callable(getattr(underlying, "clean_warn", None))
                    or not callable(getattr(underlying, "clean_error", None))
                    or not hasattr(underlying, "_first_report_over")):
                raise RobotSetupError("SDK 초기 보고 확인을 지원하지 않습니다. xArm SDK 인터페이스를 확인하세요")
            # SDK 1.18.4 clears warnings in _check_version during connect.
            # Preserve existing faults; do not make a faulted arm appear ready
            # only until its servo error relatches during TCP configuration.
            clean_warn, clean_error = underlying.clean_warn, underlying.clean_error
            underlying.clean_warn = lambda *args, **kwargs: 0
            underlying.clean_error = lambda *args, **kwargs: 0
            try:
                self.arm.connect()
            finally:
                underlying.clean_warn, underlying.clean_error = clean_warn, clean_error
            self._require_no_controller_error()
            deadline = time.monotonic() + 2.0
            while underlying._first_report_over is not True:
                if not self.arm.connected:
                    raise RobotSetupError("로봇 초기 보고 대기 중 연결이 끊겼습니다")
                if time.monotonic() >= deadline:
                    raise RobotSetupError("로봇 초기 보고 시간 초과 · " + controller_diagnostic(self.arm))
                time.sleep(.02)
            self._require_no_controller_error()
            # TCP is cached by the SDK. Before the first report its zeros are
            # placeholders; servo faults can also prevent the cache updating.
            self.tcp_offset = self._read_tcp_offset().tolist()
            self.T_flange_tcp = xarm_pose_to_se3(self.tcp_offset)
            try:
                self.motion_evidence = attach_motion_evidence(self.arm)
            except Exception as exc:
                # Optional diagnostics must not change startup or task motion.
                row("진단 기록", f"수동 보고 기록 시작 실패: {exc}")
        except BaseException as exc:
            try:
                self.arm.disconnect()
            except Exception:
                pass
            if isinstance(exc, (RobotSetupError, KeyboardInterrupt, SystemExit)):
                raise
            raise RobotSetupError(f"로봇 연결 초기화 실패: {exc}") from exc
        if np.linalg.norm(self.tcp_offset) > 1e-6:
            row("TCP", f"offset {self.tcp_offset} · 플랜지 좌표 자동 보정")

    def _require_no_controller_error(self):
        code, errors = self.arm.get_err_warn_code()
        if (code != 0 or not isinstance(errors, (list, tuple)) or len(errors) != 2
                or any(type(value) is not int for value in errors)):
            raise RobotSetupError(f"로봇 오류/경고 조회 실패(code={code}, values={errors})")
        if errors[0]:
            action = (" · 정지 원인을 해소한 뒤 python run.py --recover-c31로 1회 해제할 수 있습니다"
                      if errors[0] == 31 else " · xArm Studio에서 원인을 확인하세요")
            raise RobotSetupError("로봇 시작 불가 · " + controller_fault_detail(self.arm, *errors)
                                  + action)

    def _read_tcp_offset(self):
        try:
            value = np.asarray(self.arm.tcp_offset, dtype=float)
        except (TypeError, ValueError) as exc:
            raise RobotSetupError("TCP offset 보고값 판독 오류") from exc
        if value.shape != (6,) or not np.isfinite(value).all():
            raise RobotSetupError("TCP offset 보고값은 유한한 6개 값이어야 합니다")
        return value.copy()

    def get_tcp_pose(self):
        """Controller-reported TCP (4x4, meters), including configured offset.

        Kept for native command/path semantics. For an explicit encoder-based
        observation use get_joint_states plus controller FK, recorded separately.
        """
        code, pose = self.arm.get_position(is_radian=True)
        if code != 0:
            raise RuntimeError(f"get_position failed (code={code})")
        return xarm_pose_to_se3(pose), [float(v) for v in pose]

    def _require_configuration_idle(self, label):
        state_code, state = self.arm.get_state()
        queue_code, pending = self.arm.get_cmdnum()
        error_code, errors = self.arm.get_err_warn_code()
        if (state_code or queue_code or error_code or not errors or errors[0]
                or state not in (2, 4, 5) or pending != 0 or self.arm.mode != 0):
            detail = (" · " + controller_fault_detail(self.arm, *errors)
                      if not error_code and errors and errors[0] else "")
            raise RobotSetupError(
                f"{label} 설정 전/후 정지 상태 확인 실패 — 이동하지 않습니다 "
                f"(mode={self.arm.mode}, state={state}, error/warn={errors}, "
                f"pending={pending}, read_codes={[state_code, queue_code, error_code]}){detail}")

    def configure_collision_sensitivity(self, requested):
        """Apply the requested nonzero sensitivity without activating the arm.

        SDK 1.18.4's high-level setter unconditionally calls set_state(0), even
        with wait=False. Send its setting command alone after the idle check;
        accept only a successful ACK and matching controller report. No reset
        or persistent save: the configured value is checked on every run.
        """
        if type(requested) is not int or not 1 <= requested <= 5:
            raise ValueError('robot.collision_sensitivity는 1~5 정수여야 합니다')

        def read():
            value = self.arm.collision_sensitivity
            if type(value) is not int or not 0 <= value <= 5:
                raise RobotSetupError(f'충돌 감도 보고값 판독 오류: {value!r}')
            return value

        self._require_configuration_idle('충돌 감도')
        previous = actual = read()
        if actual != requested:
            reply = self.arm.core.set_collis_sens(requested)
            if (not isinstance(reply, (list, tuple)) or not reply
                    or type(reply[0]) is not int or reply[0] != 0):
                raise RobotSetupError(f'충돌 감도 설정 실패 (reply={reply!r}) · '
                                      + controller_diagnostic(self.arm))
            deadline = time.monotonic() + 2.0
            while True:
                self._require_configuration_idle('충돌 감도')
                actual = read()
                if actual == requested:
                    break
                if time.monotonic() >= deadline:
                    raise RobotSetupError(f'충돌 감도 설정 확인 시간 초과 '
                                          f'(요청={requested}, 보고={actual}) — 이동하지 않습니다')
                time.sleep(.02)
        self._require_configuration_idle('충돌 감도')
        row('충돌 감도', f'요청 {requested} · 이전 {previous} → 보고 {actual} · 적용 확인 완료')

    def configure_tcp_offset(self, offset_mm_deg):
        """Apply a measured tool frame while idle, then verify the SDK report.

        Configuration uses mm/degrees; this wrapper's cached TCP frame uses
        mm/radians. No movement, activation, error reset or persistent save is
        performed here. A failed readback must prevent subsequent motion.
        """
        try:
            requested = np.asarray(offset_mm_deg, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("robot.tcp_offset_mm_deg는 유한한 6개 값이어야 합니다") from exc
        if requested.shape != (6,) or not np.isfinite(requested).all():
            raise ValueError("robot.tcp_offset_mm_deg는 유한한 6개 값이어야 합니다")
        radians = requested.copy()
        radians[3:] = np.radians(radians[3:])
        target = xarm_pose_to_se3(radians)

        def matches(value):
            distance, angle = pose_delta(xarm_pose_to_se3(value), target)
            return distance <= 1e-5 and angle <= .001

        self._require_configuration_idle('TCP')
        actual = self._read_tcp_offset()
        if not matches(actual):
            # An explicit idle/empty-queue check precedes this setting command.
            # Avoid SDK waiting on previously failed movement feedback.
            code = self.arm.set_tcp_offset(requested.tolist(), is_radian=False, wait=False)
            if code != 0:
                raise RobotSetupError(f"TCP offset 설정 실패 (code={code}) · "
                                      + controller_diagnostic(self.arm) + " — 이동하지 않습니다")
            deadline = time.monotonic() + 2.0
            while True:
                self._require_configuration_idle('TCP')
                actual = self._read_tcp_offset()
                if matches(actual):
                    break
                if time.monotonic() >= deadline:
                    raise RobotSetupError(
                        f"TCP offset 설정 확인 시간 초과 — 이동하지 않습니다 "
                        f"(요청 mm/deg={requested.tolist()}, 보고 mm/rad={actual.tolist()})")
                time.sleep(.02)
        self._require_configuration_idle('TCP')
        self.tcp_offset = actual.tolist()
        self.T_flange_tcp = xarm_pose_to_se3(actual)
        row("TCP 설정", f"{requested.tolist()} mm/deg · 보고값 확인 완료")

    def get_joints_deg(self):
        """Read controller reference angles for native planning, in degrees.

        SDK get_servo_angle defaults to is_real=False. This is not a physical
        tracking-error measurement; feedback snapshots use get_joint_states.
        """
        code, angles = self.arm.get_servo_angle(is_radian=False)
        joints = np.asarray(angles, dtype=float)
        if code or joints.shape != (7,) or not np.isfinite(joints).all():
            raise RuntimeError(f"현재 관절 조회 실패 (code={code})")
        return joints

    def get_flange_pose(self):
        """T_base_flange (4x4, meters), with any TCP offset removed."""
        T_base_tcp, raw = self.get_tcp_pose()
        return T_base_tcp @ inv_se3(self.T_flange_tcp), raw

    def is_stationary(self, interval_s=0.3, max_pos_delta_mm=0.2, max_rot_delta_deg=0.05):
        T_a, _ = self.get_flange_pose()
        time.sleep(interval_s)
        T_b, _ = self.get_flange_pose()
        d_pos, d_rot = pose_delta(T_a, T_b)
        return d_pos * 1000.0 <= max_pos_delta_mm and d_rot <= max_rot_delta_deg

    # ------------------------------------------------------------------
    # Guarded motion (verify_touch.py / collect_samples_auto.py 전용)
    # ------------------------------------------------------------------
    def set_payload(self, weight_kg, com_mm=(0.0, 0.0, 0.0)):
        """TCP 페이로드(질량 kg / 무게중심 mm, 플랜지 기준)를 컨트롤러에 설정.

        충돌 감지(C31)의 이론 토크 계산에 쓰인다. Studio 설정과 별개로
        매 실행 시 적용되므로 서드파티 그리퍼도 안전하게 쓸 수 있다.
        """
        code = self.arm.set_tcp_load(float(weight_kg),
                                     [float(v) for v in com_mm])
        if code != 0:
            print(f"[robot] set_tcp_load 실패 (code={code}) — Studio에서 설정하세요")
        else:
            print(f"[robot] TCP payload 설정: {weight_kg}kg, CoM {list(com_mm)}mm")
        return code == 0

    def enable_motion(self):
        if self._motion_initialized:
            # Subsequent cycles need a readiness check, not another enable/reset.
            code, state = self.arm.get_state()
            err_code, errors = self.arm.get_err_warn_code()
            queue_code, pending = self.arm.get_cmdnum()
            enabled = self.arm.motor_enable_states
            if (code or err_code or queue_code or errors[0]
                    or state not in (0, 2) or pending != 0
                    or self.arm.mode != 0 or len(enabled) < 7
                    or not all(enabled[:7])):
                raise RuntimeError(
                    f"로봇 준비 상태 변경 — 자동 재활성화하지 않습니다 "
                    f"(state={state}, error={errors}, pending={pending})")
            return
        for command in (lambda: self.arm.motion_enable(enable=True),
                        lambda: self.arm.set_mode(0), lambda: self.arm.set_state(0)):
            code = command()
            if code != 0:
                raise RuntimeError(f"로봇 활성화 실패 (code={code})")
        time.sleep(0.5)
        self._motion_initialized = True

    def move_tcp_linear(self, pose_mm_rad, speed_mm_s=30):
        """Slow straight-line TCP move. pose = [x,y,z (mm), r,p,y (rad)]."""
        code = self.arm.set_position(
            x=pose_mm_rad[0], y=pose_mm_rad[1], z=pose_mm_rad[2],
            roll=pose_mm_rad[3], pitch=pose_mm_rad[4], yaw=pose_mm_rad[5],
            speed=speed_mm_s, is_radian=True, wait=True,
        )
        if code != 0:
            raise RuntimeError(f"set_position failed (code={code})")

    def move_tcp_linear_async(self, pose_mm_rad, speed_mm_s=30):
        """비차단 직선 TCP 이동. is_moving()으로 폴링, stop_motion()으로 중단."""
        code = self.arm.set_position(
            x=pose_mm_rad[0], y=pose_mm_rad[1], z=pose_mm_rad[2],
            roll=pose_mm_rad[3], pitch=pose_mm_rad[4], yaw=pose_mm_rad[5],
            speed=speed_mm_s, is_radian=True, wait=False,
        )
        if code != 0:
            print(f"[robot] set_position 거부 (code={code}, "
                  f"controller error={self.arm.error_code}) — 에러 정리")
            self.arm.clean_error()
            self.arm.set_state(0)
        return code == 0

    def move_joints(self, angles_deg, speed_deg_s=20, acc_deg_s2=50):
        """조인트 목표(deg)로 차단 이동. 실패 시 예외.

        낮은 기본 가속도(50 deg/s^2): 페이로드 관성에 의한 토크 스파이크로
        충돌 감지(C31)가 오작동하는 것을 줄인다.
        """
        code = self.arm.set_servo_angle(
            angle=[float(a) for a in angles_deg],
            speed=float(speed_deg_s), mvacc=float(acc_deg_s2),
            is_radian=False, wait=True,
        )
        if code != 0:
            raise RuntimeError(f"set_servo_angle failed (code={code}, "
                               f"controller error={self.arm.error_code})")

    def _flange_to_tcp_pose(self, T_base_flange):
        """set_position은 TCP 기준이므로 플랜지 목표를 TCP 목표로 변환한다."""
        from .se3 import se3_to_xarm_pose

        return se3_to_xarm_pose(T_base_flange @ self.T_flange_tcp)

    def check_flange_ik(self, T_base_flange):
        """목표 플랜지 자세의 IK 가능 여부 (SDK 미지원 시 True로 통과)."""
        pose = self._flange_to_tcp_pose(T_base_flange)
        try:
            code, _ = self.arm.get_inverse_kinematics(
                pose, input_is_radian=True, return_is_radian=True)
        except AttributeError:
            return True
        return code == 0

    @property
    def last_ik_failure(self):
        """Diagnostic for the most recent IK query; None after a valid result."""
        return getattr(self, "_last_ik_failure", None)

    def flange_ik_joints_deg(self, T_base_flange):
        """목표 플랜지 자세의 IK 관절해 (deg 리스트). 실패/미지원 시 None.

        관절 이동량 비교(예: 등가 자세 중 손목 회전 최소 선택)에 사용한다.
        시드는 현재 관절 자세(SDK 내부)이다.
        """
        self._last_ik_failure = None
        pose = self._flange_to_tcp_pose(T_base_flange)
        target = f"TCP(mm/rad)={np.round(pose, 6).tolist()}"
        solve = getattr(self.arm, "get_inverse_kinematics", None)
        if not callable(solve):
            self._last_ik_failure = f"SDK IK API 미지원, {target}"
            return None
        code, angles = solve(pose, input_is_radian=True, return_is_radian=True)
        if code != 0:
            self._last_ik_failure = f"SDK code={code}, {target}"
            return None
        try:
            joints = np.asarray(angles, dtype=float)
        except (TypeError, ValueError):
            joints = np.empty(0)
        if joints.shape != (7,) or not np.isfinite(joints).all():
            self._last_ik_failure = f"SDK code={code}, 유한한 7개 관절각이 아님, {target}"
            return None
        return np.degrees(joints).tolist()

    def move_flange(self, T_base_flange, speed_mm_s=60, acc_mm_s2=None):
        """플랜지를 목표 SE(3)로 직선 이동. 실패 시 예외 대신 False 반환."""
        pose = self._flange_to_tcp_pose(T_base_flange)
        code = self.arm.set_position(
            x=pose[0], y=pose[1], z=pose[2],
            roll=pose[3], pitch=pose[4], yaw=pose[5],
            speed=speed_mm_s, is_radian=True, wait=True,
            **({"mvacc": float(acc_mm_s2)} if acc_mm_s2 is not None else {}),
        )
        if code != 0:
            self.arm.clean_error()
            self.arm.set_state(0)
        return code == 0

    def move_flange_async(self, T_base_flange, speed_mm_s=60):
        """비차단 이동 시작. is_moving()으로 완료를 폴링하고,
        stop_motion()으로 언제든 즉시 중단할 수 있다."""
        pose = self._flange_to_tcp_pose(T_base_flange)
        code = self.arm.set_position(
            x=pose[0], y=pose[1], z=pose[2],
            roll=pose[3], pitch=pose[4], yaw=pose[5],
            speed=speed_mm_s, is_radian=True, wait=False,
        )
        if code != 0:
            print(f"[robot] set_position 거부 (code={code}, "
                  f"controller error={self.arm.error_code}) — 에러 정리")
            self.arm.clean_error()
            self.arm.set_state(0)
        return code == 0

    def move_joints_async(self, angles_deg, speed_deg_s=20, acc_deg_s2=50):
        """조인트 목표(deg)로 비차단 이동. is_moving()으로 폴링, stop_motion()으로 중단."""
        code = self.arm.set_servo_angle(
            angle=[float(a) for a in angles_deg],
            speed=float(speed_deg_s), mvacc=float(acc_deg_s2),
            is_radian=False, wait=False,
        )
        if code != 0:
            print(f"[robot] set_servo_angle 거부 (code={code}, "
                  f"controller error={self.arm.error_code}) — 에러 정리")
            self.arm.clean_error()
            self.arm.set_state(0)
        return code == 0

    def is_moving(self):
        code, state = self.arm.get_state()
        return code == 0 and state == 1  # 1 = IN_MOTION

    def stop_motion(self):
        """모션 즉시 정지 + 컨트롤러 명령 큐 제거.
        이후 다시 움직이려면 resume_after_stop() 을 호출해야 한다."""
        try:
            self.arm.set_state(4)  # 4 = STOP
        except Exception as e:  # 정지 요청은 어떤 상황에서도 예외로 죽으면 안 됨
            print(f"[robot] stop_motion 실패: {e} — 비상정지 버튼을 사용하세요")

    def resume_after_stop(self):
        self.arm.clean_warn()
        self.arm.clean_error()
        self.arm.motion_enable(enable=True)
        self.arm.set_state(0)
        time.sleep(0.5)

    def disconnect(self):
        try:
            evidence = getattr(self, 'motion_evidence', None)
            if evidence is not None:
                evidence.close()
        except Exception as exc:
            print(f"[robot] 보고 기록 해제 실패: {exc}")
        finally:
            self.arm.disconnect()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.disconnect()
