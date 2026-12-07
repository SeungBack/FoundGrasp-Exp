"""KORAS 그리퍼 제어 — third_party/koras-gripper-wrapper 사본 사용 (원본 무수정).

그립 성공 판정: 전용 상태 비트가 없어, close 후 finger 위치가 완전 닫힘(0%)
전에 멈췄는지(finger_pos > 임계값)로 판정한다.

원본 래퍼를 그대로 쓰지 않고 자체 시퀀스를 두는 이유 (2026-07-21 실측):
- [핵심] Modbus의 Gripper Initialize(101)를 실행하면 이후 grip_close(103)의
  방향 학습이 반대(열림)로 손상된다 — 재현율 100%, Modbus 재초기화로 복구
  불가, 그리퍼 본체 버튼(I) 초기화로만 복구됨. 따라서 이 모듈은 기본적으로
  Modbus 초기화를 절대 보내지 않는다 (버튼 초기화 전제, 학습값은 전원
  차단까지 유지 — 매뉴얼 4.3).
- grip_open/초기화 스윕은 열림 끝단을 700~1200mA로 계속 누르는 미완료
  상태로 남고, 이 상태에서 후속 grip 명령이 무시된다 → 열기 동작은 항상
  set_finger_position(위치 제어, 저전류 정착 실측 확인)만 사용하고,
  grip_close는 실제 파지(접촉 정지·힘 제어)에만 쓴다.
- 원본 connect()는 초기화 스윕(실측 6.6초, 대기 한도 8초)이 끝나지 않았거나
  실패해도 True를 반환한다 → 스윕 도중 후속 명령이 나가면 상태가 꼬인다.
- 이동 명령은 Modbus ACK만으로는 실제 구동을 보장하지 못한다 → 전송 후
  이동 시작을 감지하고, 미감지 시 1회 재전송한다. 연결 시 close 방향을
  실측 점검(probe)해 방향 손상 상태로 로봇이 움직이는 것을 사전 차단한다.
- 개방 계열 이동은 목표 도달을 검증하고, 위치 불변 + 고전류 지속(기구 잼)이면
  모터를 정지시켜 보호한다. close는 물체 접촉으로 멈추는 게 정상이므로
  잼 보호 없이 정착만 기다린다.
"""
import math
import time

from .paths import KORAS_ROOT, add_vendor_paths
from .console import detail, row

add_vendor_paths(KORAS_ROOT)

from koras_gripper_wrapper import KorasGripper  # noqa: E402  (사본)

STALL_CURRENT_MA = 1100   # 이 이상 전류로
STALL_HOLD_S = 1.0        # 이 시간 이상 위치 불변이면 잼으로 판정 (개방 이동)
MOVE_TOL_TICKS = 4        # 위치 변화 감지 임계 (0.1% 단위)
INIT_TIMEOUT_S = 20.0     # 초기화 스윕 대기 한도 (실측 6.6초 + 여유)
CMD_START_TIMEOUT_S = 1.2 # 이동 명령 후 이 시간 내 이동 시작해야 함
# Force-hold -> opening may briefly keep squeezing the object. Bound both
# displacement and duration; a single status sample cannot establish direction.
RELEASE_REVERSE_DEADBAND_MM = 0.5
RELEASE_REVERSE_LIMIT_MM = 2.0
RELEASE_REVERSE_CONFIRM_S = 0.2


class GripperCtl:
    def __init__(self, cfg):
        g = cfg["gripper"]
        self.port = g["port"]
        self.slave_id = int(g["slave_id"])
        self.force_pct = float(g["force_pct"])
        self.speed_pct = float(g["speed_pct"])
        self.close_min_wait_s = float(g.get("close_min_wait_s", 0.3))
        if not 0.1 <= self.close_min_wait_s <= 10.0:
            raise ValueError("gripper.close_min_wait_s는 0.1~10초 범위여야 합니다")
        self.open_min_wait_s = float(g.get("open_min_wait_s", 0.1))
        if not 0.1 <= self.open_min_wait_s <= 10.0:
            raise ValueError("gripper.open_min_wait_s는 0.1~10초 범위여야 합니다")
        self.pre_open_min_wait_s = float(g.get("pre_open_min_wait_s", 0.1))
        if not 0.1 <= self.pre_open_min_wait_s <= 10.0:
            raise ValueError("gripper.pre_open_min_wait_s는 0.1~10초 범위여야 합니다")
        self.pre_open_reconnect_timeout_s = float(g.get("pre_open_reconnect_timeout_s", 3.0))
        if not 0 <= self.pre_open_reconnect_timeout_s <= 10.0:
            raise ValueError("gripper.pre_open_reconnect_timeout_s는 0~10초 범위여야 합니다")
        self.stroke_mm = float(g["stroke_mm"])
        self.release_mode = g.get("release_mode", "width")
        self.release_margin_mm = float(g.get("release_margin_mm", 5.0))
        self.release_confirm_s = float(g.get("release_confirm_s", 0.1))
        self.release_timeout_s = float(g.get("release_timeout_s", 5.0))
        self.release_full_open_tolerance_mm = float(g.get(
            "release_full_open_tolerance_mm", min(2., self.stroke_mm * .02)))
        if self.release_mode not in ("width", "full"):
            raise ValueError("gripper.release_mode는 width 또는 full이어야 합니다")
        if not math.isfinite(self.stroke_mm) or self.stroke_mm <= 0:
            raise ValueError("gripper.stroke_mm는 유한한 양수여야 합니다")
        if not 0 < self.release_margin_mm <= self.stroke_mm:
            raise ValueError("gripper.release_margin_mm는 0 초과, stroke_mm 이하여야 합니다")
        if not 0 <= self.release_full_open_tolerance_mm <= min(2., self.stroke_mm * .02):
            raise ValueError("gripper.release_full_open_tolerance_mm는 0~min(2mm, stroke의 2%) 범위여야 합니다")
        if not (0 <= self.release_confirm_s <= 2 and
                self.release_confirm_s < self.release_timeout_s <= 10):
            raise ValueError("릴리즈 확인 시간은 0~2초, timeout은 확인 시간 초과~10초여야 합니다")
        # 접근 시 개방 폭 여유 (mm). 구 설정(pre_open_margin_pct, 스트로크 %)이
        # 있으면 mm로 환산해 호환 — 전체 개방 접근은 주변 물체와 충돌 위험
        if "pre_open_margin_mm" in g:
            self.pre_open_margin_mm = float(g["pre_open_margin_mm"])
        else:
            self.pre_open_margin_mm = (
                float(g.get("pre_open_margin_pct", 10.0)) / 100.0
                * self.stroke_mm)
        self.grip_success_min_pct = float(g["grip_success_min_pct"])
        # "grip": 펌웨어 grip_open/close 사용(접촉 정지·힘 제어). "position":
        # set_finger_position만 사용 — grip 명령 계열 펌웨어 이상 시 폴백
        self.grip_mode = g.get("grip_mode", "grip")
        # 펌웨어 방향 반전 보정: true면 위치 명령/판독과 open/close를 소프트웨어에서
        # 뒤집는다. scripts/gripper_direction_check.py로 실측 후 설정할 것.
        self.invert = bool(g.get("invert", False))
        # 연결 시 초기화 스윕 실행 여부. 기본 false — Modbus 초기화는 grip_close
        # 방향 학습을 손상시키는 것이 실측 확인됨(모듈 docstring). 반드시 그리퍼
        # 버튼(I)으로 초기화할 것. true로 켜도 직후 방향 점검에서 손상이 걸러진다.
        self.initialize_on_connect = bool(g.get("initialize_on_connect", False))
        # 연결 시 close 방향 실측 점검 (grip 모드 전용, 핑거만 살짝 닫았다 폄)
        self.close_probe_on_connect = bool(g.get("close_probe_on_connect", True))
        self.g = KorasGripper(self.port, slave_id=self.slave_id)
        self._visual_status = None
        self._pending_pre_open = None
        self._close_metrics = None

    # --- 반전 보정 헬퍼: 이 모듈 안에서는 항상 "논리" 값(100=열림)을 쓴다 ---
    def _set_raw_open_pct(self, pct):
        """논리 개방률(0=닫힘, 100=열림)로 위치 명령 전송."""
        raw = round(pct * 10)
        if self.invert:
            raw = 1000 - raw
        return self.g.set_finger_position(max(0, min(1000, raw)))

    def _pos_pct(self, s):
        """상태에서 논리 개방률 판독."""
        return 100.0 - s.position if self.invert else s.position

    def _cmd_open(self):
        return self.g.grip_close() if self.invert else self.g.grip_open()

    def _cmd_close(self):
        return self.g.grip_open() if self.invert else self.g.grip_close()

    # --- 상태/진단 ---
    def _fmt_status(self, s):
        if s is None:
            return "status=None (상태 읽기 실패 — 통신/전원 점검)"
        return (f"pos {self._pos_pct(s):.1f}%, {s.motor_cur}mA, {s.voltage}V, "
                f"enabled={s.enabled}, initBusy={s.initialized}, "
                f"fault={s.fault}, bits=0b{s.states:010b}")

    @property
    def visual_status(self):
        """마지막 정상 판독 (개방 폭 m, monotonic 시각). 시각화에서 추가 Modbus I/O 없음."""
        return self._visual_status

    def _read_status(self):
        s = self.g.read_status()
        stamp = time.monotonic() if s is not None or self._close_metrics is not None else None
        if s is not None:
            self._visual_status = (self._pos_pct(s) / 100.0 * self.stroke_mm / 1000.0,
                                   stamp)
        if self._close_metrics is not None:
            metrics = self._close_metrics
            sample = self._close_status_snapshot(s, stamp)
            samples = metrics['status_samples']
            if len(samples) == 256:
                samples.pop(0)
                metrics['dropped_status_samples'] += 1
            samples.append(sample)
            metrics['status_sample_count'] += 1
        return s

    def _close_status_snapshot(self, status, stamp=None):
        """Copy an existing read; motor current is not arm force or grasp proof."""
        result = dict(host_monotonic_s=time.monotonic() if stamp is None else stamp,
                      available=status is not None)
        if status is None:
            return result
        for name in ('finger_pos', 'motor_cur', 'states', 'voltage'):
            try:
                value = float(getattr(status, name))
                result[name] = value if math.isfinite(value) else None
            except (AttributeError, TypeError, ValueError, OverflowError):
                result[name] = None
        try:
            position = float(self._pos_pct(status))
            result['logical_open_pct'] = position if math.isfinite(position) else None
        except (AttributeError, TypeError, ValueError, OverflowError):
            result['logical_open_pct'] = None
        return result

    def _require_status(self, retries=3):
        """상태 읽기 (재시도 포함). 실패 시 RuntimeError."""
        for _ in range(retries):
            s = self._read_status()
            if s is not None:
                return s
            time.sleep(0.2)
        raise RuntimeError(
            f"그리퍼 상태 읽기 실패 ({self.port}) — 전원(24V)·케이블·"
            f"slave_id({self.slave_id}) 점검")

    def probe(self):
        """포트만 열고 상태를 읽는다 (모터 명령 없음). gripper_test --status 용."""
        if not self.g.connect(initialize=False):
            raise RuntimeError(f"그리퍼 포트 열기 실패: {self.port}")
        return self._require_status()

    # --- 연결/초기화 ---
    def connect(self):
        """포트 열기 → 통신 확인 → enable → (옵션) 초기화 → 개방 기능 검증.

        초기화 스윕은 initialize_on_connect: true일 때만 실행한다 (전체 스트로크
        개폐, ~7초 — 핑거 주변 공간 확보 필수). 마지막의 개방 검증이 "명령이
        실제로 그리퍼를 움직이는가"를 확인하므로, 여기서 통과하면 이후 파지
        시퀀스에서 조용히 무동작하는 상황을 사전에 걸러낸다.
        """
        if not self.g.connect(initialize=False):
            raise RuntimeError(f"그리퍼 포트 열기 실패: {self.port}")
        s = self._require_status()
        row("그리퍼", self._fmt_status(s))
        if s.fault:
            raise RuntimeError(f"그리퍼 fault 상태 — 전원 재투입 필요 "
                               f"[{self._fmt_status(s)}]")
        if s.initialized:
            # 초기화 스윕이 아직 도는 중 (직전 세션/버튼 초기화 직후 등) — 완료 대기
            print("   초기화 스윕 진행 중 — 완료 대기...")
            self._wait_init_done(require_busy_seen=True)

        if not self.g.enable():
            time.sleep(0.2)
            if not self.g.enable():
                raise RuntimeError("그리퍼 enable 명령 전송 실패 (Modbus)")
        time.sleep(0.3)
        s = self._require_status()
        if not s.enabled:
            raise RuntimeError(
                f"enable 후에도 모터 비활성 — 펌웨어가 명령을 무시하는 상태. "
                f"전원 재투입 + 버튼(I) 초기화 후 재시도 [{self._fmt_status(s)}]")
        self._send_retry(lambda: self.g.set_speed(self.speed_pct), "속도 설정")
        self._send_retry(lambda: self.g.set_force(self.force_pct), "힘 설정")

        if self.initialize_on_connect:
            self._initialize()

        # 기능 검증 1: 위치 명령이 실제 동작하는지 (이미 열려 있으면 즉시 통과)
        if not self.open():
            s = self._read_status()
            self.g.stop()
            raise RuntimeError(
                f"그리퍼 개방 검증 실패 — 명령은 전송되나 동작하지 않음. "
                f"전원 재투입 + 버튼(I) 초기화 후 재시도 "
                f"[{self._fmt_status(s)}]")
        # 기능 검증 2: grip_close 방향 점검 (방향 손상 상태로 파지 진입 차단)
        if self.grip_mode == "grip" and self.close_probe_on_connect:
            self._probe_close_direction()
        return self

    def _probe_close_direction(self):
        """grip_close가 실제 '닫힘' 방향으로 동작하는지 실측 점검.

        90%에서 close를 보내 5% 이상 닫히기 시작하면 정상 — 즉시 위치 명령으로
        되돌려 개방한다. 열림 방향으로 움직이거나 무동작이면 펌웨어 방향 학습
        손상(Modbus 초기화 이력 등)이므로 즉시 실패시킨다.
        """
        if not (self._set_raw_open_pct(90.0) and
                self._wait_settle(min_wait_s=0.5)[0]):
            raise RuntimeError("close 방향 점검 준비 실패 (90% 이동 불가)")
        p0 = self._pos_pct(self._require_status())
        if not self._cmd_close():
            raise RuntimeError("close 방향 점검 실패 (Modbus 전송 오류)")
        verdict = "무동작"
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.5:
            s = self._read_status()
            if s is not None:
                p = self._pos_pct(s)
                if p <= p0 - 5.0:
                    verdict = "정상"
                    break
                if p >= p0 + 5.0:
                    verdict = "반전"
                    break
            time.sleep(0.05)
        self._set_raw_open_pct(100.0)  # close 중단 + 재개방 (위치 명령이 우선함)
        self._wait_settle(jam_protect=True)
        if verdict != "정상":
            self.g.stop()
            raise RuntimeError(
                f"grip_close 방향 점검 실패 ({verdict}) — 펌웨어 방향 학습 손상. "
                "복구: 그리퍼 본체 버튼(I)로 재초기화 (Modbus 초기화로는 복구 "
                "안 됨, 2026-07-21 실측). 임시 우회: gripper.grip_mode: "
                "\"position\"")
        row("방향 점검", "정상")

    def _initialize(self):
        """초기화 스윕 실행 + 완료까지 자체 대기 (원본 connect()의 8초 한도·
        실패 무시 문제를 피한다). 실패 시 RuntimeError.

        주의: Modbus 초기화는 grip_close 방향 학습을 손상시키는 것이 실측
        확인됨 — 가능하면 버튼(I) 초기화를 쓰고 이 경로는 피할 것. 실행해도
        직후 connect()의 close 방향 점검이 손상을 걸러낸다.
        """
        print("   그리퍼 초기화 스윕 실행 (~7초, 핑거 주변 확보)...")
        print("   경고: Modbus 초기화는 close 방향 학습을 손상시킬 수 있음 "
              "(버튼 초기화 권장)")
        if not self._send_retry(self.g.grip_initialize, "초기화"):
            raise RuntimeError("그리퍼 초기화 명령 전송 실패 (Modbus)")
        self._wait_init_done(require_busy_seen=False)
        time.sleep(0.3)

    def _wait_init_done(self, require_busy_seen):
        """초기화 busy 비트가 서고(관측) 내려갈 때까지 대기."""
        t0 = time.monotonic()
        saw_busy = require_busy_seen
        while time.monotonic() - t0 < INIT_TIMEOUT_S:
            s = self._read_status()
            if s is not None:
                if s.initialized:
                    saw_busy = True
                elif saw_busy:
                    return
            time.sleep(0.05)
        if saw_busy:
            self.g.stop()
            raise RuntimeError(
                f"그리퍼 초기화가 {INIT_TIMEOUT_S:.0f}초 내에 끝나지 않음 — "
                "스윕 걸림(잼) 의심. 전원 재투입 + 핑거 자유 상태에서 "
                "버튼(I) 초기화 권장")
        print("   경고: 초기화 busy 미관측 — 명령이 무시되었을 수 있음 "
              "(이후 개방 검증에서 확인)")

    def _send_retry(self, send_fn, desc):
        """명령 전송, Modbus 오류 시 1회 재시도."""
        if send_fn():
            return True
        print(f"   경고: {desc} 명령 전송 실패 — 재시도")
        time.sleep(0.2)
        return send_fn()

    def _move_cmd(self, send_fn, target_pct, desc, check=None, diagnostics=None, issued=None,
                  *, initial_status=None):
        """이동 명령 전송 + 실제 이동 시작 검증 (미시작 시 1회 재전송).

        이미 목표 근처면 이동이 없는 게 정상이므로 전송만 하고 성공 처리.
        diagnostics는 통신 실패와 정상 ACK 후 무동작/모터 오류를 구분한다.
        """
        def failed(communication=False):
            if diagnostics is not None:
                diagnostics['communication_failed'] = communication
            return False

        def unresponsive(acknowledged):
            if check:
                check()
            status = self._read_status()
            if check:
                check()
            print(f"경고: {desc} 명령이 동작하지 않음 — [{self._fmt_status(status)}]")
            healthy = (status is not None and status.enabled
                       and not status.fault and not status.initialized)
            return failed(communication=status is None or (not acknowledged and healthy))

        if issued is not None:
            # An early pre-open already sent attempt 1. Consume its ACK once;
            # retain the old status as the motion-start reference. A retry still
            # sends at most one additional command, exactly as the blocking path.
            s0, acknowledgement = issued
            first_ack = [acknowledgement]
            original_send = send_fn

            def send_fn():
                return first_ack.pop() if first_ack else original_send()
        if check:
            check()
        if issued is None:
            # grip() has just read/validated this status. Reuse that same-call
            # snapshot rather than add another synchronous Modbus round trip.
            s0 = self._read_status() if initial_status is None else initial_status
        if check:
            check()
        if s0 is None:
            print(f"경고: {desc} 시작 상태 읽기 실패 (Modbus)")
            return failed(communication=True)
        if s0.fault or not s0.enabled or s0.initialized:
            print(f"경고: {desc} 시작 상태 오류 — [{self._fmt_status(s0)}]")
            return failed()
        if self._reached(s0, target_pct):
            return True if send_fn() else unresponsive(acknowledged=False)
        acknowledged = False
        for attempt in (1, 2):
            if check:
                check()
            if not send_fn():
                print(f"   경고: {desc} 명령 전송 실패 (Modbus, {attempt}차)")
                time.sleep(0.2)
                continue
            acknowledged = True
            if self._motion_started(s0, check=check):
                return True
            print(f"   경고: {desc} 명령 후 이동 미감지 ({attempt}차) — 재전송")
            s0 = self._read_status()
        return unresponsive(acknowledged)

    def _motion_started(self, s0, timeout=CMD_START_TIMEOUT_S, check=None):
        """기준 상태 s0 대비 위치가 변하기 시작했는지 감지."""
        ref = None if s0 is None else s0.finger_pos
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if check:
                check()
            s = self._read_status()
            if s is not None:
                if ref is None:
                    ref = s.finger_pos
                elif abs(s.finger_pos - ref) > MOVE_TOL_TICKS:
                    return True
            time.sleep(0.05)
        return False

    def _wait_settle(self, timeout=10.0, jam_protect=False, min_wait_s=1.0, check=None):
        """자체 이동 대기. 반환 (settled, status).

        - 이동 시작 지연을 견디도록 min_wait_s 전에는 정착 판정하지 않음
        - jam_protect: 위치 불변 + 고전류가 STALL_HOLD_S 지속되면 모터 정지 후
          실패 반환 (개방 이동용 — close는 접촉 정지가 정상이라 쓰지 않음)
        """
        t0 = time.monotonic()
        last = None
        stable = 0
        stall_since = None
        s = None
        while time.monotonic() - t0 < timeout:
            if check:
                check()
            s = self._read_status()
            if s is None or s.fault:
                return False, s
            if last is not None:
                if abs(s.finger_pos - last) <= MOVE_TOL_TICKS:
                    stable += 1
                    if jam_protect and abs(s.motor_cur) > STALL_CURRENT_MA:
                        stall_since = stall_since or time.monotonic()
                        if time.monotonic() - stall_since > STALL_HOLD_S:
                            self.g.stop()
                            print("경고: 그리퍼 잼 감지 (위치 불변 + "
                                  f"{s.motor_cur}mA) — 모터 정지")
                            return False, s
                    else:
                        stall_since = None
                    if stable >= 3 and time.monotonic() - t0 >= min_wait_s:
                        return True, s
                else:
                    stable = 0
                    stall_since = None
            last = s.finger_pos
            time.sleep(0.05)
        return False, s

    def _reached(self, s, target_pct, tol_pct=8.0):
        return s is not None and abs(self._pos_pct(s) - target_pct) <= tol_pct

    def open(self):
        """완전 개방. 이동 시작 검증(재전송 1회) + 목표(100%) 도달 검증 + 잼 보호.

        grip 모드에서도 위치 명령을 쓴다 — grip_open은 열림 끝단을 고전류로
        계속 누르는 상태로 남아 이후 grip 명령이 무시되는 것이 실측 확인됨.
        """
        if not self._move_cmd(lambda: self._set_raw_open_pct(100.0),
                              100.0, "개방"):
            return False
        ok, s = self._wait_settle(jam_protect=True,
                                  min_wait_s=self.open_min_wait_s)
        if not (ok and self._reached(s, 100.0)):
            pos = None if s is None else round(self._pos_pct(s), 1)
            print(f"경고: 개방 실패 (finger {pos}%) — 그리퍼 상태 점검 필요")
            return False
        return True

    def _pre_open_pct(self, width_m):
        width_m = float(width_m)
        if not math.isfinite(width_m) or width_m < 0:
            raise ValueError('pre-open 폭은 유한한 0 이상의 값이어야 합니다')
        return min(100.0, (width_m * 1000.0 + self.pre_open_margin_mm)
                   / self.stroke_mm * 100.0)

    def begin_pre_open(self, width_m, check=None):
        """Send the position command early at the accepted, stationary scan pose.

        No thread, reconnect, initialization or arrival wait. The caller must
        still call pre_open for the SAME width before final approach. False
        means no healthy ACK; the usual verified retry/reconnect occurs there.
        """
        if self._pending_pre_open is not None:
            raise RuntimeError('이전 pre-open 도착 확인이 끝나지 않았습니다')
        pct = self._pre_open_pct(width_m)
        if check:
            check()
        status = self._read_status()
        if check:
            check()
        if (status is None or status.fault or not status.enabled or status.initialized):
            return False
        # Retain ownership before I/O, including an interrupted/lost ACK.
        pending = dict(pct=pct, status=status, acknowledged=False,
                       sent_at=time.monotonic())
        self._pending_pre_open = pending
        pending['acknowledged'] = bool(self._set_raw_open_pct(pct))
        return pending['acknowledged']

    def cancel_pre_open(self):
        """Cancel only an unconsumed early width command; never release a grasp."""
        if self._pending_pre_open is not None:
            self._pending_pre_open = None
            return self.g.stop()

    def pre_open(self, width_m, check=None, metrics=None):
        """Verify width before approach, optionally finishing an early command."""
        pending, self._pending_pre_open = self._pending_pre_open, None
        ok = False
        try:
            pct = self._pre_open_pct(width_m)
            if pending is not None and not math.isclose(pending['pct'], pct, abs_tol=1e-9):
                raise RuntimeError('미리 보낸 pre-open 폭과 최종 접근 폭이 다릅니다')
            if metrics is not None:
                metrics.update(early_command=pending is not None,
                               early_lead_s=(0. if pending is None else
                                             time.monotonic() - pending['sent_at']))
            issued = None if pending is None else (pending['status'], pending['acknowledged'])
            ok = self._finish_pre_open(width_m, check=check, issued=issued)
            return ok
        finally:
            if pending is not None and not ok:
                try:
                    self.g.stop()
                except Exception as exc:
                    print(f'경고: pre-open 중단 후 그리퍼 정지 실패 ({exc})')

    def _finish_pre_open(self, width_m, check=None, issued=None):
        """목표 그립 폭 + 여유(mm)만큼만 개방 — 접근 중 주변 충돌 최소화.

        시작·도달 검증 + 잼 보호 포함. 통신 실패만 포트를 재연결하고 한 번 재시도한다.
        """
        pct = self._pre_open_pct(width_m)
        detail(f"pre-open 목표: {pct:.0f}% (그립 폭 {width_m * 1000:.0f}mm + "
              f"여유 {self.pre_open_margin_mm:.0f}mm)")
        def attempt():
            nonlocal issued
            diagnostics = {}
            first, issued = issued, None
            if not self._move_cmd(lambda: self._set_raw_open_pct(pct), pct, "pre-open",
                                  check=check, diagnostics=diagnostics, issued=first):
                return False, diagnostics.get('communication_failed', False)
            ok, s = self._wait_settle(jam_protect=True,
                                      min_wait_s=self.pre_open_min_wait_s, check=check)
            if (ok and self._reached(s, pct) and s.enabled
                    and not s.fault and not s.initialized):
                return True, False
            pos = None if s is None else round(self._pos_pct(s), 1)
            print(f"경고: pre-open 실패 (목표 {pct:.0f}%, 실제 {pos}%) — 그리퍼 상태 점검 필요")
            return False, s is None

        ok, communication_failed = attempt()
        if ok or not communication_failed or not self.pre_open_reconnect_timeout_s:
            return ok
        if not self._reconnect_pre_open(check=check):
            return False
        if check:
            check()
        return attempt()[0]

    def _reconnect_pre_open(self, check=None):
        """Reopen a stale USB serial handle, with no enable/init/motor command.

        Only pre-open can use this recovery, before the final approach is queued.
        A fresh healthy status is required; a reconnected device is not proof of
        reaching the width. The caller must replay and verify that separately.
        The deadline bounds retries, not the duration of a blocking vendor call.
        """
        deadline = time.monotonic() + self.pre_open_reconnect_timeout_s
        row("그리퍼 통신", f"포트 재연결 시도 · 최대 {self.pre_open_reconnect_timeout_s:g}초")
        while time.monotonic() < deadline:
            if check:
                check()
            connected = False
            try:
                # connect() alone accepts pymodbus's stale non-None socket.
                # Closing first lets the by-id path resolve the re-enumerated tty.
                self.g.disconnect()
                if check:
                    check()
                if time.monotonic() >= deadline:
                    break
                connected = self.g.connect(initialize=False)
            except OSError as exc:
                detail(f"그리퍼 포트 재연결 대기: {exc}")
            if check:
                check()
            if time.monotonic() >= deadline:
                break
            if connected:
                status = self._read_status()
                if check:
                    check()
                if time.monotonic() >= deadline:
                    break
                if status is not None:
                    pct = self._pos_pct(status)
                    if (status.fault or not status.enabled or status.initialized
                            or not math.isfinite(pct) or not 0 <= pct <= 100):
                        print(f"경고: 재연결 후 그리퍼 상태 오류 — [{self._fmt_status(status)}]")
                        return False
                    row("그리퍼 통신", "재연결·상태 확인 완료 · 목표 폭 재확인")
                    return True
            time.sleep(min(.1, max(0., deadline - time.monotonic())))
        print("경고: 그리퍼 통신 복구 시간 초과 — 최종 접근하지 않습니다")
        return False

    def release(self, width_m, check=None):
        """Open fully, returning once the measured release clearance is reached.

        The remaining opening runs in firmware during the return trip. No timer
        alone declares release, and failure stops the finger command. The width
        threshold is a release assumption, not object-detachment sensing.
        """
        if check:
            check()
        if self.release_mode == "full":
            return self.open()
        width_mm = float(width_m) * 1000
        if not math.isfinite(width_mm) or width_mm < 0:
            raise ValueError("릴리즈 기준 폭은 유한한 0 이상의 값이어야 합니다")

        def send_open():
            if check:
                check()
            if time.monotonic() >= deadline:
                print("경고: 릴리즈 명령 전송 기한 초과 — 복귀하지 않습니다")
                return False
            return self._set_raw_open_pct(100.0)

        released = False
        try:
            s = self._read_status()
            if s is None or s.fault or not s.enabled:
                print("경고: 릴리즈 상태 확인 실패 — 복귀하지 않습니다")
                return False
            start_pct = self._pos_pct(s)
            if not math.isfinite(start_pct) or not 0 <= start_pct <= 100:
                print(f"경고: 릴리즈 시작 위치 판독 오류 — 복귀하지 않습니다 "
                      f"(raw={s.finger_pos}, {self._fmt_status(s)})")
                return False
            release_mm = min(self.stroke_mm, max(width_mm, start_pct * self.stroke_mm / 100)
                             + self.release_margin_mm)
            # Previous logs with a 100 mm stroke calibration plateaued at 98.2–98.9 mm.
            # Keep the tighter clearance tolerance for all non-saturated targets.
            at_limit = release_mm == self.stroke_mm
            clearance_tolerance_mm = min(.5, self.release_margin_mm * .1)
            tolerance_mm = (self.release_full_open_tolerance_mm if at_limit else
                            clearance_tolerance_mm)
            threshold_mm = release_mm - tolerance_mm
            start_mm = start_pct * self.stroke_mm / 100
            maximum_mm = minimum_mm = start_mm
            command_started = time.monotonic()
            deadline = command_started + self.release_timeout_s
            # One loop owns startup, direction, clearance and failure checks.
            # The generic _move_cmd accepts motion in either direction, which
            # cannot acknowledge an OPEN command during force-hold handover.
            if not self._send_retry(send_open, "릴리즈"):
                return False
            start_deadline = time.monotonic() + CMD_START_TIMEOUT_S
            retried = opening_seen = False
            reached_since = stall_since = reverse_since = None
            last = None
            while time.monotonic() < deadline:
                if check:
                    check()
                s = self._read_status()
                if s is None or s.fault or not s.enabled:
                    print("경고: 릴리즈 중 상태 읽기 실패/모터 오류 — 복귀하지 않습니다")
                    return False
                now = time.monotonic()
                pct = self._pos_pct(s)
                if not math.isfinite(pct) or not 0 <= pct <= 100:
                    print(f"경고: 릴리즈 위치 판독 범위 오류 — 복귀하지 않습니다 "
                          f"(시작 {start_pct:.2f}% → 현재 {pct:.2f}%, "
                          f"변화 {pct - start_pct:+.2f}%p, raw={s.finger_pos}, "
                          f"명령 후 {now - command_started:.3f}s, "
                          f"invert={self.invert}, {self._fmt_status(s)})")
                    return False
                width = pct * self.stroke_mm / 100
                maximum_mm, minimum_mm = max(maximum_mm, width), min(minimum_mm, width)
                if now >= deadline:
                    break
                opening_seen |= width > start_mm + MOVE_TOL_TICKS / 1000 * self.stroke_mm
                reverse_mm = maximum_mm - width
                if reverse_mm > RELEASE_REVERSE_DEADBAND_MM:
                    reverse_since = now if reverse_since is None else reverse_since
                else:
                    reverse_since = None
                if (reverse_mm > RELEASE_REVERSE_LIMIT_MM or
                        (reverse_since is not None and now - reverse_since >= RELEASE_REVERSE_CONFIRM_S)):
                    print(f"경고: 릴리즈 닫힘 방향 이동 감지 — 복귀하지 않습니다 "
                          f"(시작 {start_pct:.2f}% → 현재 {pct:.2f}%, raw={s.finger_pos}, "
                          f"최대 폭 대비 -{reverse_mm:.2f}mm, "
                          f"명령 후 {now - command_started:.3f}s, "
                          f"invert={self.invert}, {self._fmt_status(s)})")
                    return False
                if (last is not None and abs(s.finger_pos - last) <= MOVE_TOL_TICKS
                        and abs(s.motor_cur) > STALL_CURRENT_MA):
                    stall_since = now if stall_since is None else stall_since
                    if now - stall_since >= STALL_HOLD_S:
                        print("경고: 릴리즈 중 그리퍼 잼 — 복귀하지 않습니다")
                        return False
                else:
                    stall_since = None
                # A nearly full endpoint with high current is not evidence of
                # clearance: let the existing stall/timeout handling decide.
                clear = (width >= threshold_mm and reverse_since is None
                         and (not at_limit or (
                             abs(s.motor_cur) <= STALL_CURRENT_MA and
                             (opening_seen or start_mm >= self.stroke_mm - clearance_tolerance_mm))))
                if clear:
                    reached_since = now if reached_since is None else reached_since
                    if now - reached_since >= self.release_confirm_s:
                        released = True
                        row("릴리즈", f"기준 {release_mm:.1f} mm · 실측 {width:.1f} mm"
                            " · 개방 계속 / 복귀 가능")
                        return True
                else:
                    reached_since = None
                # ACK without positive opening progress gets one retry. Never
                # reset the overall deadline or bypass direction/fault checks.
                if not opening_seen and not clear and now >= start_deadline:
                    if retried:
                        print(f"경고: 릴리즈 개방 시작 미감지 — 복귀하지 않습니다 "
                              f"({self._fmt_status(s)})")
                        return False
                    if not send_open():
                        print("경고: 릴리즈 재전송 실패 — 복귀하지 않습니다")
                        return False
                    retried = True
                    start_deadline = time.monotonic() + CMD_START_TIMEOUT_S
                last = s.finger_pos
                time.sleep(.02)
            print(f"경고: 릴리즈 폭 {release_mm:.1f}mm 도달 시간 초과 — 복귀하지 않습니다 "
                  f"(통과 기준 ≥{threshold_mm:.2f}mm, "
                  f"측정 범위 {minimum_mm:.2f}~{maximum_mm:.2f}mm, "
                  f"명령 후 {time.monotonic() - command_started:.2f}s, {self._fmt_status(s)})")
            return False
        finally:
            if not released:
                try:
                    self.g.stop()
                except Exception as exc:
                    print(f"경고: 릴리즈 실패 후 그리퍼 정지 실패 ({exc})")

    def grip(self, check=None, on_command=None, *, metrics=None):
        """닫아서 파지. 반환: (success, finger_pos_pct).

        이동 시작 검증(재전송 1회) 후, 접촉 정지가 정상이므로 잼 보호 없이
        정착만 기다린다 (파지 유지 전류 허용). position 모드에서는 0%(완전
        닫힘)를 목표로 걸어 물체에서 멈추게 한다.

        빈 파지만 False를 반환한다. 구동·통신·정착 실패는 예외로 구분하여
        파지 판정을 끈 실행에서도 상승하지 않게 한다. check는 닫힘 시작과
        대기 중, 정착 후의 외부 로봇/카메라 상태를 검사한다.
        on_command는 실제 close 송신 직전 requested, 직후 acknowledged(bool)를
        알린다. 재전송도 같은 파지 시도이며 ACK 유실은 미실행을 뜻하지 않는다.
        metrics는 기존 상태 판독과 호스트 시각만 보존한다. 추가 I/O나 대기 없음.
        모터 전류는 팔 외력 측정값이 아니며 위치 정착은 물체 파지 성공의 증명이 아니다.
        """
        previous_metrics = self._close_metrics
        if metrics is not None:
            for name in ('before', 'after', 'requested_monotonic_s', 'acknowledged_monotonic_s',
                         'settled_monotonic_s', 'failed_monotonic_s'):
                metrics.pop(name, None)
            metrics.update(
                clock='host time.monotonic; receive/event times, not device timestamps',
                status_units=dict(finger_pos='raw 0.1% ticks', motor_cur='mA',
                                  logical_open_pct='%', voltage='V', states='raw bit field'),
                meaning='Existing gripper reads only; motor current is not arm external force; '
                        'settled position does not establish a successful grasp',
                started_monotonic_s=time.monotonic(),
                configured_force_pct=self.force_pct, configured_speed_pct=self.speed_pct,
                status_samples=[], status_sample_limit=256, status_sample_count=0,
                dropped_status_samples=0, events=[])
        self._close_metrics = metrics

        def record(event, **details):
            if metrics is not None:
                stamp = time.monotonic()
                metrics['events'].append(dict(event=event, host_monotonic_s=stamp, **details))
                metrics[event + '_monotonic_s'] = stamp

        send = ((lambda: self._set_raw_open_pct(0.0))
                if self.grip_mode == "position" else self._cmd_close)
        if on_command is not None or metrics is not None:
            raw_send = send

            def send():
                # Journal before I/O: a lost ACK or process interruption must
                # not erase a potentially executed grasp from the denominator.
                record('requested')
                if on_command is not None:
                    on_command("requested")
                acknowledged = raw_send()
                record('acknowledged', accepted=bool(acknowledged))
                if on_command is not None:
                    on_command("acknowledged", bool(acknowledged))
                return acknowledged

        try:
            if check:
                check()
            s0 = self._read_status()
            if metrics is not None:
                metrics['before'] = self._close_status_snapshot(s0)
            if s0 is None or s0.fault or not s0.enabled or s0.initialized:
                raise RuntimeError(f"그리퍼 닫힘 시작 상태 오류 — 상승하지 않습니다 "
                                   f"[{self._fmt_status(s0)}]")
            p0 = self._pos_pct(s0)
            if not math.isfinite(p0) or not 0 <= p0 <= 100:
                raise RuntimeError("그리퍼 닫힘 시작 위치 판독 오류 — 상승하지 않습니다")
            if not self._move_cmd(send, 0.0, "파지(close)", check=check, initial_status=s0):
                raise RuntimeError("그리퍼 닫힘 명령/시작 확인 실패 — 상승하지 않습니다")
            settled, s = self._wait_settle(jam_protect=False,
                                           min_wait_s=self.close_min_wait_s, check=check)
            if metrics is not None:
                metrics['after'] = self._close_status_snapshot(s)
            if not settled or s is None or s.fault or not s.enabled or s.initialized:
                raise RuntimeError(f"그리퍼 닫힘 안정화 실패 — 상승하지 않습니다 "
                                   f"[{self._fmt_status(s)}]")
            if check:
                check()
            pos = self._pos_pct(s)
            if not math.isfinite(pos) or not 0 <= pos <= 100:
                raise RuntimeError("그리퍼 닫힘 위치 판독 오류 — 상승하지 않습니다")
            if pos >= p0 + 5.0:
                raise RuntimeError(f"close가 열림 방향으로 동작 ({p0:.1f}→{pos:.1f}%) — "
                                   "펌웨어 방향 손상. 버튼(I) 초기화 필요")
            record('settled', finger_pos_pct=pos)
            return pos > self.grip_success_min_pct, round(pos, 1)
        except BaseException as failure:
            record('failed', exception_type=type(failure).__name__, message=str(failure))
            if metrics is not None and metrics['status_samples']:
                metrics.setdefault('after', dict(metrics['status_samples'][-1]))
            # Stop squeezing after an interrupted/failed close. Successful
            # contact keeps firmware force-hold active for the subsequent lift.
            try:
                self.g.stop()
            except Exception as exc:
                print(f"경고: 닫힘 실패 후 그리퍼 정지 실패 ({exc})")
            raise
        finally:
            self._close_metrics = previous_metrics

    def status(self):
        return self._read_status()

    def stop(self):
        """Interrupt finger motion/force control without commanding an opening."""
        self._pending_pre_open = None
        return self.g.stop()

    def disconnect(self):
        try:
            self.cancel_pre_open()
        finally:
            self.g.disconnect()

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        self.disconnect()
