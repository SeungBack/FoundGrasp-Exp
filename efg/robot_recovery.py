"""Explicit, one-shot C31 recovery. Never enables or starts robot motion."""
import time

from .experiment_runner import EquipmentLease
from .robot_status import RobotSetupError, controller_fault_detail


def confirm_recovery():
    print("C31은 충돌 감지 보호 정지입니다. 걸림·눌림 등 정지 원인을 먼저 해소하세요.")
    print("로봇 주변에 사람이 없고 작업 공간이 확보됐는지 확인하세요.")
    try:
        answer = input("원인 해소를 확인했고 C31만 1회 해제하려면 '해제' 입력 (그 외 취소): ")
    except EOFError:
        return False
    return answer.strip() == "해제"


def _snapshot(arm):
    state_code, state = arm.get_state()
    queue_code, pending = arm.get_cmdnum()
    error_code, errors = arm.get_err_warn_code()
    mode = arm.mode
    if (any(type(code) is not int or code != 0 for code in (state_code, queue_code, error_code))
            or type(state) is not int or type(pending) is not int or type(mode) is not int
            or not isinstance(errors, (list, tuple)) or len(errors) != 2
            or any(type(value) is not int for value in errors)):
        raise RobotSetupError("C31 복구 상태 조회 실패")
    return dict(state=state, pending=pending, mode=mode, error=errors[0], warning=errors[1])


def _require_stopped(arm, expected_error, *, states=(4, 5)):
    snapshot = _snapshot(arm)
    if snapshot["error"] != expected_error or snapshot["warning"]:
        raise RobotSetupError("C31 복구 중 오류 상태 변경 · " + controller_fault_detail(
            arm, snapshot["error"], snapshot["warning"]))
    if snapshot["state"] not in states or snapshot["pending"] != 0 or snapshot["mode"] != 0:
        raise RobotSetupError(f"C31 복구 정지·빈 큐 확인 실패: {snapshot}")
    return snapshot


def _observe_stopped(arm, expected_error, *, states=(4, 5), seconds=.3):
    deadline = time.monotonic() + seconds
    while True:
        snapshot = _require_stopped(arm, expected_error, states=states)
        if time.monotonic() >= deadline:
            return snapshot
        time.sleep(.05)


def recover_c31(cfg, *, confirm=None):
    """Acknowledge C31 after on-site confirmation, clear once, leave STOP.

    Kept separate from normal startup: no saved configuration can request it.
    The caller must not automatically start an experiment after this returns.
    """
    from xarm.wrapper import XArmAPI
    confirm = confirm_recovery if confirm is None else confirm
    with EquipmentLease():
        arm = XArmAPI(cfg["robot"]["ip"], is_radian=True, do_not_open=True)
        recovery_started = False
        try:
            underlying = arm._arm
            if (not callable(getattr(underlying, "clean_warn", None))
                    or not callable(getattr(underlying, "clean_error", None))
                    or not hasattr(underlying, "_first_report_over")):
                raise RobotSetupError("SDK C31 복구 연결을 지원하지 않습니다")
            clear_error = underlying.clean_error
            # Suppress SDK connection-time resets. The original error reset
            # is called exactly once below, after fresh checks and consent.
            underlying.clean_warn = lambda *args, **kwargs: 0
            underlying.clean_error = lambda *args, **kwargs: 0
            arm.connect()
            deadline = time.monotonic() + 2.
            while underlying._first_report_over is not True:
                if not arm.connected or time.monotonic() >= deadline:
                    raise RobotSetupError("C31 복구 연결의 초기 보고를 확인하지 못했습니다")
                time.sleep(.02)
            snapshot = _snapshot(arm)
            if snapshot["error"] == 0 and snapshot["warning"] == 0:
                print("C31이 없습니다. 오류 해제·이동 명령 없이 종료합니다.")
                return False
            _observe_stopped(arm, 31)
            print("확인: C31 · 로봇 정지 · 대기 명령 0")
            if confirm() is not True:
                print("C31 해제를 취소했습니다.")
                return False
            # The operator may have taken time to answer. Never act on the
            # snapshot from before that wait, nor clear a different fault.
            _observe_stopped(arm, 31)
            recovery_started = True
            code = arm.set_state(4)
            if type(code) is not int or code != 0:
                raise RobotSetupError(f"C31 복구 STOP 명령 실패(code={code})")
            _observe_stopped(arm, 31, states=(4,))
            code = clear_error()
            if type(code) is not int or code != 0:
                raise RobotSetupError(f"C31 1회 해제 명령 실패(code={code}) — 재시도하지 않습니다")
            # clean_error does not enable motors. Still verify that STOP and
            # zero errors persist, rather than accepting its acknowledgement.
            _observe_stopped(arm, 0, states=(4,), seconds=.5)
            print("C31 1회 해제 완료 · STOP 유지 · 대기 명령 0 · 자동 이동 없음")
            print("실험을 시작하려면 별도로 python run.py를 실행하세요.")
            return True
        except BaseException as exc:
            if recovery_started:
                # An interrupted/failed acknowledgement can leave the actual
                # result uncertain. Only request STOP; never reset again.
                try:
                    stop_code = arm.set_state(4)
                    print(f"C31 복구 미완료 · STOP 요청(code={stop_code})")
                except Exception as stop_error:
                    print(f"C31 복구 미완료 · STOP 요청 실패: {stop_error}")
            if isinstance(exc, (RobotSetupError, KeyboardInterrupt, SystemExit)):
                raise
            raise RobotSetupError(f"C31 복구 실패: {exc}") from exc
        finally:
            try:
                arm.disconnect()
            except Exception as exc:
                print(f"C31 복구 연결 종료 실패: {exc}")
