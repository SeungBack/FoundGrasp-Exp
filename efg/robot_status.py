"""Read-only controller diagnostics shared by startup and equipment checks."""


class RobotSetupError(RuntimeError):
    """Robot initialization failed before motion could start."""


def controller_fault_detail(arm, error, warning=0):
    message = f"로봇 오류 {error} (C{error}, 경고 {warning})"
    if error == 31:
        return message + " · C31 충돌 감지에 따른 보호 정지"
    if not 11 <= error <= 17:
        return message
    joint = error - 10
    message += f" · {joint}번 관절 서보 오류"
    try:
        code, entries = arm.get_servo_debug_msg(show=False, lang="en")
        # SDK 1.18.4 returns the raw controller status here, even though it
        # decodes the reply for 0/1/2/9 (_check_code for read commands).
        if type(code) is not int or code not in (0, 1, 2, 9):
            return message + f" · 서보 상세 조회 실패(code={code})"
        entry = next(item for item in entries if item["servo_id"] == joint)
        status, servo_error = entry["status"], entry["code"]
        if (type(status) is not int or status not in (0, 1)
                or type(servo_error) is not int or servo_error <= 0):
            return message + f" · 서보 상세 미확정(status={status}, code={servo_error})"
        meaning = {33: "드라이브 과부하", 34: "모터 과부하"}.get(
            servo_error, entry.get("title") or "서보 오류")
        return message + f" · S{servo_error} {meaning} (status={status})"
    except Exception as exc:
        # A secondary diagnostic failure must never conceal the controller
        # error that caused startup to stop.
        return message + f" · 서보 상세 조회 실패({type(exc).__name__})"


def controller_diagnostic(arm):
    """Best-effort fresh evidence after a rejected command; never reset it."""
    parts = []
    for name, method in (("state", "get_state"), ("pending", "get_cmdnum")):
        try:
            code, value = getattr(arm, method)()
            parts.append(f"{name}={value} (read_code={code})")
        except Exception as exc:
            parts.append(f"{name} 조회 실패({type(exc).__name__})")
    try:
        code, errors = arm.get_err_warn_code()
        if code == 0 and isinstance(errors, (tuple, list)) and len(errors) == 2:
            parts.append(controller_fault_detail(arm, *errors) if errors[0]
                         else f"로봇 오류 0, 경고 {errors[1]}")
        else:
            parts.append(f"오류/경고 조회 실패(code={code}, values={errors})")
    except Exception as exc:
        parts.append(f"오류/경고 조회 실패({type(exc).__name__})")
    return " · ".join(parts)
