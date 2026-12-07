"""Hardware-free browser regression checks for console request/state races.

Run with Python that provides Playwright; no console server is contacted.
Example: PYTHONPATH=outputs/gui_prototype/test_deps python3 tests/browser_console_state.py
"""
import asyncio
import copy
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from playwright.async_api import async_playwright


ROOT = Path(__file__).resolve().parents[1]
CONFIG = dict(model="foundgrasp", mode="once", min_increase_g=1,
              confirm_failures=True, limits={})


async def check_stage_timing(browser, html, checks, errors):
    """Recorded stage times stay separate from post judgement and overlap detail."""
    current = dict(run_id="timing", config=copy.deepcopy(CONFIG), status="running",
                   trials=[], events=[], pending_review_trial_ids=[], fault=None)
    data = dict(backend="simulated", busy=True, active_run_id="timing", run=current,
                runs=[], defaults=CONFIG, models=[dict(id="foundgrasp", label="FoundGrasp")],
                token="stub")
    commands = []
    page = await browser.new_page(viewport=dict(width=1100, height=1100))
    page.set_default_timeout(5000)
    page.on("pageerror", lambda error: errors.append(str(error)))

    def check(name, passed):
        checks.append(dict(name=name, passed=passed))

    async def serve(route):
        if urlparse(route.request.url).path == "/api/state":
            await route.fulfill(json=data)
        elif urlparse(route.request.url).path == "/api/command":
            commands.append(route.request.post_data_json)
            await route.fulfill(json=dict(ok=True, state=data))
        else:
            await route.fulfill(body=html, content_type="text/html")

    async def wait_text(selector, text):
        await page.wait_for_function("([selector, text]) => document.querySelector(selector).textContent.includes(text)",
                                     arg=[selector, text])

    await page.route("**/*", serve)
    await page.goto("http://localhost:9879/")
    await wait_text("#gc-state", "실행 중")
    check("Stage panel remains visible before the first measurement",
          await page.locator('[aria-label="단계별 시간"]').is_visible()
          and await page.locator("#gc-timing-empty").is_visible()
          and await page.locator("#gc-timing-total").inner_text() == "합계 —")

    legacy = dict(id=0, executed=True, status="success", duration=99,
                  timing={"접근": 400, "그리퍼 폭 병행": 400})
    current["trials"] = [legacy]
    await wait_text("#gc-timing-trial", "단계 기록 없음")
    check("Legacy timings without a defined scope are not presented as comparable totals",
          await page.locator("#gc-timing-total").inner_text() == "합계 —"
          and await page.locator("#gc-timing-rows").inner_text() == ""
          and "비교 가능한" in await page.locator("#gc-timing-empty").inner_text())

    first = dict(id=1, executed=True, status="success", duration=200,
                 timing={"촬영": 0.3, "접근": 1.5, "그리퍼 닫기": 0.2}, timing_total_s=2,
                 timing_scope="scan_to_release", timing_complete=True,
                 timing_details={"그리퍼 폭 설정 (접근과 병행)": 1.1})
    second = dict(id=2, executed=True, status="failure", duration=200,
                  timing={"촬영": 0.5, "접근": 2.5, "그리퍼 닫기": 0.6}, timing_total_s=3.6,
                  timing_scope="scan_to_release", timing_complete=True)
    partial = dict(id=3, executed=False, status="pending", timing={"촬영": 0.1},
                   timing_total_s=0.1, timing_scope="scan_to_release", timing_complete=False,
                   timing_details={"그리퍼 폭 설정 (접근과 병행)": 8.5})
    current["trials"] = [legacy, first, second, partial]
    await wait_text("#gc-timing-trial", "시도 3 · 측정 중")
    check("Latest trial is displayed by default with a measured partial total",
          await page.locator("#gc-timing-total").inner_text() == "현재까지 0.10 s"
          and not await page.locator("#gc-timing-latest").is_visible())
    check("Only completed scoped measurements contribute to the average",
          await page.locator("#gc-timing-mean").inner_text() == "완료 기록 평균 2.80 s · 2회"
          and await page.locator('[data-stage="접근"] .gc-timing-average').inner_text() == "2.00 s")
    check("Stages not yet measured display a dash rather than zero",
          await page.locator('[data-stage="접근"] .gc-timing-value').inner_text() == "—")
    check("Judgement duration and stage totals are clearly separate",
          "판정까지 평균 166.3s" in await page.locator("#gc-cycle-detail").inner_text()
          and "초기화·사후 판정 제외" in await page.locator('[aria-label="단계별 시간"]').inner_text())
    await page.locator("#gc-timing-details summary").click()
    check("Overlapping gripper time appears only as non-additive detail",
          "8.50 s" in await page.locator("#gc-timing-detail-list").inner_text()
          and "합계에 더하지 않습니다" in await page.locator("#gc-timing-details").inner_text()
          and await page.locator('.gc-timing-row[data-stage*="폭"]').count() == 0)

    await page.locator("#gc-rerun").focus()
    partial["timing"]["접근"] = 9
    partial["timing_total_s"] = 9.1
    await wait_text("#gc-timing-total", "9.10 s")
    check("Polling updates actual stage measurements without adding incomplete trials to averages",
          await page.locator('[data-stage="접근"] .gc-timing-value').inner_text() == "9.00 s"
          and "2.80 s · 2회" in await page.locator("#gc-timing-mean").inner_text())
    check("Live stage updates preserve control focus and expanded timing detail",
          await page.locator("#gc-rerun").evaluate("element => element === document.activeElement")
          and await page.locator("#gc-timing-details").evaluate("element => element.open"))
    before = await page.locator("#gc-timing-total").inner_text()
    await page.wait_for_timeout(900)
    check("The browser does not estimate stage time between measurements",
          await page.locator("#gc-timing-total").inner_text() == before)

    await page.locator('.gc-trial-button[data-trial-id="1"]').click()
    check("Selecting history shows that trial's stage times and total",
          await page.locator("#gc-timing-trial").inner_text() == "시도 1 · 측정 완료"
          and await page.locator("#gc-timing-total").inner_text() == "합계 2.00 s"
          and await page.locator('[data-stage="접근"] .gc-timing-value').inner_text() == "1.50 s"
          and await page.locator("#gc-timing-latest").is_visible())
    partial["timing"]["그리퍼 닫기"] = 0.4
    partial["timing_total_s"] = 9.5
    await page.wait_for_timeout(900)
    check("New measurements do not replace a selected historical trial",
          await page.locator("#gc-timing-trial").inner_text() == "시도 1 · 측정 완료"
          and await page.locator("#gc-timing-total").inner_text() == "합계 2.00 s")
    await page.locator("#gc-timing-latest").click()
    check("Latest-trial control restores live tracking",
          await page.locator("#gc-timing-trial").inner_text() == "시도 3 · 측정 중"
          and await page.locator("#gc-timing-total").inner_text() == "현재까지 9.50 s")

    partial["status"] = "planning_failed"
    await wait_text("#gc-timing-trial", "부분 기록")
    check("An unsuccessful plan shows partial timing even while the run remains active",
          "2.80 s · 2회" in await page.locator("#gc-timing-mean").inner_text())
    partial["status"] = "pending"
    current["status"] = "stopped"
    data["busy"] = False
    await wait_text("#gc-timing-trial", "부분 기록")
    check("An interrupted measurement remains partial and is excluded from averages",
          "2.80 s · 2회" in await page.locator("#gc-timing-mean").inner_text())
    partial["timing"].update({"무효": "3", "음수": -1, "<img src=x>": 0.01})
    await wait_text("#gc-timing-rows", "<img src=x>")
    check("Timing labels are escaped and invalid stage values are ignored",
          await page.locator("#gc-timing-rows img").count() == 0
          and await page.locator('[data-stage="무효"], [data-stage="음수"]').count() == 0)
    await page.set_viewport_size(dict(width=390, height=1000))
    check("Stage timing remains within the viewport on mobile",
          await page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"))
    check("Viewing stage measurements sends no experiment commands", not commands)
    await page.close()


async def check_clean_restart_controls(browser, html, checks, errors):
    """Review and a completed operator stop do not require equipment recovery."""
    trial = dict(id=1, executed=True, status="unresolved", reason="threshold_ambiguous",
                 baseline=100, postWeight=100.8, delta=0.8, threshold=1, reviews=[])
    equipment = {name: dict(status="released", message="실행 종료 · 다음 시작 시 연결·초기화")
                 for name in ("robot", "gripper", "camera", "scale")}
    current = dict(run_id="active", config=copy.deepcopy(CONFIG), status="stopped",
                   reason="review_required", message="threshold_ambiguous", trials=[trial],
                   events=[], pending_review_trial_ids=[1], fault=None, equipment=equipment)
    data = dict(backend="hardware", busy=False, active_run_id="active", run=current,
                runs=[dict(run_id="active", status="stopped")], defaults=CONFIG,
                models=[dict(id="foundgrasp", label="FoundGrasp")], token="stub")
    commands = []
    offline = False
    page = await browser.new_page(viewport=dict(width=1100, height=1100))
    page.set_default_timeout(5000)
    page.on("pageerror", lambda error: errors.append(str(error)))

    def check(name, passed):
        checks.append(dict(name=name, passed=passed))

    async def serve(route):
        path = urlparse(route.request.url)
        if path.path == "/api/state":
            if offline:
                await route.abort()
                return
            await route.fulfill(json=data)
        elif path.path == "/api/command":
            command = route.request.post_data_json
            commands.append(command)
            assert command["action"] == "review"
            trial["reviews"].append(dict(decision=command["decision"], reason=command["reason"]))
            current["pending_review_trial_ids"] = []
            await route.fulfill(json=dict(ok=True, state=data))
        else:
            await route.fulfill(body=html, content_type="text/html")

    await page.route("**/*", serve)
    await page.goto("http://localhost:9878/")
    await page.wait_for_function("document.getElementById('gc-state').textContent === '사용자 확인'")
    check("Ambiguous weight asks for review without claiming equipment failure",
          await page.locator("#gc-review").is_visible()
          and not await page.locator("#gc-recovery").is_visible()
          and await page.locator("#gc-state").get_attribute("data-tone") == "pending")
    check("An unanswered arrival review blocks starting another grasp",
          await page.locator("#gc-start").is_disabled())
    check("Ambiguous threshold has a readable review explanation",
          "감지 기준 부근" in await page.locator("#gc-review-evidence-reason").inner_text())
    check("Normal resource release is displayed as waiting without a disconnect alarm",
          await page.locator("#gc-equipment strong").all_text_contents() == ["대기"] * 4
          and "연결 끊김" not in await page.locator("#gc-equipment").inner_text())
    check("Rendering a pending review issues no hardware commands", not commands)
    await page.locator('input[name="gc-review-choice"][value="success"]').check()
    await page.locator("#gc-review-reason").fill("수거함 안에서 물체를 확인함")
    await page.locator("#gc-review-save").click()
    await page.wait_for_function("document.getElementById('gc-review').hidden")
    check("Answering an ambiguous review enables an explicit new start",
          await page.locator("#gc-start").is_enabled())
    check("Answered review shows a new-start instruction even with a detailed stop message",
          "새 실행" in await page.locator("#gc-current-title").inner_text())
    check("Answered review does not require equipment recovery",
          not await page.locator("#gc-recovery").is_visible())
    check("Answering review neither starts the robot nor checks equipment automatically",
          [command["action"] for command in commands] == ["review"])
    check("Answering review preserves the raw ambiguous result and stop reason",
          trial["status"] == "unresolved" and current["reason"] == "review_required")

    for reason, explanation in (("abort_requested", "중단 요청"), ("user_stop", "사용자 요청")):
        current.update(reason=reason, message=reason, trials=[], pending_review_trial_ids=[])
        await page.reload()
        await page.wait_for_function("document.getElementById('gc-start').disabled === false")
        check(f"Completed {reason} allows a fresh start without recovery",
              not await page.locator("#gc-recovery").is_visible()
              and explanation in await page.locator("#gc-current-title").inner_text()
              and await page.locator("#gc-state").get_attribute("data-tone") == "")

    trial.update(reason="negative_weight_change", reviews=[])
    current.update(reason="review_required", message="negative_weight_change",
                   trials=[trial], pending_review_trial_ids=[1])
    await page.reload()
    await page.wait_for_function("!document.getElementById('gc-review').hidden")
    check("A negative weight change is explained as review rather than hardware recovery",
          "무게가 감소" in await page.locator("#gc-review-evidence-reason").inner_text()
          and not await page.locator("#gc-recovery").is_visible())

    trial.update(reason="execution_aborted", reviews=[])
    fault = dict(code="execution_aborted", message="상승/이송 이동 · 로봇 오류 31 · C31 충돌 감지에 따른 보호 정지")
    current.update(status="faulted", fault=fault)
    await page.reload()
    await page.wait_for_function("!document.getElementById('gc-review').hidden")
    check("The existing C31 stop is visible before answering arrival review",
          await page.locator("#gc-recovery").is_visible()
          and "C31" in await page.locator("#gc-fault-message").inner_text()
          and "중단 원인과 도착 여부" in await page.locator("#gc-current-title").inner_text())
    check("Faulted review explains that the answer cannot clear the robot error",
          "오류를 해제하지 않습니다" in await page.locator("#gc-review-next").inner_text()
          and await page.locator("#gc-start").is_disabled()
          and await page.locator("#gc-health-check").is_disabled())
    await page.locator('input[name="gc-review-choice"][value="success"]').check()
    await page.locator("#gc-review-reason").fill("도착 여부만 기록")
    await page.locator("#gc-review-save").click()
    await page.wait_for_function("document.getElementById('gc-review').hidden")
    check("Saving arrival success retains the original C31 stop and start lock",
          current["fault"] == fault
          and trial["status"] == "unresolved"
          and await page.locator("#gc-start").is_disabled()
          and await page.locator("#gc-recovery").is_visible()
          and "오류가 남아" in await page.locator("#gc-current-title").inner_text())
    check("After review the explicit health check is available without automatic hardware actions",
          await page.locator("#gc-health-check").is_enabled()
          and [command["action"] for command in commands] == ["review", "review"])

    current.update(status="faulted", reason="scale_error", message="저울 연결 오류",
                   trials=[], pending_review_trial_ids=[],
                   fault=dict(code="scale_error", message="저울 연결 오류"))
    equipment["scale"] = dict(status="error", message="저울 연결 오류")
    await page.reload()
    await page.wait_for_function("!document.getElementById('gc-recovery').hidden")
    check("A genuine hardware fault still blocks start and offers equipment recovery",
          await page.locator("#gc-start").is_disabled()
          and await page.locator("#gc-health-check").is_enabled()
          and await page.locator("#gc-state").get_attribute("data-tone") == "error")
    check("A genuine equipment error remains visible",
          "저울 연결 오류" in await page.locator("#gc-equipment").inner_text())

    current.update(status="running", fault=None, reason=None, message="capture")
    data["busy"] = True
    equipment["scale"] = dict(status="disconnected", message="예기치 않은 저울 연결 종료")
    await page.reload()
    await page.wait_for_function("document.getElementById('gc-state').textContent === '실행 중'")
    check("An active run still blocks another start and equipment probing",
          await page.locator("#gc-start").is_disabled()
          and await page.locator("#gc-preflight").is_disabled())
    check("An unexpected disconnect during execution stays visible",
          "연결 끊김" in await page.locator("#gc-equipment").inner_text()
          and "예기치 않은 저울 연결 종료" in await page.locator("#gc-equipment").inner_text())

    current.update(status="stopped", reason="abort_requested", message="abort_requested")
    data["busy"] = False
    await page.reload()
    await page.wait_for_function("document.getElementById('gc-start').disabled === false")
    offline = True
    await page.wait_for_function("document.getElementById('gc-state').textContent === '연결 끊김'")
    check("Losing the console connection still blocks start after a clean stop",
          await page.locator("#gc-start").is_disabled())
    check("Review and stop state changes never issue automatic start or health commands",
          [command["action"] for command in commands] == ["review", "review"])
    await page.close()


async def check_warning_controls(browser, html, checks, errors):
    """Only an explicit action may acknowledge the known robot warning."""
    warning = dict(status="warning", warn_code=14, error_code=0, message="명령 버퍼 경고 14")
    equipment = dict(robot=copy.deepcopy(warning), detector=dict(status="unchecked"))
    data = dict(backend="hardware", busy=False, checking_equipment=False, active_run_id=None,
                run=None, runs=[], defaults=CONFIG, equipment=equipment,
                models=[dict(id="foundgrasp", label="FoundGrasp")], token="stub")
    commands = []
    gate = None
    offline = False
    page = await browser.new_page(viewport=dict(width=1100, height=1100))
    page.on("pageerror", lambda error: errors.append(str(error)))

    def check(name, passed):
        checks.append(dict(name=name, passed=passed))

    async def serve(route):
        nonlocal gate
        path = urlparse(route.request.url)
        if path.path == "/api/state":
            if offline:
                await route.abort()
                return
            response = copy.deepcopy(data)
            if parse_qs(path.query).get("run_id") == ["saved"]:
                response["run"] = dict(data["run"], run_id="saved")
            await route.fulfill(json=response)
        elif path.path == "/api/command":
            command = route.request.post_data_json
            commands.append(command)
            assert command["action"] == "acknowledge_robot_warning"
            if gate is not None:
                await gate.wait()
            data.update(busy=True, checking_equipment=True)
            await route.fulfill(json=dict(ok=True, state=data))
        else:
            await route.fulfill(body=html, content_type="text/html")

    await page.route("**/*", serve)
    await page.goto("http://localhost:9877/")
    await page.wait_for_function("!document.getElementById('gc-acknowledge-warning').disabled")
    check("Known warning offers acknowledgement without an existing run", await page.locator("#gc-robot-warning").is_visible())
    check("Warning explains that acknowledgement will not start a grasp", "자동으로 파지하지 않습니다" in await page.locator("#gc-robot-warning").inner_text())
    check("Loading a known warning does not send a command", not commands)
    for label, robot in (
            ("different warning", dict(warning, warn_code=15)),
            ("active robot error", dict(warning, error_code=1)),
            ("non-warning status", dict(warning, status="error")),
            ("missing error status", dict(status="warning", warn_code=14)),
            ("missing warning code", dict(status="warning", error_code=0))):
        equipment["robot"] = robot
        await page.reload()
        await page.wait_for_function("document.getElementById('gc-start').disabled === false")
        check(f"Acknowledgement hidden for {label}", not await page.locator("#gc-robot-warning").is_visible())
    equipment["robot"] = copy.deepcopy(warning)
    await page.reload()
    await page.wait_for_function("!document.getElementById('gc-acknowledge-warning').disabled")
    gate = asyncio.Event()
    await page.locator("#gc-acknowledge-warning").click()
    await page.wait_for_function("document.getElementById('gc-current-title').textContent === '요청 처리 중…'")
    check("Acknowledgement locks while the command is pending", await page.locator("#gc-acknowledge-warning").is_disabled())
    check("Preflight acknowledgement sends the selected config without a run id", commands[-1].get("config", {}).get("mode") == "once" and "run_id" not in commands[-1])
    gate.set()
    gate = None
    await page.wait_for_function("document.getElementById('gc-state').textContent === '장비 확인 중'")
    check("Acknowledgement remains locked during the full equipment check", await page.locator("#gc-acknowledge-warning").is_disabled())
    check("Equipment checking does not start a grasp", await page.locator("#gc-start").is_disabled() and len(commands) == 1)

    current = dict(run_id="active", config=copy.deepcopy(CONFIG), status="faulted", trials=[],
                   events=[], pending_review_trial_ids=[], fault=dict(code="scale_error"), equipment=equipment)
    data.update(busy=False, checking_equipment=False, active_run_id="active", run=current,
                runs=[dict(run_id="active", status="faulted"), dict(run_id="saved", status="stopped")])
    await page.reload()
    await page.wait_for_function("!document.getElementById('gc-acknowledge-warning').disabled")
    await page.locator("#gc-acknowledge-warning").click()
    await page.wait_for_function("document.getElementById('gc-state').textContent === '장비 확인 중'")
    check("Fault recovery acknowledgement addresses the current run with its saved config", commands[-1].get("run_id") == "active" and "config" not in commands[-1])
    data.update(busy=False, checking_equipment=False)
    for label, updates, run_updates in (
            ("runner busy", dict(busy=True), {}),
            ("hardware check", dict(checking_equipment=True), {}),
            ("motion", {}, dict(status="running")),
            ("recovery", {}, dict(recovering=True)),
            ("pending arrival review", {}, dict(pending_review_trial_ids=[1], trials=[dict(id=1, executed=True, status="unresolved", reviews=[])]))):
        data.update(updates)
        current.update(run_updates)
        await page.reload()
        await page.wait_for_function("document.getElementById('gc-run-id').textContent === 'active'")
        check(f"Acknowledgement is locked during {label}", await page.locator("#gc-acknowledge-warning").is_disabled())
        data.update(busy=False, checking_equipment=False)
        current.update(status="faulted", recovering=False, pending_review_trial_ids=[], trials=[])
    await page.reload()
    await page.locator("#gc-run-select").select_option("saved")
    await page.wait_for_function("document.getElementById('gc-run-id').textContent === 'saved'")
    check("Archived warning cannot acknowledge current hardware", await page.locator("#gc-acknowledge-warning").is_disabled())
    await page.locator("#gc-current").click()
    await page.wait_for_function("document.getElementById('gc-run-id').textContent === 'active'")
    offline = True
    await page.wait_for_function("document.getElementById('gc-state').textContent === '연결 끊김'")
    check("Disconnected page cannot acknowledge a cached warning", await page.locator("#gc-acknowledge-warning").is_disabled())
    offline = False
    equipment["robot"] = dict(status="checked", warn_code=0, error_code=0)
    current.update(status="stopped", fault=None, message="장비 확인 완료 · 다음 실행은 시작 버튼을 누르세요")
    await page.wait_for_function("document.getElementById('gc-start').disabled === false")
    check("Cleared warning removes the acknowledgement button", not await page.locator("#gc-robot-warning").is_visible())
    check("Successful recovery still requires an explicit start", len(commands) == 2 and all(command["action"] == "acknowledge_robot_warning" for command in commands))
    await page.close()


async def main():
    checks, errors = [], []
    html = (ROOT / "efg/console_web/index.html").read_text()
    runs = {
        name: dict(run_id=name, status="stopped", config=copy.deepcopy(CONFIG),
                   trials=[], events=[], pending_review_trial_ids=[], fault=None,
                   elapsed_seconds=0)
        for name in ("active", "saved")
    }
    busy = False
    command_gate = log_gate = state_gate = None
    commands, log_requested, state_requested = [], asyncio.Event(), asyncio.Event()

    def payload(run_id="active"):
        return dict(backend="simulated", busy=busy, active_run_id="active",
                    run=runs[run_id], runs=[dict(run_id=name, status="stopped", model="foundgrasp") for name in runs],
                    defaults=CONFIG, models=[dict(id="foundgrasp", label="FoundGrasp")], token="stub")

    async def serve(route):
        request = route.request
        path = urlparse(request.url)
        run_id = parse_qs(path.query).get("run_id", ["active"])[0]
        if path.path == "/api/state":
            if state_gate is not None:
                state_requested.set()
                await state_gate.wait()
            await route.fulfill(json=payload(run_id))
        elif path.path == "/api/command":
            data = request.post_data_json
            commands.append(data)
            if command_gate is not None:
                await command_gate.wait()
            selected = runs[data["run_id"]]
            if data["action"] == "review":
                trial = next(item for item in selected["trials"] if item["id"] == data["trial_id"])
                trial["reviews"].append(dict(decision=data["decision"], reason=data["reason"]))
                selected["pending_review_trial_ids"] = []
            await route.fulfill(json=dict(ok=True, state=payload(data["run_id"])))
        elif path.path == "/api/log":
            log_requested.set()
            if log_gate is not None:
                await log_gate.wait()
            await route.fulfill(json=dict(text=f"LOG FOR {run_id}"))
        else:
            await route.fulfill(body=html, content_type="text/html")

    def check(name, passed):
        checks.append(dict(name=name, passed=passed))

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(executable_path="/opt/google/chrome/chrome",
                                                   headless=True, args=["--no-sandbox"])
        page = await browser.new_page(viewport=dict(width=1100, height=1100))
        page.set_default_timeout(5000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        await page.route("**/*", serve)

        trial = dict(id=1, executed=True, status="failure", reason="below_detection_threshold", reviews=[])
        runs["active"].update(trials=[trial], pending_review_trial_ids=[1],
                              reason="failure_review_required", message="failure_review_required")
        await page.goto("http://localhost:9876/")
        await page.locator('input[name="gc-review-choice"][value="success"]').check()
        await page.locator("#gc-review-reason").fill("목적지에서 직접 확인")
        await page.locator("#gc-review-save").click()
        await page.wait_for_function("document.getElementById('gc-review').hidden")
        title = await page.locator("#gc-current-title").inner_text()
        check("Resolved review no longer requests an arrival answer", "확인해 주세요" not in title and "새 실행" in title)
        check("Resolved review keeps raw stop reason", runs["active"]["reason"] == "failure_review_required")
        check("Resolved review enables explicit start", await page.locator("#gc-start").is_enabled())
        await page.locator("#gc-trials button").focus()
        await page.wait_for_timeout(900)
        check("Unchanged polling preserves trial keyboard focus", await page.locator("#gc-trials button").evaluate("element => element === document.activeElement"))
        await page.locator("#gc-trials button").click()
        await page.locator("#gc-review-reopen").focus()
        await page.wait_for_timeout(900)
        check("Unchanged polling preserves review keyboard focus", await page.locator("#gc-review-reopen").evaluate("element => element === document.activeElement"))

        await page.locator("#gc-log-details").evaluate("element => element.open = true")
        log_gate = asyncio.Event()
        await page.locator("#gc-log-load").click()
        await asyncio.wait_for(log_requested.wait(), timeout=5)
        state_gate = asyncio.Event()
        await page.locator("#gc-run-select").select_option("saved")
        await asyncio.wait_for(state_requested.wait(), timeout=5)
        check("Changing selected run locks actions until its response arrives", await page.locator("#gc-start").is_disabled())
        state_gate.set()
        state_gate = None
        await page.wait_for_function("document.getElementById('gc-run-id').textContent === 'saved'")
        log_gate.set()
        log_gate = None
        await page.wait_for_timeout(200)
        check("Late log response is not displayed under another run", not await page.locator("#gc-process-log").is_visible())

        runs["saved"]["trials"] = [copy.deepcopy(trial)]
        await page.reload()
        await page.locator("#gc-run-select").select_option("saved")
        await page.wait_for_function("document.getElementById('gc-run-id').textContent === 'saved'")
        await page.locator("#gc-trials button").click()
        await page.locator("#gc-review-reopen").click()
        await page.locator('input[name="gc-review-choice"][value="failure"]').check()
        await page.locator("#gc-review-reason").fill("영상으로 재확인")
        command_gate = asyncio.Event()
        await page.locator("#gc-review-save").click()
        await page.wait_for_function("document.getElementById('gc-review-save').disabled")
        check("Pending archived review locks return-to-current navigation", await page.locator("#gc-current").is_disabled())
        check("Pending archived review locks run selector", await page.locator("#gc-run-select").is_disabled())
        command_gate.set()
        command_gate = None
        await page.wait_for_function("document.getElementById('gc-review').hidden")
        check("Review response stays on the reviewed run", await page.locator("#gc-run-id").inner_text() == "saved")
        check("Archived review uses the archived run id", commands[-1]["run_id"] == "saved")

        await page.locator("#gc-current").click()
        await page.wait_for_function("document.getElementById('gc-run-id').textContent === 'active'")
        runs["active"].update(recovering=True, status="interrupted",
                              fault=dict(code="console_restarted", message="서버 재시작"))
        busy = True
        await page.wait_for_timeout(900)
        check("Recovery explains that previous worker is still stopping", "이전 실행" in await page.locator("#gc-current-title").inner_text())
        check("Recovery allows explicit abort", await page.locator("#gc-immediate").is_enabled())
        check("Recovery blocks new run and health probe", await page.locator("#gc-start").is_disabled() and await page.locator("#gc-health-check").is_disabled())
        check("Recovery does not offer redundant graceful stop", await page.locator("#gc-stop").is_disabled())
        check("No automatic start or equipment commands", all(item["action"] == "review" for item in commands))
        await check_clean_restart_controls(browser, html, checks, errors)
        await check_warning_controls(browser, html, checks, errors)
        await check_stage_timing(browser, html, checks, errors)
        check("No JavaScript errors", not errors)
        await browser.close()

    report = dict(checks=checks, errors=errors)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    failed = [item["name"] for item in checks if not item["passed"]]
    if failed:
        raise AssertionError("; ".join(failed))
    print(f"{len(checks)} browser state checks passed")


if __name__ == "__main__":
    asyncio.run(main())
