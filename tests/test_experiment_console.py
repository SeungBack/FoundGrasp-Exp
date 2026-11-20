"""Hardware-free integration checks for the persistent experiment console.

These exercise real simulation workers and the HTTP command boundary.  No robot,
camera, gripper, model, or scale is connected by this suite.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import pytest

from efg.config import load_config
from efg.experiment_console import ConsoleError, ConsoleService, make_server


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def service_factory(tmp_path):
    services = []

    def create(path=None):
        service = ConsoleService(
            load_config(ROOT / "configs/scale_pilot.yaml"),
            path or tmp_path / ("console-" + str(len(services))),
            backend="simulated",
        )
        services.append(service)
        return service

    yield create
    for service in reversed(services):
        service.close()


@pytest.fixture
def service(service_factory):
    return service_factory()


def config(**overrides):
    value = {
        "model": "foundgrasp",
        "mode": "once",
        "min_increase_g": 1,
        "confirm_failures": False,
        "scenario": "normal",
        "limits": {
            "max_attempts": 3,
            "max_consecutive_failures": 3,
            "max_no_candidates": 3,
        },
    }
    value.update(overrides)
    return value


def command(service, action, *, command_id=None, **kwargs):
    return service.command({"command_id": command_id or str(uuid4()), "action": action, **kwargs})


def wait_for(service, predicate, timeout=15):
    deadline = time.monotonic() + timeout
    state = service.snapshot()
    while not predicate(state):
        if time.monotonic() >= deadline:
            pytest.fail("Console did not reach the expected state: " + json.dumps(state, ensure_ascii=False))
        time.sleep(0.025)
        state = service.snapshot()
    return state


def run_once(service, **overrides):
    result = command(service, "start", config=config(**overrides))
    state = wait_for(service, lambda state: not state["busy"])
    assert state["run"]["run_id"] == result["run_id"]
    return state["run"]


def review(service, run, trial, decision="success", reason="목적지 도착을 직접 확인"):
    return command(service, "review", run_id=run["run_id"], trial_id=trial["id"],
                   decision=decision, reason=reason)


def test_empty_service_does_not_start_equipment(service):
    state = service.snapshot()
    assert state["backend"] == "simulated"
    assert state["busy"] is False
    assert state["active_run_id"] is None
    assert state["runs"] == []
    assert state["run"] is None
    assert state["defaults"]["min_increase_g"] == 1
    assert isinstance(service.token, str) and len(service.token) >= 24


@pytest.mark.parametrize("overrides", [
    {"model": "unknown"},
    {"mode": "unknown"},
    {"min_increase_g": 0},
    {"min_increase_g": -1},
    {"min_increase_g": float("nan")},
    {"min_increase_g": float("inf")},
    {"limits": {"max_attempts": -1}},
])
def test_invalid_start_creates_no_run(service, overrides):
    with pytest.raises(ConsoleError) as error:
        command(service, "start", config=config(**overrides))
    assert 400 <= error.value.status < 500
    assert service.snapshot()["runs"] == []
    assert service.snapshot()["busy"] is False


def test_duplicate_command_is_idempotent_and_payload_collision_is_rejected(service):
    payload = {"command_id": "one-start", "action": "start", "config": config()}
    first = service.command(payload)
    again = service.command(payload)
    assert first["run_id"] == again["run_id"]
    assert len(service.snapshot()["runs"]) == 1
    with pytest.raises(ConsoleError):
        service.command({**payload, "config": config(model="anygrasp")})
    wait_for(service, lambda state: not state["busy"])


def test_concurrent_clients_cannot_launch_two_workers(service):
    barrier = threading.Barrier(2)

    def start():
        barrier.wait()
        try:
            return command(service, "start", config=config(mode="continuous"))
        except ConsoleError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: start(), range(2)))
    assert sum(isinstance(result, dict) for result in results) == 1
    assert sum(isinstance(result, ConsoleError) for result in results) == 1
    assert len(service.snapshot()["runs"]) == 1
    wait_for(service, lambda state: not state["busy"])


def test_once_records_only_one_executed_trial_and_persists_original(service):
    run = run_once(service)
    assert run["status"] == "stopped"
    assert len(run["trials"]) == 1
    trial = run["trials"][0]
    assert trial["executed"] is True
    assert trial["status"] in {"success", "failure"}
    assert trial["automatic"]["status"] == trial["status"]
    assert run["config"]["min_increase_g"] == 1
    assert not run["pending_review_trial_ids"]


def test_inference_and_no_candidate_results_never_enter_grasp_denominator(service):
    inference = run_once(service, mode="inference")
    assert len(inference["trials"]) == 1
    assert inference["trials"][0]["executed"] is False
    no_candidate = run_once(service, scenario="no_candidates")
    assert all(trial["executed"] is False for trial in no_candidate["trials"])
    assert no_candidate["run_id"] != inference["run_id"]
    assert len(service.snapshot()["runs"]) == 2


@pytest.mark.parametrize("overrides,expected_count,expected_status", [
    ({"limits": {"max_attempts": 2, "max_consecutive_failures": None, "max_no_candidates": None}}, 2, "success"),
    ({"min_increase_g": 100, "limits": {"max_attempts": None, "max_consecutive_failures": 2, "max_no_candidates": None}}, 2, "failure"),
    ({"scenario": "no_candidates", "limits": {"max_attempts": None, "max_consecutive_failures": None, "max_no_candidates": 2}}, 2, "nocandidate"),
])
def test_continuous_runs_enforce_selected_termination_rule(service, overrides, expected_count, expected_status):
    run = run_once(service, mode="continuous", **overrides)
    assert len(run["trials"]) == expected_count
    assert all(trial["status"] == expected_status for trial in run["trials"])
    assert not run["pending_review_trial_ids"]


def test_graceful_stop_finishes_the_executed_attempt_before_exiting(service):
    started = command(service, "start", config=config(mode="continuous"))
    wait_for(service, lambda state: any(trial["executed"] is True for trial in state["run"]["trials"]))
    command(service, "stop_after_attempt", run_id=started["run_id"])
    run = wait_for(service, lambda state: not state["busy"])["run"]
    assert len(run["trials"]) == 1
    assert run["trials"][0]["executed"] is True
    assert run["trials"][0]["status"] == "success"
    assert not run["pending_review_trial_ids"]


def test_abort_after_close_retains_executed_attempt_as_unresolved(service):
    started = command(service, "start", config=config(mode="continuous"))
    wait_for(service, lambda state: any(trial["executed"] is True for trial in state["run"]["trials"]))
    command(service, "abort", run_id=started["run_id"])
    state = wait_for(service, lambda state: not state["busy"])
    run = state["run"]
    assert len(run["trials"]) == 1
    trial = run["trials"][0]
    assert trial["executed"] is True
    assert trial["status"] == "unresolved"
    assert run["pending_review_trial_ids"] == [trial["id"]]
    with pytest.raises(ConsoleError):
        command(service, "start", config=config())


def test_failure_confirmation_stops_continuous_run_and_keeps_raw_verdict(service):
    run = run_once(service, mode="continuous", min_increase_g=100, confirm_failures=True)
    assert len(run["trials"]) == 1
    trial = run["trials"][0]
    assert trial["status"] == "failure"
    assert run["pending_review_trial_ids"] == [trial["id"]]
    with pytest.raises(ConsoleError):
        command(service, "start", config=config())
    original = json.loads(json.dumps(trial["automatic"]))
    review(service, run, trial)
    after = service.snapshot()
    corrected = after["run"]["trials"][0]
    assert corrected["status"] == "failure"
    assert corrected["automatic"] == original
    assert corrected["reviews"][-1]["decision"] == "success"
    assert corrected["reviews"][-1]["reason"] == "목적지 도착을 직접 확인"
    assert not after["run"]["pending_review_trial_ids"]
    assert after["busy"] is False
    time.sleep(0.2)
    assert len(service.snapshot()["runs"]) == 1


def test_scale_fault_requires_review_and_health_check_without_autoresume(service):
    run = run_once(service, scenario="scale_error")
    trial = run["trials"][0]
    assert trial["status"] == "unresolved"
    assert trial["executed"] is True
    with pytest.raises(ConsoleError):
        command(service, "start", config=config())
    review(service, run, trial, decision="defer", reason="저울이 꺼져 도착 여부를 확인하지 못함")
    with pytest.raises(ConsoleError):
        command(service, "start", config=config())
    command(service, "check_equipment", run_id=run["run_id"])
    state = wait_for(service, lambda state: not state["busy"])
    assert len(state["runs"]) == 1
    assert state["run"]["trials"][0]["status"] == "unresolved"
    assert not state["run"]["pending_review_trial_ids"]
    command(service, "start", config=config())
    wait_for(service, lambda state: not state["busy"])
    assert len(service.snapshot()["runs"]) == 2


def test_review_requires_an_explicit_decision_and_nonempty_reason(service):
    run = run_once(service)
    trial = run["trials"][0]
    for decision, reason in [("", "observed"), ("success", "  "), ("invented", "observed")]:
        with pytest.raises(ConsoleError):
            review(service, run, trial, decision=decision, reason=reason)
    assert not service.snapshot()["run"]["trials"][0].get("reviews")


def test_repeated_review_appends_audit_and_deferral_preserves_raw_result(service):
    run = run_once(service)
    trial = run["trials"][0]
    original = json.loads(json.dumps(trial["automatic"]))
    review(service, run, trial, decision="failure", reason="영상 재확인")
    review(service, run, trial, decision="defer", reason="장면이 가려져 판단 불가")
    updated = service.snapshot()["run"]["trials"][0]
    assert updated["automatic"] == original
    assert [item["decision"] for item in updated["reviews"]] == ["failure", "defer"]
    assert all(item["reviewed_at"] and item["source"] for item in updated["reviews"])


def test_historical_review_appends_audit_without_switching_the_active_run(service):
    first = run_once(service)
    original = json.loads(json.dumps(first["trials"][0]["automatic"]))
    second = run_once(service, model="anygrasp")
    result = review(service, first, first["trials"][0], decision="failure", reason="저장된 영상으로 이전 결과 재확인")
    assert result["state"]["active_run_id"] == second["run_id"]
    assert result["state"]["run"]["run_id"] == first["run_id"]
    historical = service.snapshot(first["run_id"])["run"]
    assert historical["trials"][0]["automatic"] == original
    assert historical["trials"][0]["reviews"][-1]["decision"] == "failure"
    assert service.snapshot()["run"]["run_id"] == second["run_id"]
    assert not service.snapshot()["run"]["trials"][0]["reviews"]
    for action in ("stop_after_attempt", "abort", "start"):
        with pytest.raises(ConsoleError):
            command(service, action, run_id=first["run_id"], config=config())
    assert len(service.snapshot()["runs"]) == 2


def test_historical_review_is_blocked_while_another_run_is_active(service):
    first = run_once(service)
    command(service, "start", config=config(mode="continuous"))
    with pytest.raises(ConsoleError):
        review(service, first, first["trials"][0], decision="success", reason="이전 결과 확인")
    assert not service.snapshot(first["run_id"])["run"]["trials"][0]["reviews"]
    wait_for(service, lambda state: not state["busy"])


def test_completed_and_reviewed_history_survives_server_restart(service_factory, tmp_path):
    path = tmp_path / "restart-console"
    first = service_factory(path)
    run = run_once(first)
    review(first, run, run["trials"][0], decision="defer", reason="사후 검토 필요")
    before = first.snapshot()["run"]
    first.close()
    second = service_factory(path)
    restored = second.snapshot()
    assert restored["busy"] is False
    assert len(restored["runs"]) == 1
    assert restored["run"]["trials"] == before["trials"]
    assert restored["run"]["config"] == before["config"]
    time.sleep(0.2)
    assert second.snapshot()["busy"] is False


def test_completed_start_command_is_not_replayed_after_server_restart(service_factory, tmp_path):
    path = tmp_path / "command-restart"
    first = service_factory(path)
    payload = {"command_id": "saved-start", "action": "start", "config": config()}
    started = first.command(payload)
    wait_for(first, lambda state: not state["busy"])
    first.close()
    second = service_factory(path)
    replayed = second.command(payload)
    assert replayed["run_id"] == started["run_id"]
    assert len(second.snapshot()["runs"]) == 1
    assert second.snapshot()["busy"] is False


def test_abrupt_server_loss_preserves_trial_and_never_autoresumes(service_factory, tmp_path):
    path = tmp_path / "crashed-console"
    script = """
import json, sys, time
from pathlib import Path
from efg.config import load_config
from efg.experiment_console import ConsoleService
service = ConsoleService(load_config(Path(sys.argv[1]) / 'configs/scale_pilot.yaml'), Path(sys.argv[2]), backend='simulated')
result = service.command({'command_id':'crash-test-start', 'action':'start', 'config':{'model':'foundgrasp', 'mode':'continuous', 'min_increase_g':1, 'limits':{'max_attempts':4}}})
print(json.dumps({'run_id':result['run_id']}), flush=True)
while True:
    service.snapshot()
    time.sleep(.025)
"""
    process = subprocess.Popen([sys.executable, "-u", "-c", script, str(ROOT), str(path)],
                               cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        record = json.loads(process.stdout.readline())
        run_path = path / record["run_id"]
        deadline = time.monotonic() + 8
        while True:
            persisted = json.loads((run_path / "snapshot.json").read_text())
            if any(trial["executed"] is True for trial in persisted["trials"]):
                break
            assert time.monotonic() < deadline, "Simulated worker never acknowledged a close"
            time.sleep(.025)
        process.kill()
        process.wait(timeout=3)
        # Restart before the orphan finishes, then recover its late trial event.
        restored = service_factory(path)
        initial = restored.snapshot()
        assert initial["run"]["status"] == "interrupted"
        state = wait_for(restored, lambda state: bool(state["run"].get("runner_finished")), timeout=8)
        assert state["busy"] is False
        assert state["run"]["status"] == "interrupted"
        assert state["run"]["fault"]
        assert len(state["run"]["trials"]) == 1
        assert state["run"]["trials"][0]["executed"] is True
        assert state["run"]["trials"][0]["status"] in {"success", "unresolved"}
        with pytest.raises(ConsoleError):
            command(restored, "start", config=config())
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=3)
        process.stdout.close()
        process.stderr.close()


@pytest.fixture
def http_console(service):
    server = make_server(service, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    origin = "http://127.0.0.1:" + str(server.server_port)

    def request(path, payload=None, *, token=True, origin_header=None, method=None):
        headers = {}
        if token:
            headers["X-Console-Token"] = service.token
        if origin_header is not None:
            headers["Origin"] = origin_header
        data = None if payload is None else json.dumps(payload).encode()
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = Request(origin + path, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5) as response:
                return response.status, response.read(), dict(response.headers)
        except HTTPError as error:
            return error.code, error.read(), dict(error.headers)

    yield origin, request
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def test_http_state_is_read_only_and_cross_origin_commands_are_denied(service, http_console):
    origin, request = http_console
    status, body, _ = request("/api/state", token=False)
    assert status == 200
    assert json.loads(body)["busy"] is False
    payload = {"command_id": str(uuid4()), "action": "start", "config": config()}
    assert request("/api/command", payload, token=False, origin_header=origin)[0] == 403
    assert request("/api/command", payload, origin_header="http://unrelated.example")[0] == 403
    assert service.snapshot()["runs"] == []
    assert request("/api/command", payload, origin_header=origin)[0] == 200
    wait_for(service, lambda state: not state["busy"])


def test_http_export_preserves_audit_and_does_not_expose_arbitrary_files(service, http_console):
    _, request = http_console
    run = run_once(service)
    review(service, run, run["trials"][0], reason="<script>window.reviewInjected=true</script>")
    status, body, headers = request("/api/export?run_id=" + run["run_id"])
    assert status == 200
    assert "application/json" in headers["Content-Type"]
    assert "<script>window.reviewInjected=true</script>" in body.decode()
    assert request("/../../../../etc/passwd")[0] in {400, 403, 404}
    log_status, log_body, _ = request("/api/log?path=/etc/passwd")
    assert log_status in {200, 400, 403, 404}
    assert b"root:x:0:0:" not in log_body
