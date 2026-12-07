"""Local experiment console: durable runs, one runner, and an HTTP API.

This module imports neither a detector nor a hardware SDK. Only an explicit
start/check command launches a subprocess in the server's Python environment.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit
import uuid

ROOT = Path(__file__).resolve().parents[1]
MODELS = [{"id": k, "label": v} for k, v in (
    ("foundgrasp", "FoundGrasp · detector + refiner"), ("anygrasp", "AnyGrasp"),
    ("rngnet", "RNGNet"), ("gfla", "GFLA"))]
BUSY = {"starting", "running", "stopping"}
LIMITS = ("max_attempts", "max_consecutive_failures", "max_no_candidates")
DEVICES = ("robot", "gripper", "camera", "scale", "detector")


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_json(path, data):
    with Path(path).open("a") as f:
        f.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def json_lines(path):
    if not path.exists():
        return []
    records = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            records.append(json.loads(line))
        except (ValueError, TypeError):
            continue  # A process may have died while writing its final line.
    return records


def console_event(event):
    """Keep progress history small; full trial versions live in the runner journal."""
    if event.get("type") != "trial":
        return event
    data = event.get("data", {})
    summary = {key: data[key] for key in (
        "id", "executed", "status", "reason", "delta", "baseline", "postWeight",
        "threshold", "duration", "observation_only", "timing_total_s", "timing_complete",
    ) if key in data}
    metadata = data.get("metadata", {})
    summary["metadata"] = {key: metadata[key] for key in ("cycle", "inference_retry")
                           if key in metadata}
    return {**event, "data": summary, "payload_detail": "summary"}


class ConsoleError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class ConsoleService:
    def __init__(self, config, output_dir, backend="simulated", python_executable=None):
        if backend not in ("hardware", "simulated"):
            raise ValueError("backend must be hardware or simulated")
        self.config = copy.deepcopy(config)
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._lease = (self.output_dir / ".server.lock").open("a+")
        try:
            fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lease.close()
            raise RuntimeError("이 기록 폴더를 사용하는 콘솔이 이미 실행 중입니다")
        self.backend = backend
        self.python = python_executable or sys.executable
        self.token = secrets.token_urlsafe(32)
        self._lock = threading.RLock()
        self._process = None
        self._logfile = None
        self._health = None
        self._offsets = {}
        self._closed = False
        self.runs = {}
        self.active_run_id = None
        self.equipment = {k: {"status": "unchecked", "message": "시작 또는 장비 확인 시 검사"}
                          for k in DEVICES}
        policy = config.get("experiment_console", {})
        self.defaults = self.validate_config({
            "model": config.get("detector", {}).get("name", "foundgrasp"),
            "mode": "once", "min_increase_g": config.get("scale_pilot", {}).get("min_increase_g", 1),
            "confirm_failures": policy.get("confirm_failures", False),
            "limits": policy.get("limits", {}), "scenario": "normal"})
        self._commands = {}
        for record in json_lines(self.output_dir / "commands.jsonl"):
            self._commands[record["command_id"]] = record
        for path in sorted(self.output_dir.glob("*/snapshot.json")):
            try:
                run = json.loads(path.read_text())
                if run["backend"] != self.backend:
                    continue
                self.runs[run["run_id"]] = run
                # Old snapshots duplicated every complete trial update. Only
                # compact versions that still have their authoritative journal.
                journal_sequences = {event.get("seq") for event in json_lines(
                    path.parent / "runner_events.jsonl") if event.get("type") == "trial"}
                run["events"] = [console_event(event) if event.get("type") == "trial"
                                 and event.get("seq") in journal_sequences else event
                                 for event in run["events"]]
                self._ingest(run)
                if run["status"] in BUSY:
                    if run.get("runner_finished"):
                        self._finish(run)
                    else:
                        control_path = path.parent / "control.json"
                        previous = json.loads(control_path.read_text()) if control_path.exists() else {}
                        atomic_json(control_path, {"stop_after_attempt": True, "abort": previous.get("abort", False)})
                        run["recovering"] = True
                        self._interrupt(run, "console_restarted", "콘솔이 재시작되었습니다. 이전 실행을 자동 재개하지 않습니다.")
                self._save(run)
            except (OSError, ValueError, KeyError) as exc:
                print(f"기록 복원 실패 {path}: {exc}", file=sys.stderr)
        if self.runs:
            self.active_run_id = max(self.runs, key=lambda k: self.runs[k]["started_at"])

    def validate_config(self, raw):
        if not isinstance(raw, dict):
            raise ConsoleError(400, "config는 객체여야 합니다")
        allowed = {"model", "mode", "min_increase_g", "confirm_failures", "limits", "scenario"}
        if set(raw) - allowed:
            raise ConsoleError(400, "지원하지 않는 실행 설정입니다")
        model, mode = raw.get("model"), raw.get("mode", "once")
        if (not isinstance(model, str) or model not in {m["id"] for m in MODELS} or
                not isinstance(mode, str) or mode not in {"inference", "once", "continuous"}):
            raise ConsoleError(400, "모델 또는 실행 모드를 확인하세요")
        threshold = raw.get("min_increase_g", 1)
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 < threshold <= 1000:
            raise ConsoleError(400, "감지 기준은 0 초과 1000 g 이하의 유한한 숫자여야 합니다")
        confirm = raw.get("confirm_failures", False)
        if not isinstance(confirm, bool):
            raise ConsoleError(400, "실패 확인 설정은 true/false여야 합니다")
        limits = raw.get("limits", {})
        if not isinstance(limits, dict) or set(limits) - set(LIMITS):
            raise ConsoleError(400, "종료 조건을 확인하세요")
        checked = {}
        for key in LIMITS:
            value = limits.get(key)
            if value is not None and (type(value) is not int or not 1 <= value <= 1000000):
                raise ConsoleError(400, "종료 조건은 양의 정수 또는 비워 둔 값이어야 합니다")
            checked[key] = value
        scenario = raw.get("scenario", "normal")
        if not isinstance(scenario, str) or scenario not in {"normal", "no_candidates", "scale_error", "unit_changed"}:
            raise ConsoleError(400, "알 수 없는 시나리오입니다")
        if self.backend == "hardware" and scenario != "normal":
            raise ConsoleError(400, "실제 장비 실행에는 예시 시나리오를 적용할 수 없습니다")
        return dict(model=model, mode=mode, min_increase_g=float(threshold),
                    confirm_failures=confirm, limits=checked, scenario=scenario)

    def _path(self, run):
        return self.output_dir / run["run_id"]

    def _save(self, run):
        atomic_json(self._path(run) / "snapshot.json", run)

    def _event(self, run, kind, data):
        record = {"time": now(), "type": kind, "data": data}
        append_json(self._path(run) / "console_events.jsonl", record)
        run["events"].append(record)

    def _ingest(self, run):
        changed = False
        path = self._path(run) / "runner_events.jsonl"
        events = []
        if path.exists():
            with path.open("rb") as f:
                offset = self._offsets.get(run["run_id"], 0)
                f.seek(offset if offset <= path.stat().st_size else 0)
                while True:
                    position = f.tell()
                    line = f.readline()
                    if not line or not line.endswith(b"\n"):
                        self._offsets[run["run_id"]] = position
                        break
                    try:
                        events.append(json.loads(line))
                    except ValueError:
                        continue
        for event in events:
            seq = event.get("seq", 0)
            if seq <= run.get("runner_seq", 0):
                continue
            run["runner_seq"] = seq
            run["events"].append(console_event(event))
            kind, data = event.get("type"), event.get("data", {})
            if kind == "state":
                run.update({k: data[k] for k in ("phase", "message") if k in data})
                if run["status"] == "starting":
                    run["status"] = "running"
            elif kind == "equipment":
                device = data.get("device")
                if device in DEVICES:
                    run["equipment"][device] = {k: v for k, v in data.items() if k != "device"}
            elif kind == "run_output":
                run["output_dir"] = data.get("path")
            elif kind == "trial":
                trial = copy.deepcopy(data)
                old = next((t for t in run["trials"] if t["id"] == trial["id"]), None)
                if old is None:
                    trial.setdefault("reviews", [])
                    run["trials"].append(trial)
                else:
                    reviews = old.get("reviews", [])
                    old.update(trial)
                    old["reviews"] = reviews
            elif kind == "finished":
                run["runner_finished"] = data
                run["runner_ended_at"] = event.get("time")
            changed = True
        # Review journal is authoritative even if the server stopped before snapshot.
        reviews = json_lines(self._path(run) / "reviews.jsonl")
        for trial in run["trials"]:
            current = [r for r in reviews if r["trial_id"] == trial["id"]]
            if current != trial.get("reviews", []):
                trial["reviews"] = current
                changed = True
        return changed

    @staticmethod
    def _resolve_interrupted_trials(run, message):
        for trial in run["trials"]:
            if trial.get("status") == "pending":
                # An abrupt process loss can occur between ACK and its journal write.
                if trial.get("executed") is not True:
                    trial["executed"] = None
                trial.update(status="unresolved", reason=message)

    def _interrupt(self, run, code, message):
        self._resolve_interrupted_trials(run, message)
        run.update(status="interrupted", reason=code, message=message,
                   ended_at=now(), fault={"code": code, "message": message})
        self._event(run, "interrupted", run["fault"])

    def _finish(self, run):
        finished = run["runner_finished"]
        run.update(status="faulted" if finished.get("fault") else "stopped",
                   ended_at=run.get("runner_ended_at") or now(), reason=finished.get("reason", "completed"),
                   fault=finished.get("fault"), phase="stopped",
                   message=finished.get("message", finished.get("reason", "실행 종료")))
        for item in run["equipment"].values():
            if item.get("status") in ("ready", "connected", "connecting"):
                item.update(status="released", message="실행 종료 · 다음 시작 시 연결·초기화")

    def _former_runner_alive(self, run):
        """Recognize a former Linux worker without trusting a possibly reused PID."""
        pid = run.get("pid")
        if type(pid) is not int or pid <= 0:
            return False
        try:
            proc = Path("/proc") / str(pid)
            # A zombie no longer owns equipment, though kill(pid, 0) succeeds.
            stat = (proc / "stat").read_text()
            if stat.rsplit(")", 1)[1].split()[0] in {"Z", "X"}:
                return False
            args = (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
            expected = [b"-m", b"efg.experiment_runner", b"--run-dir",
                        os.fsencode(self._path(run)), b"--backend", self.backend.encode()]
            return any(args[i:i + len(expected)] == expected for i in range(len(args)))
        except (FileNotFoundError, ProcessLookupError):
            return False
        except (OSError, IndexError):
            # If the OS cannot establish termination, keep controls locked.
            return True

    def _busy(self):
        return (self._process is not None or self._health is not None or
                any(r.get("recovering") for r in self.runs.values()))

    def _pump(self):
        for recovering in self.runs.values():
            if recovering.get("recovering"):
                changed = self._ingest(recovering)
                # Retain the restart gate, but recover authoritative late results
                # from a former runner that is finishing its current attempt.
                if not self._former_runner_alive(recovering):
                    # Drain once more after exit; the final event may have landed
                    # between the first read and the process check.
                    self._ingest(recovering)
                    self._resolve_interrupted_trials(
                        recovering, "이전 실행기가 종료되어 시도의 완료 여부를 확인할 수 없습니다.")
                    recovering["recovering"] = False
                    recovering["status"] = "interrupted"
                    recovering["phase"] = "stopped"
                    recovering["ended_at"] = recovering.get("runner_ended_at") or recovering["ended_at"]
                    changed = True
                if changed:
                    self._save(recovering)
        if self._process is not None:
            run = self.runs[self.active_run_id]
            changed = self._ingest(run)
            exitcode = self._process.poll()
            if exitcode is not None:
                self._ingest(run)
                finished = run.get("runner_finished")
                if finished:
                    self._finish(run)
                else:
                    self._interrupt(run, "runner_exit", f"실행기 종료 코드 {exitcode}. 실행기 로그를 확인하세요.")
                self._process = None
                if self._logfile:
                    self._logfile.close()
                    self._logfile = None
                changed = True
            if changed:
                self._save(run)
        self._pump_health()

    @staticmethod
    def _pending(run):
        return [t["id"] for t in run["trials"] if t.get("executed") is True and
                not t.get("observation_only", False) and
                not t.get("reviews") and (t.get("status") == "unresolved" or
                (t.get("status") == "failure" and run["config"]["confirm_failures"]))]

    def snapshot(self, run_id=None):
        with self._lock:
            self._pump()
            selected = run_id or self.active_run_id
            if selected is not None and selected not in self.runs:
                raise ConsoleError(404, "실행 기록을 찾을 수 없습니다")
            run = copy.deepcopy(self.runs.get(selected))
            if run:
                run["pending_review_trial_ids"] = self._pending(run)
                end = datetime.fromisoformat(run["ended_at"]) if run.get("ended_at") else datetime.now(timezone.utc)
                run["elapsed_seconds"] = max(0, (end - datetime.fromisoformat(run["started_at"])).total_seconds())
                run["events"] = run["events"][-100:]
            runs = [{k: r.get(k) for k in ("run_id", "status", "started_at", "ended_at")} |
                    {"model": r["config"]["model"]} for r in sorted(self.runs.values(), key=lambda r: r["started_at"], reverse=True)]
            return dict(backend=self.backend, connected=True, busy=self._busy(),
                        checking_equipment=self._health is not None, token=self.token,
                        active_run_id=self.active_run_id, runs=runs, run=run,
                        defaults=copy.deepcopy(self.defaults), models=MODELS, equipment=copy.deepcopy(self.equipment))

    def _resolved_config(self, settings, run_dir):
        cfg = copy.deepcopy(self.config)
        cfg.setdefault("detector", {})["name"] = settings["model"]
        if settings["model"] == "foundgrasp":
            cfg["detector"].setdefault("foundgrasp", {}).setdefault("refiner", {})["enabled"] = True
        scale = cfg.setdefault("scale_pilot", {})
        scale.setdefault("enabled", True)
        scale["min_increase_g"] = settings["min_increase_g"]
        cfg.setdefault("output", {}).update(dir=str(run_dir / "artifacts"), save_cycles=True)
        cfg["_console"] = dict(mode=settings["mode"], confirm_failures=settings["confirm_failures"],
                               limits=settings["limits"], scenario=settings["scenario"], parent_pid=os.getpid())
        return cfg

    def _start(self, payload):
        if self._busy():
            raise ConsoleError(409, "현재 실행 또는 장비 확인이 끝난 뒤 시작하세요")
        if payload.get("run_id") is not None and payload["run_id"] != self.active_run_id:
            raise ConsoleError(409, "현재 실행 상태를 새로 불러온 뒤 시작하세요")
        if self.active_run_id:
            previous = self.runs[self.active_run_id]
            if self._pending(previous):
                raise ConsoleError(409, "미답변 판정을 먼저 기록하세요")
            if previous.get("fault"):
                raise ConsoleError(409, "장비 상태 확인을 먼저 완료하세요")
        settings = self.validate_config(payload.get("config", self.defaults))
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
        path = self.output_dir / run_id
        path.mkdir()
        cfg = self._resolved_config(settings, path)
        atomic_json(path / "config.json", cfg)
        atomic_json(path / "control.json", {"stop_after_attempt": False, "abort": False})
        run = dict(run_id=run_id, backend=self.backend, config=settings, started_at=now(),
                   ended_at=None, status="starting", reason=None, phase="initializing", message="장비·모델 초기화 중",
                   trials=[], events=[], equipment=copy.deepcopy(self.equipment), fault=None,
                   output_dir=str(path / "artifacts"), runner_seq=0)
        self.runs[run_id] = run
        self.active_run_id = run_id
        self._save(run)
        self._event(run, "start_requested", {"config": settings})
        try:
            self._logfile = (path / "runner.log").open("ab", buffering=0)
            self._process = subprocess.Popen([self.python, "-u", "-m", "efg.experiment_runner",
                "--run-dir", str(path), "--backend", self.backend], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=self._logfile, stderr=subprocess.STDOUT,
                start_new_session=True)
            run["pid"] = self._process.pid
            self.defaults = copy.deepcopy(settings)
        except OSError as exc:
            self._interrupt(run, "launch_error", str(exc))
            if self._logfile:
                self._logfile.close()
                self._logfile = None
        self._save(run)
        return {"run_id": run_id}

    def _get_run(self, payload, *, current=True):
        run_id = payload.get("run_id")
        if not isinstance(run_id, str) or run_id not in self.runs:
            raise ConsoleError(404, "실행 ID를 확인하세요")
        if current and run_id != self.active_run_id:
            raise ConsoleError(409, "이전 실행에는 제어 명령을 보낼 수 없습니다")
        return self.runs[run_id]

    def _review(self, payload):
        if self._busy():
            raise ConsoleError(409, "현재 실행이 종료된 뒤 검토하세요")
        run = self._get_run(payload, current=False)
        trial = next((t for t in run["trials"] if t["id"] == payload.get("trial_id")), None)
        if not trial or trial.get("executed") is not True or trial.get("status") not in {"success", "failure", "unresolved"}:
            raise ConsoleError(409, "실제로 실행한 완료 시도만 도착 여부를 검토할 수 있습니다")
        decision, reason = payload.get("decision"), payload.get("reason")
        if (not isinstance(decision, str) or decision not in {"success", "failure", "defer"} or
                not isinstance(reason, str) or not reason.strip() or len(reason) > 240):
            raise ConsoleError(400, "판단과 240자 이내의 확인 근거를 입력하세요")
        review = dict(review_id=len(trial.get("reviews", [])) + 1, run_id=run["run_id"],
                      trial_id=trial["id"], decision=decision, reason=reason.strip(),
                      reviewed_at=now(), source="user", backend=self.backend,
                      command_id=payload["command_id"])
        append_json(self._path(run) / "reviews.jsonl", review)
        trial.setdefault("reviews", []).append(review)
        self._event(run, "review_recorded", review)
        self._save(run)
        return {"run_id": run["run_id"]}

    def _check_equipment(self, payload, *, acknowledge_robot_warning=None):
        if self._busy():
            raise ConsoleError(409, "실행 중에는 별도의 장비 연결을 만들 수 없습니다")
        run = self._get_run(payload) if payload.get("run_id") else None
        if run and self._pending(run):
            raise ConsoleError(409, "미답변 판정을 먼저 기록하세요")
        if acknowledge_robot_warning is not None:
            robot = (run["equipment"] if run else self.equipment).get("robot", {})
            if (acknowledge_robot_warning != 14 or robot.get("status") != "warning" or
                    robot.get("error_code") != 0 or robot.get("warn_code") != 14):
                raise ConsoleError(409, "장비 상태 확인으로 로봇 경고 14를 먼저 확인하세요")
        health_id = "check_" + uuid.uuid4().hex
        path = self.output_dir / health_id
        settings = run["config"] if run else self.defaults
        if payload.get("config") is not None and not (run and run.get("fault")):
            settings = self.validate_config(payload["config"])
        if acknowledge_robot_warning is not None and settings["mode"] == "inference":
            raise ConsoleError(409, "로봇을 사용하는 실행 모드에서 경고 확인·해제를 요청하세요")
        path.mkdir()
        cfg = self._resolved_config(settings, path)
        if acknowledge_robot_warning is not None:
            cfg["_console"]["acknowledge_robot_warning"] = acknowledge_robot_warning
        atomic_json(path / "config.json", cfg)
        log = (path / "check.log").open("ab", buffering=0)
        try:
            process = subprocess.Popen([self.python, "-u", "-m", "efg.console_health",
                "--directory", str(path), "--backend", self.backend], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            log.close()
            raise ConsoleError(503, f"장비 확인 실행기를 시작할 수 없습니다: {exc}") from exc
        self._health = dict(process=process, path=path, log=log, run_id=run["run_id"] if run else None,
                            started=time.monotonic())
        self.equipment = {k: {"status": "checking", "message": "움직임 없이 연결·상태 확인 중"} for k in self.equipment}
        if run:
            run["equipment"] = copy.deepcopy(self.equipment)
            self._event(run, "equipment_check_requested", {
                "config": settings, "acknowledge_robot_warning": acknowledge_robot_warning})
            self._save(run)
        return {"run_id": run["run_id"] if run else None}

    def _pump_health(self):
        job = self._health
        if not job:
            return
        if time.monotonic() - job["started"] > 90 and job["process"].poll() is None:
            # The read-only probe has its own session; include its camera child.
            try:
                os.killpg(job["process"].pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # The read-only probe exited between poll and killpg.
        if job["process"].poll() is None:
            return
        try:
            result = json.loads((job["path"] / "result.json").read_text())
        except (OSError, ValueError):
            result = {"ok": False, "equipment": {k: {"status": "error", "message": "상태 확인 실패: " + str(job["path"] / "check.log")} for k in self.equipment}}
        self.equipment = result["equipment"]
        self.equipment.setdefault("detector", {"status": "unchecked", "message": "모델 로딩은 실행 시 확인"})
        run = self.runs.get(job["run_id"])
        if run:
            run["equipment"] = copy.deepcopy(self.equipment)
            if result.get("ok"):
                run.update(fault=None, status="stopped", message="장비 확인 완료 · 다음 실행은 시작 버튼을 누르세요")
            self._event(run, "equipment_checked", result)
            self._save(run)
        job["log"].close()
        self._health = None

    def command(self, payload):
        with self._lock:
            self._pump()
            if self._closed:
                raise ConsoleError(409, "콘솔을 종료하는 중입니다")
            if not isinstance(payload, dict):
                raise ConsoleError(400, "명령은 JSON 객체여야 합니다")
            command_id = payload.get("command_id")
            if not isinstance(command_id, str) or not 1 <= len(command_id) <= 128:
                raise ConsoleError(400, "고유 command_id가 필요합니다")
            try:
                serialized = json.dumps(payload, sort_keys=True, allow_nan=False)
            except (ValueError, TypeError) as exc:
                raise ConsoleError(400, "명령에는 유한한 숫자와 JSON 값만 사용할 수 있습니다") from exc
            fingerprint = hashlib.sha256(serialized.encode()).hexdigest()
            old = self._commands.get(command_id)
            if old:
                if old["fingerprint"] != fingerprint:
                    raise ConsoleError(409, "같은 command_id에 다른 명령을 사용할 수 없습니다")
                if "result" not in old:
                    raise ConsoleError(409, "이 명령의 처리 결과가 미확정입니다. 현재 실행 상태와 기록을 확인하세요")
                if "error" in old["result"]:
                    raise ConsoleError(old["result"]["status"], old["result"]["error"])
                selected = old["result"].get("run_id") if payload.get("action") == "review" else None
                return {**old["result"], "state": self.snapshot(selected)}
            entry = dict(command_id=command_id, fingerprint=fingerprint, time=now())
            append_json(self.output_dir / "commands.jsonl", entry)
            self._commands[command_id] = entry
            try:
                action = payload.get("action")
                if not isinstance(action, str):
                    raise ConsoleError(400, "지원하지 않는 명령입니다")
                if action == "start":
                    result = self._start(payload)
                elif action in {"stop_after_attempt", "abort"}:
                    run = self._get_run(payload)
                    if not self._process and not run.get("recovering"):
                        raise ConsoleError(409, "실행 중인 시도가 없습니다")
                    control_path = self._path(run) / "control.json"
                    control = json.loads(control_path.read_text())
                    control["stop_after_attempt"] = True
                    control["abort"] = control.get("abort", False) or action == "abort"
                    atomic_json(control_path, control)
                    if self._process:
                        run["status"] = "stopping"
                    self._event(run, action, {"message": "실행기에 정지 요청 전달"})
                    self._save(run)
                    result = {"run_id": run["run_id"]}
                elif action == "review":
                    result = self._review(payload)
                elif action == "check_equipment":
                    result = self._check_equipment(payload)
                elif action == "acknowledge_robot_warning":
                    result = self._check_equipment(payload, acknowledge_robot_warning=14)
                else:
                    raise ConsoleError(400, "지원하지 않는 명령입니다")
                entry["result"] = {"ok": True, **result}
            except ConsoleError as exc:
                entry["result"] = {"status": exc.status, "error": str(exc)}
                append_json(self.output_dir / "commands.jsonl", entry)
                raise
            append_json(self.output_dir / "commands.jsonl", entry)
            selected = entry["result"].get("run_id") if payload.get("action") == "review" else None
            return {**entry["result"], "state": self.snapshot(selected)}

    def export(self, run_id):
        with self._lock:
            self._pump()
            run = self._get_run({"run_id": run_id}, current=False)
            exported = copy.deepcopy(run)
            journal_path = self._path(run) / "runner_events.jsonl"
            journal = {event.get("seq"): event for event in json_lines(journal_path)
                       if event.get("type") == "trial"}
            missing = []
            for index, event in enumerate(exported["events"]):
                if event.get("type") == "trial" and event.get("payload_detail") == "summary":
                    original = journal.get(event.get("seq"))
                    if original is None:
                        missing.append(event.get("seq"))
                    else:
                        exported["events"][index] = original
            return {"schema_version": 1, "exported_at": now(), "run": exported,
                    "audit": {"runner_events_journal": str(journal_path),
                              "historical_trial_events": "partially_available" if missing else "complete",
                              "missing_trial_event_sequences": missing},
                    "resolved_config": json.loads((self._path(run) / "config.json").read_text())}

    def log(self, run_id):
        with self._lock:
            run = self._get_run({"run_id": run_id}, current=False)
            path = self._path(run) / "runner.log"
            if not path.exists():
                return ""
            with path.open("rb") as f:
                f.seek(max(0, path.stat().st_size - 64000))
                return f.read().decode("utf-8", errors="replace")

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._process:
                run = self.runs[self.active_run_id]
                control_path = self._path(run) / "control.json"
                previous = json.loads(control_path.read_text())
                atomic_json(control_path, {"stop_after_attempt": True, "abort": previous.get("abort", False)})
                run["status"] = "stopping"
                self._save(run)
                try:
                    self._process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass  # Let the robot runner reach its measurement/motion boundary.
            self._pump()
            if self._health:
                if self._health["process"].poll() is None:
                    try:
                        os.killpg(self._health["process"].pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        self._health["process"].wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(self._health["process"].pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        self._health["process"].wait(timeout=2)
                self._health["log"].close()
                self._health = None
            if self._logfile:
                self._logfile.close()
                self._logfile = None
            fcntl.flock(self._lease, fcntl.LOCK_UN)
            self._lease.close()


def make_server(service, host="127.0.0.1", port=8766):
    if host != "127.0.0.1":
        raise ValueError("로봇 콘솔은 127.0.0.1에만 바인딩합니다")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, status, body, *, download=None):
            data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if download:
                self.send_header("Content-Disposition", 'attachment; filename="' + download + '"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _local(self):
            port = self.server.server_port
            return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self):
            if not self._local():
                self._json(403, {"error": "로컬 콘솔 주소로 접속하세요"})
                return
            try:
                parsed = urlsplit(self.path)
                run_id = parse_qs(parsed.query).get("run_id", [None])[0]
                if parsed.path == "/api/state":
                    self._json(200, service.snapshot(run_id))
                elif parsed.path == "/api/export":
                    result = service.export(run_id)
                    self._json(200, result, download=result["run"]["run_id"] + ".json")
                elif parsed.path == "/api/log":
                    self._json(200, {"text": service.log(run_id)})
                elif parsed.path in {"/", "/index.html"}:
                    data = (ROOT / "efg" / "console_web" / "index.html").read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Frame-Options", "DENY")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self._json(404, {"error": "찾을 수 없는 주소입니다"})
            except ConsoleError as exc:
                self._json(exc.status, {"error": str(exc)})

        def do_POST(self):
            origin = self.headers.get("Origin")
            expected = "http://" + self.headers.get("Host", "")
            if (not self._local() or (origin is not None and origin != expected) or
                    not secrets.compare_digest(self.headers.get("X-Console-Token", ""), service.token)):
                self._json(403, {"error": "콘솔 인증 또는 출처를 확인하세요"})
                return
            if self.path != "/api/command":
                self._json(404, {"error": "찾을 수 없는 주소입니다"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 16384 or self.headers.get_content_type() != "application/json":
                    raise ConsoleError(400, "16 KB 이하의 JSON 명령이 필요합니다")
                def reject(value):
                    raise ValueError("비유한 숫자는 허용하지 않습니다")
                payload = json.loads(self.rfile.read(length), parse_constant=reject)
                self._json(200, service.command(payload))
            except ConsoleError as exc:
                self._json(exc.status, {"error": str(exc)})
            except (ValueError, TypeError) as exc:
                self._json(400, {"error": str(exc)})
            except Exception as exc:
                print(f"콘솔 명령 오류: {exc}", file=sys.stderr)
                self._json(500, {"error": "명령 처리 중 오류가 발생했습니다. 현재 상태와 서버 로그를 확인하세요"})

    return ThreadingHTTPServer((host, port), Handler)


def serve_console(config, *, simulate=False, port=8766, output_dir=None):
    """Serve the GUI without connecting equipment until an explicit command."""
    backend = "simulated" if simulate else "hardware"
    output = output_dir or ROOT / "outputs" / ("console_simulated" if simulate else "console")
    service = ConsoleService(config, output, backend=backend)
    server = None
    try:
        server = make_server(service, port=port)
        print(f"실험 콘솔: http://127.0.0.1:{server.server_port}/", flush=True)
        print("모의 실행 · 장비 미연결" if simulate else "실제 장비 모드 · 화면에서 시작을 눌러야 장비를 연결합니다", flush=True)
        print(f"자동 저장: {service.output_dir}", flush=True)
        server.serve_forever(poll_interval=.25)
    except KeyboardInterrupt:
        print("\n콘솔 종료 · 진행 중인 시도는 판정을 마친 뒤 정지 요청")
    finally:
        if server:
            server.server_close()
        service.close()
    return 0
