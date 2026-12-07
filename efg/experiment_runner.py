"""Shared experiment runner for run.py and the local operation console.

The JSONL journal is the durable interface. The hardware adapter calls the same
``demo.run`` as the CLI; simulated runs never import the robot/camera stack.
"""
from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time

from .timing import CycleTiming


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class EquipmentLease(AbstractContextManager):
    """One owner for CLI and console camera/robot/scale resources on this host."""

    def __init__(self, path=None):
        self.path = Path(path or f'/tmp/exp_foundgrasp_equipment_{os.getuid()}.lock')
        self.file = None

    def __enter__(self):
        self.file = self.path.open('a+', encoding='utf-8')
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.close()
            self.file = None
            raise RuntimeError('다른 실험 실행기가 장비를 사용 중입니다. 기존 실행을 먼저 종료하세요.') from None
        self.file.seek(0)
        self.file.truncate()
        self.file.write(str(os.getpid()) + '\n')
        self.file.flush()
        return self

    def __exit__(self, *_):
        if self.file is not None:
            fcntl.flock(self.file, fcntl.LOCK_UN)
            self.file.close()
            self.file = None


class EventWriter:
    def __init__(self, path):
        self.file = Path(path).open('x', encoding='utf-8')
        self.seq = 0

    def emit(self, kind, **data):
        self.seq += 1
        record = dict(seq=self.seq, time=timestamp(), type=kind, data=data)
        self.file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        self.file.flush()
        os.fsync(self.file.fileno())
        return record

    def close(self):
        self.file.close()


class ConsoleStop:
    """Only abort maps to the existing guarded-motion stop flag.

    Graceful stop is consumed at a stationary boundary; it must not cancel the
    scale's in-flight post reading or interrupt a grasp already underway.
    """

    def __init__(self, original, controller):
        self.original = original
        self.controller = controller

    @property
    def requested(self):
        return self.original.requested or self.controller.abort_requested

    def restore(self):
        self.original.restore()


class RunnerController:
    def __init__(self, cfg, run_dir, emit):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.emit = emit
        settings = cfg.get('_console', {})
        self.mode = settings.get('mode', 'once')
        if self.mode not in ('inference', 'once', 'continuous'):
            raise ValueError('Unknown console execution mode')
        self.confirm_failures = settings.get('confirm_failures', False)
        if type(self.confirm_failures) is not bool:
            raise ValueError('confirm_failures must be a boolean')
        self.limits = settings.get('limits') or {}
        for key in ('max_attempts', 'max_consecutive_failures', 'max_no_candidates'):
            value = self.limits.get(key)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f'{key} must be a positive integer or null')
        self.trials = {}
        self.current_id = None
        self.output_dir = None
        self.reason = None
        self.fault = None
        self._control = {}
        self._last_control_error = None
        self._finalized = set()
        self._delivery_seen = set()
        self._started = {}
        self._timings = {}
        self._next_id = 1
        self._failure_streak = 0
        self._no_candidate_streak = 0
        self.parent_pid = settings.get('parent_pid')
        if self.parent_pid is not None and (type(self.parent_pid) is not int or self.parent_pid < 1):
            raise ValueError('parent_pid must be a positive integer')

    def poll(self):
        if self.parent_pid is not None and os.getppid() != self.parent_pid:
            self._control['stop_after_attempt'] = True
            if self.reason is None:
                self.reason = 'parent_lost'
                self.emit('state', phase='stopping', message='운영 서버 연결 종료 · 현재 시도 후 정지')
        path = self.run_dir / 'control.json'
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            # A malformed control channel must not silently allow more motion.
            self._control['stop_after_attempt'] = True
            if self._last_control_error != str(exc):
                self.emit('state', phase='control_error', message=f'제어 파일 오류: {exc}')
                self._last_control_error = str(exc)
            return
        if not isinstance(data, dict):
            self._control['stop_after_attempt'] = True
            return
        for key in ('abort', 'stop_after_attempt'):
            if data.get(key) is True:
                self._control[key] = True  # Commands are latched for this run.

    @property
    def abort_requested(self):
        self.poll()
        aborted = self._control.get('abort', False)
        if aborted:
            # Motion/measurement guards may exit without another should_stop
            # check. Preserve the explicit command before cleanup finalizes an
            # unmeasured trial and proposes review_required as the run reason.
            self.reason = 'abort_requested'
        return aborted

    @property
    def should_stop(self):
        self.poll()
        if self._control.get('abort'):
            self.reason = 'abort_requested'
        elif self._control.get('stop_after_attempt') and self.reason is None:
            self.reason = 'stop_after_attempt'
        return self.reason is not None

    @property
    def drain_before_next_scan(self):
        """Allow vision overlap, except when no next attempt is permitted."""
        return (self.should_stop or self.mode != 'continuous'
                or self._limit_reached('max_attempts', self.executed_count))

    @property
    def executed_count(self):
        return sum(t['executed'] is True for t in self.trials.values())

    def _limit_reached(self, key, count):
        limit = self.limits.get(key)
        return limit is not None and count >= limit

    def phase(self, phase, message=None):
        labels = {
            'Pre-grasp / adjusting width / approach': '접근 · 그리퍼 폭 조절',
            'Pre-grasp / opening': '접근 준비 · 그리퍼 개방',
            'Waiting for approach confirmation': '접근 확인 대기',
            'Approaching': '파지 자세로 접근',
            'Preparing transfer': '이송 경로 확인',
            'Returning for replanning': '경로 재선정을 위한 복귀',
            'Closing gripper': '그리퍼 닫기',
            'Waiting for baseline': '닫기 전 기준 무게 확인',
            'Reopening / retracting': '그리퍼 개방 · 후퇴',
            'Retreat / rise / transfer': '후퇴 · 상승 · 이송',
            'Retreat / rise / stop / transfer': '후퇴 · 상승 · 정지 확인 · 이송',
            'At release pose': '놓는 자세 도착',
            'Releasing': '물체 놓기',
        }
        self.emit('state', phase=phase, message=message or labels.get(phase, phase))

    def equipment(self, device, status, message=''):
        self.emit('equipment', device=device, status=status, message=message)

    def output(self, path):
        self.output_dir = Path(path)
        self.emit('run_output', path=str(self.output_dir))

    def begin(self, metadata=None):
        trial_id = self._next_id
        self._next_id += 1
        self.current_id = trial_id
        self._started[trial_id] = time.monotonic()
        self.trials[trial_id] = dict(
            id=trial_id, executed=False, status='pending', reason=None,
            delta=None, baseline=None, postWeight=None,
            threshold=self.cfg.get('scale_pilot', {}).get('min_increase_g'),
            duration=None, metadata=metadata or {},
            timing={}, timing_total_s=0., timing_scope='scan_to_release',
            timing_complete=False, timing_details={},
        )
        self._timings[trial_id] = CycleTiming(stage='캡처·안정화')
        self.publish(trial_id)
        return trial_id

    def _publish_timing(self, trial_id):
        timer = self._timings[trial_id]
        self.trials[trial_id].update(timing=dict(timer.durations),
                                    timing_total_s=timer.elapsed,
                                    timing_details=dict(timer.details))
        self.publish(trial_id)

    def timing_mark(self, stage):
        timer = self._timings.get(self.current_id)
        if timer is not None and not timer.finished:
            timer.mark(stage)
            self._publish_timing(self.current_id)

    def timing_detail(self, label, seconds, *, trial_id=None):
        # An overlapped post measurement belongs to its original trial, even
        # after the next frame's trial became current or this timer finished.
        trial_id = self.current_id if trial_id is None else trial_id
        timer = self._timings.get(trial_id)
        if timer is not None:
            timer.detail(label, seconds)
            self._publish_timing(trial_id)

    def finish_timing(self, *, complete=False, trial_id=None):
        trial_id = self.current_id if trial_id is None else trial_id
        timer = self._timings.get(trial_id)
        if timer is not None and not timer.finished:
            timer.finish()
            self.trials[trial_id]['timing_complete'] = complete
            self._publish_timing(trial_id)

    def metadata(self, values):
        return dict(values, console_trial_id=self.current_id)

    def annotate(self, **values):
        if self.current_id is None:
            return
        self.trials[self.current_id]['metadata'].update(values)
        self.publish(self.current_id)

    def publish(self, trial_id):
        # EventWriter serializes immediately; injected collectors must also
        # receive snapshots, not dictionaries later modified by another phase.
        snapshot = json.loads(json.dumps(self.trials[trial_id], allow_nan=False))
        self.emit('trial', **snapshot)

    def baseline(self, measured):
        if self.current_id is not None and measured is not None:
            self.trials[self.current_id]['baseline'] = measured.get('weight_g')
            self.publish(self.current_id)

    def close_event(self, event, acknowledged=None):
        if self.current_id is None:
            return
        trial = self.trials[self.current_id]
        if event == 'requested' and trial['executed'] is not True:
            trial['executed'] = None
        elif event == 'acknowledged' and acknowledged is True:
            trial['executed'] = True
        self.publish(self.current_id)

    def complete(self, status, reason, *, trial_id=None, executed=False,
                 observation_only=False, **values):
        trial_id = self.current_id if trial_id is None else trial_id
        if trial_id is None:
            return
        trial = self.trials[trial_id]
        if trial_id in self._finalized:
            return
        self.finish_timing(trial_id=trial_id)
        trial.update(status=status, reason=reason, executed=executed,
                     observation_only=observation_only,
                     duration=max(0., time.monotonic() - self._started[trial_id]), **values)
        trial['automatic'] = dict(status=status, executed=executed, reason=reason,
                                  delta_g=trial['delta'], baseline_g=trial['baseline'],
                                  post_g=trial['postWeight'], threshold_g=trial['threshold'])
        self._finalized.add(trial_id)
        if executed is True:
            self._failure_streak = (self._failure_streak + 1
                                    if status == 'failure' and not observation_only else 0)
        self._no_candidate_streak = (self._no_candidate_streak + 1
                                     if status in ('nocandidate', 'planning_failed') else 0)
        self.publish(trial_id)
        next_reason = None
        if status == 'unresolved' and not observation_only:
            next_reason = 'review_required'
        elif self.confirm_failures and status == 'failure' and executed is True and not observation_only:
            next_reason = 'failure_review_required'
        elif self._limit_reached('max_consecutive_failures', self._failure_streak):
            next_reason = 'max_consecutive_failures'
        elif self._limit_reached('max_no_candidates', self._no_candidate_streak):
            next_reason = 'max_no_candidates'
        elif self._limit_reached('max_attempts', self.executed_count):
            next_reason = 'max_attempts'
        elif self.mode != 'continuous':
            next_reason = 'inference_complete' if self.mode == 'inference' else 'single_attempt_complete'
        # Preserve explicit stop/abort and the first earlier pending-review
        # cause when finalizing a later, vision-only overlapped trial.
        if self.reason is None:
            self.reason = next_reason

    def without_scale(self, outcome, reason):
        """Finish a control attempt without inventing a delivery verdict."""
        if self.current_id is None:
            return
        executed = self.trials[self.current_id]['executed']
        self.annotate(delivery_measurement='disabled', control_outcome=outcome,
                      control_reason=reason)
        status = ('unmeasured' if executed is True else
                  'unresolved' if executed is None else 'nonexecuted')
        self.complete(status, 'scale_disabled', executed=executed,
                      threshold=None)

    def delivery(self, measured):
        pilot_id = measured.get('trial_id')
        if pilot_id is not None and pilot_id in self._delivery_seen:
            return
        trial_id = measured.get('metadata', {}).get('console_trial_id')
        if trial_id not in self.trials:
            return
        if pilot_id is not None:
            self._delivery_seen.add(pilot_id)
        executed = {'executed': True, 'not_executed': False, 'unknown': None}[measured['execution']]
        arrived = measured.get('delivery_detected')
        if executed is False:
            reason = measured.get('reason')
            status = {'no_detection_candidate': 'nocandidate',
                      'no_feasible_plan': 'planning_failed'}.get(reason, 'nonexecuted')
        elif executed is None or arrived is None:
            status = 'unresolved'
        else:
            status = 'success' if arrived else 'failure'
        self.complete(status, measured.get('reason'), trial_id=trial_id, executed=executed,
                      observation_only=(self.cfg.get('scale_pilot', {}).get('required', True) is False
                                        and executed is not None),
                      delta=measured.get('delta_g'),
                      baseline=(measured.get('baseline') or {}).get('weight_g'),
                      postWeight=(measured.get('post') or {}).get('weight_g'),
                      delivery=measured)

    def sync_delivery_log(self):
        """Capture results written during exceptions/scale-worker cleanup too."""
        if self.output_dir is None:
            return
        path = self.output_dir / 'delivery_events.jsonl'
        try:
            with path.open(encoding='utf-8') as source:
                for line in source:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue  # A partial final line can be retried later.
                    if event.get('type') == 'trial_result':
                        self.delivery(event)
        except FileNotFoundError:
            return

    def problem(self, code, message):
        self.fault = dict(code=code, message=message)
        self.emit('state', phase='error', message=message)

    def finalize_pending(self):
        for trial_id, trial in self.trials.items():
            if trial_id not in self._finalized:
                executed = trial['executed']
                self.complete('nonexecuted' if executed is False else 'unresolved',
                              self.reason or 'interrupted', trial_id=trial_id,
                              executed=executed)


def _wait(controller, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if controller.abort_requested:
            return False
        time.sleep(min(.05, max(0., deadline - time.monotonic())))
    return True


def run_simulated(controller):
    """Deterministic operation/arrival demo; no device stack is imported."""
    cfg = controller.cfg
    observation_only = cfg.get('scale_pilot', {}).get('required', True) is False
    settings = cfg.get('_console', {})
    delay = settings.get('simulated_step_seconds', .22)
    if isinstance(delay, bool) or not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay < 0:
        raise ValueError('simulated_step_seconds must be nonnegative and finite')
    scenario = settings.get('scenario', 'normal')
    if scenario not in ('normal', 'no_candidates', 'scale_error', 'unit_changed'):
        raise ValueError('Unknown simulated scenario')
    for device in ('camera', 'detector', 'robot', 'gripper', 'scale'):
        controller.equipment(device, 'simulated', '시뮬레이션 · 실제 장비 미연결')
    weight = 0.
    timing_labels = {
        'capture': '캡처·안정화', 'inference': '추론·시각화',
        'planning': '파지 선정·경로 계획', 'approach': '접근(폭 조절 병행)',
        'close': '파지 닫힘', 'transfer': '복귀·상승·이송', 'release': '개방',
    }
    while not controller.should_stop:
        trial_id = controller.begin({'simulated': True, 'model': cfg.get('detector', {}).get('name')})
        for phase in ('capture', 'inference', 'planning'):
            controller.timing_mark(timing_labels[phase])
            controller.phase(phase)
            if not _wait(controller, delay):
                break
        if controller.should_stop:
            break
        if scenario == 'no_candidates':
            controller.complete('nocandidate', 'no_detection_candidate')
            continue
        if controller.mode == 'inference':
            controller.complete('inference', 'preview_complete')
            continue
        controller.baseline({'weight_g': weight})
        aborted = False
        for phase in ('approach', 'close', 'transfer', 'release', 'weighing'):
            if phase == 'weighing':
                controller.finish_timing(complete=True)
                measurement_started = time.monotonic()
            else:
                controller.timing_mark(timing_labels[phase])
            controller.phase(phase)
            if phase == 'close':
                controller.close_event('requested')
                controller.close_event('acknowledged', True)
            completed = _wait(controller, delay)
            if phase == 'weighing':
                controller.timing_detail('저울 사후 측정', time.monotonic() - measurement_started)
            if not completed:
                aborted = True
                break
        if aborted:
            controller.reason = 'abort_requested'
            # The simulated operation has stopped. As with a confirmed idle
            # hardware cancellation, only an unfinished verdict needs review.
            controller.phase('stopped', '중단 요청으로 실행을 마쳤습니다.')
            break
        if scenario in ('scale_error', 'unit_changed'):
            code = 'post_measurement_error' if scenario == 'scale_error' else 'unit_or_resolution_changed'
            controller.complete('unresolved', code, executed=True, observation_only=observation_only)
            if scenario == 'scale_error' and not observation_only:
                controller.problem(code, '저울 상태를 확인한 뒤 다시 시작하세요.')
        else:
            delta = 0. if trial_id % 4 == 0 else [18.6, 35.1, 24.3][(trial_id - 1) % 3]
            before = weight
            weight += delta
            detected = delta >= float(cfg.get('scale_pilot', {}).get('min_increase_g', 1))
            controller.complete('success' if detected else 'failure',
                                'increase_detected' if detected else 'below_detection_threshold',
                                executed=True, delta=delta, baseline=before, postWeight=weight,
                                observation_only=observation_only)
    controller.finalize_pending()


def run_experiment(cfg, run_dir, *, backend='hardware', auto=True):
    """Apply shared limits and journaling to an already resolved configuration."""
    if backend not in ('hardware', 'simulated'):
        raise ValueError(f'Unknown execution backend: {backend}')
    writer = EventWriter(Path(run_dir) / 'runner_events.jsonl')
    controller = None
    exit_code = 0
    try:
        controller = RunnerController(cfg, run_dir, writer.emit)
        controller.phase('initializing', '실행기 준비 중')
        if backend == 'simulated':
            run_simulated(controller)
        else:
            from .demo import run
            run(cfg, auto=auto, dry_run=controller.mode == 'inference', controller=controller)
    except BaseException as exc:
        exit_code = 1
        print(f'\n[실행 실패] {type(exc).__name__}: {exc}', file=sys.stderr)
        if controller is not None:
            controller.problem(type(exc).__name__, str(exc) or type(exc).__name__)
        else:
            writer.emit('state', phase='error', message=str(exc))
    finally:
        if controller is not None:
            controller.sync_delivery_log()
            controller.finalize_pending()
            writer.emit('finished', reason=controller.reason or ('error' if controller.fault else 'completed'),
                        fault=controller.fault)
        else:
            writer.emit('finished', reason='error', fault=dict(code='configuration_error', message='실행 설정 오류'))
        writer.close()
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--backend', required=True, choices=('hardware', 'simulated'))
    args = parser.parse_args(argv)
    cfg = json.loads((args.run_dir / 'config.json').read_text(encoding='utf-8'))
    return run_experiment(cfg, args.run_dir, backend=args.backend)


if __name__ == '__main__':
    raise SystemExit(main())
