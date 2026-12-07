"""Provisional destination-arrival measurements, without an object inventory.

Weight changes are evidence of arrival, not verified object counts.  A successful
research grasp may deliver one or more objects, but this commissioning tool does
not publish a paper GSR or DR from unverified scale thresholds.
"""
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

from efg.scale import DymoScale, ScaleError, ScaleLog, ScaleStatus, StabilityConfig, utc_now


_GRAMS_PER_UNIT = {1: .001, 2: 1., 3: 1000., 11: 28.349523125, 12: 453.59237}


class _FirstIncrease(Exception):
    """Internal successful early return from the reader's sample callback."""
    def __init__(self, measurement):
        self.measurement = measurement


class _ZeroBaselineRequested(Exception):
    """Restart the fresh baseline window after one explicit zero request."""


def _positive(value, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f'{name} must be a finite positive number')
    return float(value)


class DeliveryPilot:
    """One fresh baseline and one fresh post-transfer measurement per trial.

    ``requested`` must be logged immediately before the actual close command;
    ``acknowledged`` records its boolean return. Retransmissions share one trial.
    A missing/negative acknowledgement leaves execution unknown, since a command
    can physically execute even when its acknowledgement is lost.
    """

    def __init__(self, settings, outdir, *, source='robot', reader=None):
        if not isinstance(settings, dict):
            raise ValueError('scale pilot settings must be a dictionary')
        self.min_increase_g = _positive(settings.get('min_increase_g'), 'min_increase_g')
        self.timeout_s = _positive(settings.get('timeout_s', 10.), 'timeout_s')
        self.stability = StabilityConfig(**settings.get('stability', {}))
        self.positive_detection = settings.get('positive_detection', 'stable')
        if self.positive_detection not in ('stable', 'first_increase'):
            raise ValueError("positive_detection must be 'stable' or 'first_increase'")
        self.threshold_rule = settings.get('threshold_rule', 'resolution_band')
        if self.threshold_rule not in ('direct', 'resolution_band'):
            raise ValueError("threshold_rule must be 'direct' or 'resolution_band'")
        if type(settings.get('overlap_measurements', False)) is not bool:
            raise ValueError('overlap_measurements must be a boolean')
        self.destination_contained_assumption = self.positive_detection == 'first_increase'
        if source not in ('robot', 'manual'):
            raise ValueError("source must be 'robot' or 'manual'")
        self.source = source
        self.required = settings.get('required', True)
        if type(self.required) is not bool:
            raise ValueError('scale_pilot.required must be a boolean')
        self.unavailable_reason = None
        self.auto_zero_under_zero = settings.get('auto_zero_under_zero', False)
        if type(self.auto_zero_under_zero) is not bool:
            raise ValueError('auto_zero_under_zero must be a boolean')
        if reader is None and self.auto_zero_under_zero:
            from .scale_zero import AutoZeroDymoScale
            reader = AutoZeroDymoScale(settings.get('device'))
        self.reader = reader if reader is not None else DymoScale(settings.get('device'))
        self.outdir = Path(outdir)
        self._events = None
        self._raw = None
        self._current = None
        self._results = []
        self._next_id = 1
        self._opened = False
        self._closed = False
        self._started_utc = None
        self._started_monotonic = None

    @property
    def pending(self):
        return self._current is not None

    def _now(self):
        return self.reader.now() if hasattr(self.reader, 'now') else time.monotonic()

    def _event(self, kind, **data):
        record = dict(type=kind, timestamp_utc=utc_now(), monotonic_s=self._now(), **data)
        self._events.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        self._events.flush()

    def __enter__(self):
        if self._opened or self._closed:
            raise RuntimeError('DeliveryPilot contexts cannot be reused')
        self.outdir.mkdir(parents=True, exist_ok=True)
        for filename in ('delivery_events.jsonl', 'scale_samples.jsonl', 'delivery_summary.json'):
            if (self.outdir / filename).exists():
                raise FileExistsError(self.outdir / filename)
        self._events = (self.outdir / 'delivery_events.jsonl').open('x', encoding='utf-8')
        try:
            try:
                self.reader.open()
            except ScaleError as exc:
                if self.required:
                    raise
                self.reader.close()
                self.unavailable_reason = str(exc)
            self._opened = True
            self._started_utc = utc_now()
            self._started_monotonic = self._now()
            self._raw = ScaleLog(self.outdir / 'scale_samples.jsonl', source=self.source,
                                 device=getattr(self.reader, 'device', None),
                                 stability=self.stability, monotonic_s=self._now())
            self._event('session', schema_version=1, source=self.source,
                        required=self.required, unavailable_reason=self.unavailable_reason,
                        auto_zero_under_zero=self.auto_zero_under_zero,
                        min_increase_g=self.min_increase_g, timeout_s=self.timeout_s,
                        stability=asdict(self.stability),
                        positive_detection=self.positive_detection,
                        threshold_rule=self.threshold_rule,
                        destination_contained_assumption=self.destination_contained_assumption,
                        research_success_definition='one_or_more_objects_delivered',
                        measurement='provisional_weight_increase',
                        execution_definition=('acknowledged_gripper_close_command' if self.source == 'robot'
                                              else 'operator_confirmed_manual_step'),
                        raw_samples='scale_samples.jsonl')
            return self
        except BaseException:
            if self._raw is not None:
                self._raw.close()
            self.reader.close()
            self._events.close()
            self._closed = True
            raise

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self.pending:
                self.finish('interrupted' if exc is not None else 'unfinished',
                            reason=type(exc).__name__ if exc is not None else 'context_closed_with_pending_trial',
                            measure=False)
            self._event('end', exception_type=exc_type.__name__ if exc_type else None,
                        summary=self.summary())
            self._raw.write(dict(type='end', timestamp_utc=utc_now(), monotonic_s=self._now()))
            self._save_summary()
        finally:
            try:
                self.reader.close()
            finally:
                if self._raw is not None:
                    self._raw.close()
                if self._events is not None:
                    self._events.close()
                self._closed = True
        return False

    def _require_open(self):
        if not self._opened or self._closed:
            raise RuntimeError('Use DeliveryPilot inside a context manager')

    def _new_trial(self, metadata):
        # Copy through JSON before opening a trial: unsupported metadata must
        # never cause the first logging failure after a physical command.
        metadata = json.loads(json.dumps(metadata or {}, allow_nan=False))
        result = dict(trial_id=self._next_id, metadata=metadata,
                      started_utc=utc_now(), started_monotonic_s=self._now(),
                      execution='not_executed', close_requests=0, acknowledgements=[],
                      baseline=None, post=None, delivery_detected=None,
                      delta_g=None, delta_range_g=None, delivered_count=None,
                      gsr_verified=None, min_increase_g=self.min_increase_g,
                      positive_detection=self.positive_detection,
                      threshold_rule=self.threshold_rule)
        self._next_id += 1
        return result

    def _measurement(self, phase, check):
        if check is not None:
            check()
        if self.unavailable_reason is not None:
            raise ScaleError(self.unavailable_reason)
        samples = []
        trial_id = self._current['trial_id']
        from .scale_zero import UnderZeroWindow
        negative = UnderZeroWindow(self.stability)
        zero_attempted = False

        def on_sample(sample):
            self._raw.write(dict(sample.to_record(), trial_id=trial_id, phase=phase))
            samples.append(sample)
            if check is not None:
                check()
            if (phase == 'baseline' and self.auto_zero_under_zero and not zero_attempted
                    and negative.add(sample)):
                raise _ZeroBaselineRequested()
            if (phase == 'post' and self.positive_detection == 'first_increase'
                    and sample.weight_g is not None and sample.invalid_reason is None
                    and sample.status in (ScaleStatus.ZERO, ScaleStatus.MOVING, ScaleStatus.STABLE)):
                quantum = _GRAMS_PER_UNIT[sample.unit_code] * 10. ** sample.exponent
                measurement = dict(
                    weight_g=sample.weight_g, spread_g=0., samples=1, window_s=0.,
                    start_monotonic_s=sample.monotonic_s, end_monotonic_s=sample.monotonic_s,
                    timestamp_utc=sample.timestamp_utc,
                    min_weight_g=sample.weight_g, max_weight_g=sample.weight_g,
                    unit=sample.unit, unit_code=sample.unit_code, exponent=sample.exponent,
                    encoded_quantum_g=quantum, resolution_g=max(2., quantum),
                    method='first_increase', stability_confirmed=False,
                    status_name=sample.status.name)
                candidate = dict(baseline=self._current['baseline'], post=measurement)
                # Early and settled decisions share the configured threshold
                # rule and unit checks. A below-threshold sample never ends a
                # trial early; it still needs the normal stability window.
                if self._compare(candidate)[0] is True:
                    raise _FirstIncrease(measurement)

        try:
            if check is not None:
                check()
            deadline = self._now() + self.timeout_s
            while True:
                remaining = deadline - self._now()
                if remaining <= 0:
                    raise ScaleError('자동 영점 후 새 기준 무게 확보 시간 초과')
                try:
                    options = {'check': check} if getattr(
                        self.reader, 'interruptible_stable_read', False) is True else {}
                    stable = self.reader.read_stable(remaining, config=self.stability,
                                                    on_sample=on_sample, **options)
                    break
                except _ZeroBaselineRequested:
                    if self._now() >= deadline:
                        raise ScaleError('자동 영점 요청 전 기준 무게 확보 시간 초과')
                    if phase != 'baseline' or self._current['close_requests']:
                        raise ScaleError('파지 시작 후에는 자동 영점을 수행할 수 없습니다')
                    zero_attempted = True
                    self._event('auto_zero_requested', trial_id=trial_id, phase=phase,
                                before_weight_g=samples[-1].weight_g)
                    request = getattr(self.reader, 'request_zero', None)
                    if not callable(request):
                        raise ScaleError('저울 reader가 자동 영점을 지원하지 않습니다')
                    evidence = request()
                    self._event('auto_zero_command_returned', trial_id=trial_id, evidence=evidence)
                    # read_stable drains queued reports and starts a new window.
        except _FirstIncrease as detected:
            result = detected.measurement
            self._event('measurement', trial_id=trial_id, phase=phase, measurement=result)
            return result
        except BaseException as exc:
            self._raw.write(dict(type='error', timestamp_utc=utc_now(), monotonic_s=self._now(),
                                 trial_id=trial_id, phase=phase, error_type=type(exc).__name__,
                                 message=str(exc), raw_hex=getattr(exc, 'raw_hex', None)))
            raise
        accepted = [s for s in samples if stable.start_monotonic_s <= s.monotonic_s <= stable.end_monotonic_s]
        result = asdict(stable)
        result.update(method='stable', stability_confirmed=True,
                      window_s=stable.end_monotonic_s - stable.start_monotonic_s)
        # Only the accepted stability window defines units/resolution. Earlier
        # transient unit-unavailable or moving reports remain in the raw log.
        if (len(accepted) != stable.samples or not accepted
                or any(not sample.stable for sample in accepted)):
            raise ScaleError('Stable reading does not match its recorded samples')
        if zero_attempted:
            verified = all(sample.weight_g == 0 for sample in accepted)
            self._event('auto_zero_verified', trial_id=trial_id, verified=verified,
                        weight_g=stable.weight_g, samples=stable.samples)
            if not verified:
                raise ScaleError('자동 영점 후 새 정상 0 g 구간을 확인하지 못했습니다')
            result['auto_zero_verified'] = True
        units = {(s.unit_code, s.exponent) for s in accepted}
        result.update(min_weight_g=min(s.weight_g for s in accepted),
                      max_weight_g=max(s.weight_g for s in accepted))
        if len(units) != 1:
            result['invalid_reason'] = 'resolution_changed_within_window'
        else:
            unit_code, exponent = next(iter(units))
            encoded_quantum_g = _GRAMS_PER_UNIT[unit_code] * 10. ** exponent
            # The M25 specifies a 2 g minimum display increment even when its
            # HID encoding permits 1 g values. Use the coarser step as a
            # conservative device display floor, not calibrated accuracy.
            result.update(unit=accepted[-1].unit, unit_code=unit_code, exponent=exponent,
                          encoded_quantum_g=encoded_quantum_g,
                          resolution_g=max(2., encoded_quantum_g))
        self._event('measurement', trial_id=trial_id, phase=phase, measurement=result)
        return result

    def _optional_error(self, exc):
        from .delivery_async import ScaleMeasurementCancelled, ScaleObservationSkipped
        if self.required or not isinstance(exc, ScaleError) or isinstance(exc, ScaleMeasurementCancelled):
            return False
        # Missing/broken scales are disabled for this session. A healthy but
        # unfinished observation may try again during the next approach.
        if not isinstance(exc, ScaleObservationSkipped):
            self.unavailable_reason = str(exc)
        return True

    def begin(self, metadata=None, check=None):
        self._require_open()
        if self.pending:
            raise RuntimeError('Finish the current delivery trial before beginning another')
        self._current = self._new_trial(metadata)
        self._event('trial_begin', trial_id=self._current['trial_id'], metadata=self._current['metadata'])
        try:
            self._current['baseline'] = self._measurement('baseline', check)
            if self._current['baseline'].get('invalid_reason'):
                raise ScaleError(self._current['baseline']['invalid_reason'])
        except BaseException as exc:
            self._current['error'] = dict(type=type(exc).__name__, message=str(exc))
            if self._optional_error(exc):
                self._current['baseline'] = None
                self._event('observation_unavailable', trial_id=self._current['trial_id'],
                            phase='baseline', error=self._current['error'])
                return None  # Preserve trial and subsequent close acknowledgement.
            self.finish('baseline_error', reason='baseline_error', measure=False)
            raise
        return dict(self._current['baseline'])

    def close_event(self, event, acknowledged=None):
        self._require_open()
        if not self.pending:
            raise RuntimeError('Begin a delivery trial before sending a close command')
        trial = self._current
        if event == 'requested':
            trial['close_requests'] += 1
            if trial['execution'] != 'executed':
                trial['execution'] = 'unknown'
        elif event == 'acknowledged':
            if type(acknowledged) is not bool:
                raise ValueError('acknowledged must be a boolean')
            if len(trial['acknowledgements']) >= trial['close_requests']:
                raise RuntimeError('Acknowledgement has no matching close request')
            trial['acknowledgements'].append(acknowledged)
            if acknowledged:
                trial['execution'] = 'executed'
        else:
            raise ValueError(f'Unknown close event: {event}')
        self._event('close_command', trial_id=trial['trial_id'], event=event,
                    request_number=trial['close_requests'], acknowledged=acknowledged,
                    execution=trial['execution'])

    def _compare(self, trial=None):
        trial = self._current if trial is None else trial
        pre, post = trial['baseline'], trial['post']
        trial['delta_g'] = post['weight_g'] - pre['weight_g']
        if pre.get('invalid_reason') or post.get('invalid_reason'):
            return None, pre.get('invalid_reason') or post.get('invalid_reason')
        if (pre['unit_code'], pre['exponent']) != (post['unit_code'], post['exponent']):
            return None, 'unit_or_resolution_changed'
        # Range + half a displayed quantum per reading: a conservative decision
        # band, not a statistical confidence interval or calibrated accuracy.
        low = post['min_weight_g'] - post['resolution_g'] / 2 - pre['max_weight_g'] - pre['resolution_g'] / 2
        high = post['max_weight_g'] + post['resolution_g'] / 2 - pre['min_weight_g'] + pre['resolution_g'] / 2
        trial['delta_range_g'] = [low, high]
        if self.threshold_rule == 'direct':
            # The display-resolution band remains evidence in the log, but
            # does not veto a direct comparison of the measured difference.
            if trial['delta_g'] >= self.min_increase_g:
                return True, 'increase_detected'
            return False, 'below_detection_threshold'
        if trial['delta_g'] < -self.stability.tolerance_g:
            return None, 'negative_weight_change'
        if low >= self.min_increase_g:
            return True, 'increase_detected'
        if high < self.min_increase_g:
            return False, 'below_detection_threshold'
        return None, 'threshold_ambiguous'

    def finish(self, control_outcome, reason=None, *, measure=True, check=None):
        self._require_open()
        if not self.pending:
            raise RuntimeError('There is no pending delivery trial')
        trial = self._current
        trial.update(control_outcome=control_outcome, control_reason=reason)
        error = None
        if trial['execution'] == 'not_executed':
            trial['reason'] = reason or 'close_not_requested'
        elif not measure:
            trial['reason'] = reason or 'post_measurement_skipped'
        elif trial['baseline'] is None:
            trial['reason'] = 'baseline_unavailable'
        else:
            try:
                trial['post'] = self._measurement('post', check)
                trial['delivery_detected'], trial['reason'] = self._compare()
            except BaseException as exc:
                trial['reason'] = 'post_measurement_error'
                trial['error'] = dict(type=type(exc).__name__, message=str(exc))
                error = None if self._optional_error(exc) else exc
        trial.update(ended_utc=utc_now(), ended_monotonic_s=self._now())
        self._event('trial_result', **trial)
        self._results.append(trial)
        self._current = None
        self._save_summary()
        if error is not None:
            raise error
        return dict(trial)

    def nonexecuted(self, metadata, reason):
        self._require_open()
        if self.pending:
            raise RuntimeError('Cannot record another event while a trial is pending')
        self._current = self._new_trial(metadata)
        return self.finish('not_executed', reason=reason, measure=False)

    def summary(self):
        result = dict(source=self.source, started_utc=self._started_utc,
                      total_trials=len(self._results), executed=0, execution_unknown=0,
                      nonexecuted=0, detected=0, not_detected=0, unresolved=0,
                      unknown_execution_detected=0, provisional_delivery_rate_pct=None,
                      gsr_pct=None, dr_pct=None, delivered_count=None,
                      min_increase_g=self.min_increase_g,
                      positive_detection=self.positive_detection,
                      threshold_rule=self.threshold_rule,
                      destination_contained_assumption=self.destination_contained_assumption,
                      success_definition='one_or_more_objects_delivered',
                      measurement='provisional_weight_increase')
        for trial in self._results:
            if trial['execution'] == 'not_executed':
                result['nonexecuted'] += 1
            elif trial['execution'] == 'unknown':
                result['execution_unknown'] += 1
                if trial['delivery_detected'] is True:
                    result['unknown_execution_detected'] += 1
            else:
                result['executed'] += 1
                key = ('detected' if trial['delivery_detected'] is True else
                       'not_detected' if trial['delivery_detected'] is False else 'unresolved')
                result[key] += 1
        if result['executed'] and not result['execution_unknown'] and not result['unresolved']:
            result['provisional_delivery_rate_pct'] = 100. * result['detected'] / result['executed']
        return result

    def _save_summary(self):
        temporary = self.outdir / 'delivery_summary.json.tmp'
        temporary.write_text(json.dumps(self.summary(), ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                             encoding='utf-8')
        temporary.replace(self.outdir / 'delivery_summary.json')

    def summary_text(self):
        summary = self.summary()
        label = '수동 도착 감지' if self.source == 'manual' else '저울 도착 감지'
        rate = summary['provisional_delivery_rate_pct']
        rate_text = f'{rate:.1f}%' if rate is not None else '미확정'
        return (f'{label}: {summary["detected"]}/{summary["executed"]}, 잠정 감지율 {rate_text}; '
                f'판정 미확정 {summary["unresolved"]}, 실행 미확정 {summary["execution_unknown"]}, '
                f'미실행 {summary["nonexecuted"]} (GSR/DR 미검증)')
