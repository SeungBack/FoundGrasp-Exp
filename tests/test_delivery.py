"""Arrival decisions and execution accounting without robot or scale hardware."""
import json

import pytest

from efg.delivery import DeliveryPilot
from efg.scale import (ReplayScale, ScaleDisconnected, ScaleError, ScaleTimeout,
                       StabilityTracker, decode_report)


class FakeReader:
    def __init__(self, phases):
        self.phases = iter(phases)
        self.clock = 0.
        self.is_open = False
        self.reads = 0

    def open(self):
        self.is_open = True
        return self

    def close(self):
        self.is_open = False

    def now(self):
        return self.clock

    def read_stable(self, timeout_s, *, config, on_sample):
        self.reads += 1
        phase = next(self.phases)
        if isinstance(phase, BaseException):
            raise phase
        tracker = StabilityTracker(config)
        for raw in phase:
            self.clock += 1.
            sample = decode_report(raw, monotonic_s=self.clock)
            on_sample(sample)
            stable = tracker.add(sample)
            if stable is not None:
                return stable
        raise ScaleTimeout('Synthetic phase did not settle')


def report(value, *, unit=2, exponent=0, status=None):
    status = status if status is not None else (2 if value == 0 else 4)
    return bytes([3, status, unit, exponent & 255]) + value.to_bytes(2, 'little')


def stable(value, **kwargs):
    return [report(value, **kwargs)] * 3


def pilot(tmp_path, phases, **settings):
    return DeliveryPilot(dict({'min_increase_g': 5.}, **settings), tmp_path,
                         reader=FakeReader(phases))


def execute(instance):
    instance.close_event('requested')
    instance.close_event('acknowledged', True)


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize('threshold', [None, 0, -1, True, '5', float('nan'), float('inf')])
def test_threshold_is_required_and_validated_before_hardware(tmp_path, threshold):
    reader = FakeReader([])
    with pytest.raises(ValueError, match='min_increase_g'):
        DeliveryPilot({'min_increase_g': threshold}, tmp_path, reader=reader)
    assert not reader.is_open
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('settings', [dict(positive_detection='instant'),
                                     dict(positive_detection=None),
                                     dict(positive_detection=True),
                                     dict(threshold_rule='instant'),
                                     dict(threshold_rule=None),
                                     dict(threshold_rule=True),
                                     dict(overlap_measurements=1),
                                     dict(overlap_measurements='true')])
def test_detection_mode_and_overlap_are_validated_before_hardware(tmp_path, settings):
    reader = FakeReader([])
    with pytest.raises(ValueError):
        DeliveryPilot(dict(min_increase_g=5, **settings), tmp_path, reader=reader)
    assert not reader.is_open
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('status', [3, 4])
def test_first_increase_accepts_one_valid_positive_without_claiming_stability(tmp_path, status):
    with pilot(tmp_path, [stable(100), [report(120, status=status)]],
               positive_detection='first_increase') as p:
        baseline = p.begin()
        assert baseline['method'] == 'stable' and baseline['samples'] == 3
        execute(p)
        result = p.finish('success')
        assert result['delivery_detected'] is True
        assert result['delta_range_g'] == [18., 22.]
        assert result['positive_detection'] == 'first_increase'
        assert result['post']['method'] == 'first_increase'
        assert result['post']['samples'] == 1
        assert result['post']['window_s'] == 0
        assert result['post']['stability_confirmed'] is False
        assert p.reader.clock == 4.
        assert p.summary()['detected'] == 1
        assert p.summary()['provisional_delivery_rate_pct'] == 100
    raw = records(tmp_path / 'scale_samples.jsonl')
    assert not [row for row in raw if row['type'] == 'error']
    assert [row['phase'] for row in raw if row['type'] == 'sample'] == ['baseline'] * 3 + ['post']
    session = records(tmp_path / 'delivery_events.jsonl')[0]
    assert session['positive_detection'] == 'first_increase'
    assert session['destination_contained_assumption'] is True
    saved = json.loads((tmp_path / 'delivery_summary.json').read_text())
    assert saved['destination_contained_assumption'] is True


def test_first_increase_does_not_treat_first_unchanged_report_as_failure(tmp_path):
    post = [report(100), report(100), report(120, status=3)]
    with pilot(tmp_path, [stable(100), post], positive_detection='first_increase') as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delivery_detected'] is True
        assert result['post']['method'] == 'first_increase'
        assert p.reader.clock == 6.


@pytest.mark.parametrize('post,expected,reason', [(100, False, 'below_detection_threshold'),
                                               (106, None, 'threshold_ambiguous'),
                                               (90, None, 'negative_weight_change')])
def test_first_increase_uses_normal_stable_fallback_when_not_positive(tmp_path, post, expected, reason):
    with pilot(tmp_path, [stable(100), stable(post)], positive_detection='first_increase') as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delivery_detected'] is expected
        assert result['reason'] == reason
        assert result['post']['method'] == 'stable'
        assert result['post']['samples'] == 3
        assert result['post']['stability_confirmed'] is True


@pytest.mark.parametrize('invalid', [report(0, unit=0), report(120, status=6),
                                    report(120, status=5)])
def test_first_increase_ignores_invalid_reports(tmp_path, invalid):
    with pilot(tmp_path, [stable(100), [invalid] + stable(100)],
               positive_detection='first_increase') as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delivery_detected'] is False
        assert result['post']['method'] == 'stable'
        assert p.reader.clock == 7.


@pytest.mark.parametrize('post', [stable(4, unit=11), stable(1200, exponent=-1)])
def test_first_increase_cannot_bypass_unit_and_resolution_checks(tmp_path, post):
    with pilot(tmp_path, [stable(100), post], positive_detection='first_increase') as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delivery_detected'] is None
        assert result['reason'] == 'unit_or_resolution_changed'
        assert result['post']['method'] == 'stable'


def test_first_increase_respects_baseline_spread_and_ounce_quantization(tmp_path):
    with pilot(tmp_path / 'spread', [[report(x) for x in (100, 101, 102)], stable(107)],
               positive_detection='first_increase') as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delivery_detected'] is None
        assert result['post']['method'] == 'stable'
    with pilot(tmp_path / 'ounces', [stable(32, unit=11, exponent=-1),
                                    stable(34, unit=11, exponent=-1)],
               positive_detection='first_increase') as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delivery_detected'] is None
        assert result['post']['method'] == 'stable'


def test_first_increase_intentionally_accepts_transient_positive_under_containment_assumption(tmp_path):
    with pilot(tmp_path, [stable(100), [report(120, status=3)] + stable(100)],
               positive_detection='first_increase') as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delivery_detected'] is True
        assert result['post']['weight_g'] == 120
        assert p.reader.clock == 4.


def test_first_increase_insufficient_ambiguous_samples_timeout_unresolved(tmp_path):
    with pilot(tmp_path, [stable(100), [report(106, status=3)]],
               positive_detection='first_increase') as p:
        p.begin()
        execute(p)
        with pytest.raises(ScaleTimeout):
            p.finish('success')
        assert p.summary()['unresolved'] == 1
        assert p.summary()['not_detected'] == 0
        assert p.summary()['provisional_delivery_rate_pct'] is None


def test_first_increase_checks_interruption_before_accepting_positive(tmp_path):
    calls = []
    def stop_after_report():
        calls.append(1)
        if len(calls) == 2:
            raise ScaleError('user stop')
    with pilot(tmp_path, [stable(100), [report(120, status=3)]],
               positive_detection='first_increase') as p:
        p.begin()
        execute(p)
        with pytest.raises(ScaleError, match='user stop'):
            p.finish('success', check=stop_after_report)
        assert p.summary()['unresolved'] == 1
    raw = records(tmp_path / 'scale_samples.jsonl')
    errors = [row for row in raw if row['type'] == 'error']
    assert len(errors) == 1 and errors[0]['message'] == 'user stop'


@pytest.mark.parametrize('positive_detection', ['stable', 'first_increase'])
@pytest.mark.parametrize('unit,exponent,before,after,threshold,expected', [
    (2, 0, 100, 101, 1., True),  # The configured threshold is inclusive.
    (2, -1, 1000, 1005, 1., False),  # A positive change below 1 g is a failure.
    (2, 0, 100, 100, 1., False),
    (2, 0, 100, 99, 1., False),
    (11, -1, 32, 33, 1., True),  # One 0.1 oz display step is about 2.835 g.
    (11, -1, 32, 32, 1., False),
    (11, -1, 32, 34, 5., True),  # Previously ambiguous 5.670 g increase.
])
def test_direct_threshold_uses_measured_change_and_records_decision_rule(
        tmp_path, positive_detection, unit, exponent, before, after, threshold, expected):
    phases = [stable(before, unit=unit, exponent=exponent),
              stable(after, unit=unit, exponent=exponent)]
    with pilot(tmp_path, phases, min_increase_g=threshold, threshold_rule='direct',
               positive_detection=positive_detection) as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delivery_detected'] is expected
        assert result['reason'] == ('increase_detected' if expected else 'below_detection_threshold')
        assert result['threshold_rule'] == 'direct'
        assert result['delta_range_g'][0] < threshold <= result['delta_range_g'][1]
        early = positive_detection == 'first_increase' and expected
        assert result['post']['method'] == ('first_increase' if early else 'stable')
        assert result['post']['samples'] == (1 if early else 3)
        assert p.summary()['unresolved'] == 0
        assert p.summary()['provisional_delivery_rate_pct'] == (100 if expected else 0)
    events = records(tmp_path / 'delivery_events.jsonl')
    assert events[0]['threshold_rule'] == 'direct'
    assert next(r for r in events if r['type'] == 'trial_result')['threshold_rule'] == 'direct'
    summary = json.loads((tmp_path / 'delivery_summary.json').read_text())
    assert summary['threshold_rule'] == 'direct'


@pytest.mark.parametrize('post', [stable(4, unit=11), stable(1200, exponent=-1)])
def test_direct_threshold_does_not_accept_incompatible_measurements(tmp_path, post):
    with pilot(tmp_path, [stable(100), post], min_increase_g=1.,
               threshold_rule='direct', positive_detection='first_increase') as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delivery_detected'] is None
        assert result['reason'] == 'unit_or_resolution_changed'
        assert p.summary()['unresolved'] == 1
        assert p.summary()['not_detected'] == 0


@pytest.mark.parametrize('post,error_type', [
    (ScaleTimeout('no usable post-transfer report'), ScaleTimeout),
    (ScaleDisconnected('device disconnected'), ScaleDisconnected),
    ([report(120, unit=0)] * 3, ScaleTimeout),
])
def test_direct_threshold_keeps_measurement_errors_unresolved(tmp_path, post, error_type):
    with pilot(tmp_path, [stable(100), post], min_increase_g=1.,
               threshold_rule='direct', positive_detection='first_increase') as p:
        p.begin()
        execute(p)
        with pytest.raises(error_type):
            p.finish('success')
        assert p.summary()['unresolved'] == 1
        assert p.summary()['not_detected'] == 0
        assert p.summary()['provisional_delivery_rate_pct'] is None


def test_arrival_counts_once_without_inventing_an_object_count(tmp_path):
    with pilot(tmp_path, [stable(100), stable(180)]) as p:
        p.begin({'cycle': 4, 'pose': [1., 2., 3.]})
        execute(p)
        result = p.finish('success')
        assert result['execution'] == 'executed'
        assert result['delivery_detected'] is True
        assert result['delta_g'] == 80
        assert result['delta_range_g'] == [78., 82.]
        assert result['baseline']['encoded_quantum_g'] == 1.
        assert result['baseline']['resolution_g'] == 2.
        assert result['delivered_count'] is None
        assert result['gsr_verified'] is None
        assert p.summary()['provisional_delivery_rate_pct'] == 100
        assert p.summary()['gsr_pct'] is p.summary()['dr_pct'] is None
    saved = json.loads((tmp_path / 'delivery_summary.json').read_text())
    assert saved['executed'] == saved['detected'] == 1
    assert saved['success_definition'] == 'one_or_more_objects_delivered'
    samples = [r for r in records(tmp_path / 'scale_samples.jsonl') if r['type'] == 'sample']
    assert [r['phase'] for r in samples] == ['baseline'] * 3 + ['post'] * 3
    assert all(r['trial_id'] == 1 for r in samples)
    with ReplayScale(tmp_path / 'scale_samples.jsonl') as replay:
        assert replay.complete
        assert replay.read_stable().weight_g == 100
        assert replay.read_stable().weight_g == 180


@pytest.mark.parametrize('post,expected,reason', [(100, False, 'below_detection_threshold'),
                                               (104, None, 'threshold_ambiguous'),
                                               (105, None, 'threshold_ambiguous'),
                                               (106, None, 'threshold_ambiguous'),
                                               (107, True, 'increase_detected'),
                                               (90, None, 'negative_weight_change')])
def test_threshold_band_and_negative_change(tmp_path, post, expected, reason):
    with pilot(tmp_path, [stable(100), stable(post)]) as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delivery_detected'] is expected
        assert result['reason'] == reason
        if expected is None:
            assert p.summary()['unresolved'] == 1
            assert p.summary()['provisional_delivery_rate_pct'] is None
        elif expected is False:
            assert p.summary()['not_detected'] == 1
            assert p.summary()['provisional_delivery_rate_pct'] == 0


def test_observed_spread_is_included_in_decision_band(tmp_path):
    with pilot(tmp_path, [[report(x) for x in [100, 101, 102]], stable(107)]) as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delta_g'] == 6
        assert result['delta_range_g'] == [3, 9]
        assert result['delivery_detected'] is None


def test_ounce_quantization_prevents_overconfident_near_threshold_decision(tmp_path):
    with pilot(tmp_path, [stable(32, unit=11, exponent=-1), stable(34, unit=11, exponent=-1)]) as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delta_g'] == pytest.approx(5.669904625)
        assert result['delta_range_g'] == pytest.approx([2.8349523125, 8.5048569375])
        assert result['delivery_detected'] is None


@pytest.mark.parametrize('post', [stable(4, unit=11, exponent=0), stable(1100, exponent=-1)])
def test_unit_or_resolution_change_requires_review(tmp_path, post):
    with pilot(tmp_path, [stable(100), post]) as p:
        p.begin()
        execute(p)
        result = p.finish('success')
        assert result['delivery_detected'] is None
        assert result['reason'] == 'unit_or_resolution_changed'


def test_earlier_unit_unavailable_does_not_poison_accepted_window(tmp_path):
    transient = report(0, unit=0)
    with pilot(tmp_path, [[transient] + stable(100), [transient] + stable(120)]) as p:
        p.begin()
        execute(p)
        assert p.finish('success')['delivery_detected'] is True
    samples = [r for r in records(tmp_path / 'scale_samples.jsonl') if r['type'] == 'sample']
    assert len(samples) == 8
    assert samples[0]['invalid_reason'] == 'unit_unavailable'


def test_transient_resolution_change_waits_for_a_consistent_window(tmp_path):
    baseline = [report(100)] + stable(1000, exponent=-1)
    post = [report(120)] + stable(1200, exponent=-1)
    with pilot(tmp_path, [baseline, post]) as p:
        before = p.begin()
        execute(p)
        result = p.finish('success')
        assert before['samples'] == result['post']['samples'] == 3
        assert before['exponent'] == result['post']['exponent'] == -1
        assert result['delivery_detected'] is True
        assert result['delta_g'] == 20
    samples = [r for r in records(tmp_path / 'scale_samples.jsonl') if r['type'] == 'sample']
    assert len(samples) == 8  # Discarded-window reports remain in the raw evidence.


def test_retransmissions_are_one_attempt_and_acknowledgement_never_demotes(tmp_path):
    with pilot(tmp_path, [stable(100), stable(120)]) as p:
        p.begin()
        p.close_event('requested')
        p.close_event('acknowledged', False)
        execute(p)
        p.close_event('requested')
        p.close_event('acknowledged', False)
        result = p.finish('success')
        assert result['close_requests'] == 3
        assert result['acknowledgements'] == [False, True, False]
        assert result['execution'] == 'executed'
        assert p.summary()['executed'] == 1


@pytest.mark.parametrize('ack', [None, False])
def test_missing_ack_is_unknown_even_when_weight_increases(tmp_path, ack):
    with pilot(tmp_path, [stable(100), stable(120)]) as p:
        p.begin()
        p.close_event('requested')
        if ack is not None:
            p.close_event('acknowledged', ack)
        result = p.finish('abort')
        assert result['execution'] == 'unknown'
        assert result['delivery_detected'] is True
        summary = p.summary()
        assert summary['executed'] == 0
        assert summary['execution_unknown'] == summary['unknown_execution_detected'] == 1
        assert summary['provisional_delivery_rate_pct'] is None


def test_planning_and_candidate_failures_are_not_execution_denominators(tmp_path):
    with pilot(tmp_path, [stable(100)]) as p:
        p.nonexecuted({'cycle': 1}, 'no_candidates')
        p.begin({'cycle': 2})
        result = p.finish('replan', reason='planner_rejected')
        assert result['execution'] == 'not_executed'
        assert p.reader.reads == 1
        assert p.summary()['nonexecuted'] == 2
        assert p.summary()['executed'] == 0


def test_baseline_error_is_saved_and_does_not_count_as_execution(tmp_path):
    with pilot(tmp_path, [ScaleTimeout('baseline timeout')]) as p:
        with pytest.raises(ScaleTimeout):
            p.begin()
        assert not p.pending
        assert p.summary()['nonexecuted'] == 1
    result = [r for r in records(tmp_path / 'delivery_events.jsonl') if r['type'] == 'trial_result'][0]
    assert result['reason'] == 'baseline_error'
    assert result['error']['type'] == 'ScaleTimeout'


def test_post_error_is_saved_as_unresolved_then_propagated(tmp_path):
    with pilot(tmp_path, [stable(100), ScaleDisconnected('unplugged')]) as p:
        p.begin()
        execute(p)
        with pytest.raises(ScaleDisconnected):
            p.finish('success')
        assert not p.pending
        assert p.summary()['executed'] == p.summary()['unresolved'] == 1
        assert p.summary()['not_detected'] == 0
        assert p.summary()['provisional_delivery_rate_pct'] is None
    result = [r for r in records(tmp_path / 'delivery_events.jsonl') if r['type'] == 'trial_result'][0]
    assert result['reason'] == 'post_measurement_error'
    assert result['delivery_detected'] is None


def test_interruption_preserves_attempt_without_additional_measurements(tmp_path):
    p = pilot(tmp_path, [stable(100)])
    with pytest.raises(KeyboardInterrupt):
        with p:
            p.begin()
            execute(p)
            raise KeyboardInterrupt()
    assert p.reader.reads == 1
    assert not p.reader.is_open
    assert p.summary()['executed'] == p.summary()['unresolved'] == 1
    result = [r for r in records(tmp_path / 'delivery_events.jsonl') if r['type'] == 'trial_result'][0]
    assert result['control_outcome'] == 'interrupted'
    assert result['reason'] == 'KeyboardInterrupt'


def test_robot_check_stops_measurement_and_preserves_raw_sample(tmp_path):
    calls = []

    def check():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('robot stopped')

    with pilot(tmp_path, [stable(100)]) as p:
        with pytest.raises(RuntimeError, match='robot stopped'):
            p.begin(check=check)
        assert not p.pending
    raw = records(tmp_path / 'scale_samples.jsonl')
    assert len([r for r in raw if r['type'] == 'sample']) == 1
    assert [r for r in raw if r['type'] == 'error'][0]['message'] == 'robot stopped'


def test_manual_steps_are_never_claimed_as_robot_gsr(tmp_path):
    with DeliveryPilot({'min_increase_g': 5}, tmp_path, source='manual',
                       reader=FakeReader([stable(100), stable(120)])) as p:
        p.begin()
        execute(p)
        p.finish('manual_transfer')
        assert p.summary()['source'] == 'manual'
        assert p.summary()['gsr_pct'] is p.summary()['dr_pct'] is None
        assert '수동 도착 감지' in p.summary_text()
    assert records(tmp_path / 'delivery_events.jsonl')[0]['execution_definition'] == 'operator_confirmed_manual_step'


def test_cannot_overwrite_existing_evidence(tmp_path):
    (tmp_path / 'delivery_summary.json').write_text('existing evidence')
    p = pilot(tmp_path, [])
    with pytest.raises(FileExistsError):
        with p:
            pass
    assert not p.reader.is_open
    assert (tmp_path / 'delivery_summary.json').read_text() == 'existing evidence'


def test_acknowledgement_requires_a_command(tmp_path):
    with pilot(tmp_path, [stable(100)]) as p:
        p.begin()
        with pytest.raises(RuntimeError, match='matching close request'):
            p.close_event('acknowledged', True)
        with pytest.raises(ValueError, match='boolean'):
            p.close_event('acknowledged', 1)


def test_unfinished_no_command_trial_is_preserved_as_nonexecuted(tmp_path):
    with pilot(tmp_path, [stable(100)]) as p:
        p.begin()
    assert p.summary()['nonexecuted'] == 1
    assert p.reader.reads == 1
