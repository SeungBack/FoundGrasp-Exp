"""Registration-free bench CLI, using synthetic raw HID logs only."""
import json

import pytest

from efg.scale import ReplayScale, ScaleLog, StabilityConfig, decode_report
from scripts import check_delivery


def recording(path, values, *, complete=True, stability=None):
    log = ScaleLog(path, source='synthetic_manual_bench', monotonic_s=0., stability=stability)
    for index, value in enumerate(values):
        raw = bytes([3, 4, 2, 0]) + value.to_bytes(2, 'little')
        log.sample(decode_report(raw, monotonic_s=index * .5,
                                 timestamp_utc='2026-11-20T00:00:00+00:00'))
    if complete:
        log.write({'type': 'end', 'reason': 'completed'})
    log.close()
    return path


def args(path, outdir, *extra):
    return ['--min-increase-g', '5', '--replay', str(path), '--outdir', str(outdir), *extra]


def all_records(outdir):
    return [json.loads(line) for path in outdir.glob('*.jsonl')
            for line in path.read_text().splitlines()]


def test_replay_detects_deposit_and_no_change_without_input_or_hardware(tmp_path, monkeypatch, capsys):
    path = recording(tmp_path / 'raw.jsonl', [100] * 3 + [120] * 3 + [120] * 6)
    outdir = tmp_path / 'result'
    monkeypatch.setattr('builtins.input', lambda *_: pytest.fail('Replay must be noninteractive'))
    assert check_delivery.main(args(path, outdir, '--trials', '2')) == 0
    output = capsys.readouterr().out
    assert '도착 감지 · 무게 변화 +20.000 g' in output
    assert '감지되지 않음 · 무게 변화 +0.000 g' in output
    assert 'GSR/DR 미산출' in output
    assert '실제 파지 시점·결과를 복원하지 않습니다' in output
    records = all_records(outdir)
    trials = [r for r in records if 'delivery_detected' in r and 'execution' in r]
    assert [r['delivery_detected'] for r in trials] == [True, False]
    assert all(r.get('gsr_success') is None for r in trials)
    assert (outdir / 'scale_samples.jsonl').is_file()


def test_replay_preserves_recorded_stability_unless_overridden(tmp_path, capsys):
    stability = StabilityConfig(window_s=.5, min_samples=2)
    path = recording(tmp_path / 'raw.jsonl', [100, 100, 120, 120], stability=stability)
    assert check_delivery.main(args(path, tmp_path / 'recorded')) == 0
    assert '도착 감지 · 무게 변화 +20.000 g' in capsys.readouterr().out
    assert check_delivery.main(args(path, tmp_path / 'override', '--min-samples', '3')) == 1


def test_replay_rejects_interrupted_log_before_creating_results(tmp_path, capsys):
    path = recording(tmp_path / 'raw.jsonl', [100] * 3 + [120] * 3, complete=False)
    outdir = tmp_path / 'result'
    assert check_delivery.main(args(path, outdir)) == 1
    assert '중단된 원시 로그' in capsys.readouterr().err
    assert not outdir.exists()


def test_replay_exhaustion_is_error_not_no_delivery(tmp_path, capsys):
    path = recording(tmp_path / 'raw.jsonl', [100] * 3)
    outdir = tmp_path / 'result'
    assert check_delivery.main(args(path, outdir)) == 1
    output = capsys.readouterr()
    assert '감지되지 않음 ·' not in output.out
    records = all_records(outdir)
    trials = [r for r in records if 'delivery_detected' in r and 'execution' in r]
    assert trials and trials[-1]['delivery_detected'] is None


def test_ambiguous_measurement_stops_before_next_trial(tmp_path, capsys):
    path = recording(tmp_path / 'raw.jsonl', [100] * 3 + [106] * 3 + [106] * 6)
    outdir = tmp_path / 'result'
    assert check_delivery.main(args(path, outdir, '--trials', '2')) == 1
    output = capsys.readouterr()
    assert '판정 보류' in output.out
    trials = [r for r in all_records(outdir) if r.get('type') == 'trial_result']
    assert len(trials) == 1
    assert trials[0]['reason'] == 'threshold_ambiguous'


def test_direct_one_gram_threshold_continues_after_no_change_then_detects_boundary(tmp_path, capsys):
    path = recording(tmp_path / 'raw.jsonl', [100] * 9 + [101])
    outdir = tmp_path / 'direct'
    assert check_delivery.main([
        '--min-increase-g', '1', '--threshold-rule', 'direct',
        '--positive-detection', 'first_increase', '--trials', '2',
        '--replay', str(path), '--outdir', str(outdir),
    ]) == 0
    trials = [r for r in all_records(outdir) if r.get('type') == 'trial_result']
    assert [r['delivery_detected'] for r in trials] == [False, True]
    assert [r['delta_g'] for r in trials] == [0., 1.]
    assert trials[1]['post']['samples'] == 1
    assert all(r['threshold_rule'] == 'direct' for r in trials)
    assert all(r['metadata']['threshold_rule'] == 'direct' for r in trials)
    summary = json.loads((outdir / 'delivery_summary.json').read_text())
    assert summary['provisional_delivery_rate_pct'] == 50.
    assert summary['unresolved'] == 0
    assert '임계값 비교: direct · 1 g' in capsys.readouterr().out


@pytest.mark.parametrize('flags', [[], ['--min-increase-g', '0'], ['--min-increase-g', 'nan'],
                                   ['--min-increase-g', '5', '--trials', '0'],
                                   ['--min-increase-g', '5', '--min-samples', '1'],
                                   ['--min-increase-g', '5', '--positive-detection', 'unknown']])
def test_invalid_settings_rejected_before_pilot(flags, monkeypatch):
    monkeypatch.setattr(check_delivery, 'DeliveryPilot', lambda *_a, **_k: pytest.fail('Unexpected pilot'))
    with pytest.raises(SystemExit) as exc:
        check_delivery.main(flags)
    assert exc.value.code == 2


def test_cancel_after_baseline_does_not_acknowledge_execution(tmp_path, monkeypatch, capsys):
    path = recording(tmp_path / 'raw.jsonl', [100] * 3)
    real_pilot = check_delivery.DeliveryPilot
    monkeypatch.setattr(check_delivery, 'DeliveryPilot',
                        lambda settings, outdir, **kwargs:
                        real_pilot(settings, outdir, source=kwargs['source'], reader=ReplayScale(path)))
    replies = iter(['', 'q'])
    monkeypatch.setattr('builtins.input', lambda *_: next(replies))
    outdir = tmp_path / 'result'
    assert check_delivery.main(['--min-increase-g', '5', '--outdir', str(outdir)]) == 0
    trials = [r for r in all_records(outdir) if 'delivery_detected' in r and 'execution' in r]
    assert len(trials) == 1
    assert trials[0]['execution'] == 'not_executed'
    assert trials[0]['delivery_detected'] is None
    assert '도착 감지 · 무게 변화' not in capsys.readouterr().out


def test_first_increase_mode_detects_single_positive_report_without_stable_post(
        tmp_path, monkeypatch, capsys):
    path = recording(tmp_path / 'single_positive.jsonl', [100, 100, 100, 120])
    outdir = tmp_path / 'first'
    settings_seen = []
    real_pilot = check_delivery.DeliveryPilot

    def pilot(settings, *args, **kwargs):
        settings_seen.append(settings.copy())
        return real_pilot(settings, *args, **kwargs)

    monkeypatch.setattr(check_delivery, 'DeliveryPilot', pilot)
    monkeypatch.setattr('builtins.input', lambda *_: pytest.fail('Replay must be noninteractive'))
    assert check_delivery.main(args(path, outdir, '--positive-detection', 'first_increase')) == 0
    assert settings_seen[0]['positive_detection'] == 'first_increase'
    output = capsys.readouterr().out
    assert '양성 판정 모드: first_increase' in output
    assert '첫 임계값 이상 증가 보고 대기 중' in output
    assert '도착 후 안정 무게 측정 중' not in output
    assert '실제 파지 시점·결과를 복원하지 않습니다' in output
    assert '도착 감지 · 무게 변화 +20.000 g' in output
    records = all_records(outdir)
    trial = next(r for r in records if r.get('type') == 'trial_result')
    assert trial['delivery_detected'] is True
    assert trial['metadata']['positive_detection'] == 'first_increase'
    assert trial['gsr_verified'] is None
    assert trial['post']['samples'] == 1
    assert len([r for r in records if r.get('type') == 'sample' and r.get('phase') == 'post']) == 1


def test_default_stable_mode_does_not_accept_single_positive_report(tmp_path, monkeypatch, capsys):
    path = recording(tmp_path / 'single_positive.jsonl', [100, 100, 100, 120])
    outdir = tmp_path / 'stable'
    real_pilot = check_delivery.DeliveryPilot
    settings_seen = []

    def pilot(settings, *args, **kwargs):
        settings_seen.append(settings.copy())
        return real_pilot(settings, *args, **kwargs)

    monkeypatch.setattr(check_delivery, 'DeliveryPilot', pilot)
    assert check_delivery.main(args(path, outdir)) == 1
    assert settings_seen[0]['positive_detection'] == 'stable'
    assert '도착 후 안정 무게 측정 중' in capsys.readouterr().out
    trial = next(r for r in all_records(outdir) if r.get('type') == 'trial_result')
    assert trial['delivery_detected'] is None
