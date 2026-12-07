"""CLI routing and shared run limits without importing device adapters."""
import json
import sys
from types import SimpleNamespace

import pytest

import run as cli


@pytest.mark.parametrize('options', [[], ['--confirm'], ['--dry-run']])
def test_cli_applies_overrides_limits_and_records_without_devices(tmp_path, monkeypatch, options):
    calls = []

    def fake_demo(cfg, *, auto, dry_run, controller):
        calls.append((auto, dry_run))
        assert cfg['detector']['name'] == 'anygrasp'
        assert cfg['output']['verbose'] is True
        assert cfg['scale_pilot']['required'] is False
        while not controller.should_stop:
            controller.begin()
            if dry_run:
                controller.complete('inference', 'preview_complete')
            else:
                # An optional missing scale must not prevent the next attempt.
                controller.complete('unresolved', 'no_scale', executed=True,
                                    observation_only=True)

    monkeypatch.setitem(sys.modules, 'efg.demo', SimpleNamespace(run=fake_demo))
    result = cli.main([
        '--set', f'output.dir={tmp_path}', '--set', '_console.limits.max_attempts=2',
        '--grasp-detector', 'anygrasp', '--verbose', *options,
    ])
    assert result == 0
    assert calls == [('--confirm' not in options, '--dry-run' in options)]
    run_dir, = (tmp_path / 'runs').iterdir()
    cfg = json.loads((run_dir / 'config.json').read_text())
    assert cfg['_console']['limits']['max_attempts'] == 2
    assert cfg['detector']['name'] == 'anygrasp'
    assert cfg['output']['verbose'] is True
    events = [json.loads(line) for line in (run_dir / 'runner_events.jsonl').read_text().splitlines()]
    trials = {e['data']['id'] for e in events if e['type'] == 'trial'}
    assert len(trials) == (1 if '--dry-run' in options else 2)
    assert events[-1]['type'] == 'finished'
    assert events[-1]['data']['fault'] is None
    assert events[-1]['data']['reason'] == (
        'inference_complete' if '--dry-run' in options else 'max_attempts')


def test_cli_startup_failure_has_nonzero_status_and_durable_error(tmp_path, monkeypatch, capsys):
    from efg.robot_status import RobotSetupError

    def fail(*args, **kwargs):
        raise RobotSetupError('test startup fault')

    monkeypatch.setitem(sys.modules, 'efg.demo', SimpleNamespace(run=fail))
    assert cli.main(['--set', f'output.dir={tmp_path}']) == 1
    assert 'test startup fault' in capsys.readouterr().err
    run_dir, = (tmp_path / 'runs').iterdir()
    events = [json.loads(line) for line in (run_dir / 'runner_events.jsonl').read_text().splitlines()]
    assert events[-1]['type'] == 'finished'
    assert events[-1]['data']['fault']['code'] == 'RobotSetupError'


def test_recovery_does_not_start_a_grasp_run(tmp_path, monkeypatch):
    recovered = []
    monkeypatch.setitem(sys.modules, 'efg.robot_recovery',
                        SimpleNamespace(recover_c31=lambda cfg: recovered.append(cfg)))
    monkeypatch.setitem(sys.modules, 'efg.demo',
                        SimpleNamespace(run=lambda *a, **kw: pytest.fail('unexpected grasp run')))
    assert cli.main(['--recover-c31', '--set', f'output.dir={tmp_path}']) == 0
    assert len(recovered) == 1
    assert not (tmp_path / 'runs').exists()


@pytest.mark.parametrize('simulate', [False, True])
def test_gui_loads_shared_config_without_launching_equipment(tmp_path, monkeypatch, simulate):
    from efg import experiment_console

    monkeypatch.setitem(sys.modules, 'efg.demo', None)
    monkeypatch.setitem(sys.modules, 'efg.experiment_runner', None)
    monkeypatch.setattr(experiment_console.subprocess, 'Popen',
                        lambda *a, **kw: pytest.fail('GUI startup launched equipment'))
    captured = {}

    class Server:
        server_port = 8766

        def serve_forever(self, **kwargs):
            raise KeyboardInterrupt

        def server_close(self):
            captured['server_closed'] = True

    def make_server(service, *, port):
        captured['service'] = service
        assert port == 8766
        assert service.config['detector']['name'] == 'anygrasp'
        assert service.config['scale_pilot']['required'] is False
        assert service.backend == ('simulated' if simulate else 'hardware')
        assert not service.runs
        return Server()

    monkeypatch.setattr(experiment_console, 'make_server', make_server)
    assert cli.main([
        '--gui', '--grasp-detector', 'anygrasp', '--output-dir', str(tmp_path),
        *(['--simulate'] if simulate else []),
    ]) == 0
    assert captured['server_closed'] is True
    assert captured['service']._closed is True
    assert not (tmp_path / 'runs').exists()
