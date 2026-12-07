"""Kill only fixture owners; reap their fake camera/model children locally."""
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]


class BlockingCamera:
    def __init__(self, cfg):
        Path(cfg['ready']).write_text(str(os.getpid()))

    def get_frame(self):
        time.sleep(60)  # A blocked SDK read must not outlive the owner either.

    def close(self):
        pass


def _owner(kind, ready):
    if kind == 'camera':
        from efg.camera_process import ProcessCameraStream
        camera = ProcessCameraStream(
            {'camera': {'width': 3, 'height': 2}, 'ready': ready},
            live=False, camera_factory=BlockingCamera)
        camera.start()
    else:
        from efg.detectors.worker import WorkerDetector
        script = Path(ready).with_suffix('.py')
        script.write_text(
            'import os, pathlib, time\n'
            f'pathlib.Path({ready!r}).write_text(str(os.getpid()))\n'
            + ('print("[worker] serving", flush=True)\n' if kind == 'worker_idle' else '')
            + 'time.sleep(60)\n')
        WorkerDetector({'python': sys.executable, 'script': str(script),
                        'startup_timeout_s': 30}, name='fake')
    time.sleep(60)


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux process ownership')
@pytest.mark.parametrize('kind', ['camera', 'worker_loading', 'worker_idle'])
def test_camera_and_model_die_when_their_owner_is_killed(tmp_path, kind):
    # Adopt and reap fixture grandchildren, avoiding orphan zombies even when
    # testing the broken implementation. This affects only this pytest process.
    libc = ctypes.CDLL(None, use_errno=True)
    previous = ctypes.c_int()
    assert libc.prctl(37, ctypes.byref(previous), 0, 0, 0) == 0  # GET_CHILD_SUBREAPER
    assert libc.prctl(36, 1, 0, 0, 0) == 0  # SET_CHILD_SUBREAPER
    ready = tmp_path / 'child.pid'
    owner = None
    try:
        with (tmp_path / 'owner.log').open('w') as log:
            env = dict(os.environ, PYTHONPATH=str(ROOT))
            owner = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), kind, str(ready)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
            deadline = time.monotonic() + 10
            while (not ready.exists() or not ready.read_text()) and time.monotonic() < deadline:
                assert owner.poll() is None, (tmp_path / 'owner.log').read_text()
                time.sleep(.02)
            assert ready.exists(), (tmp_path / 'owner.log').read_text()
            child = int(ready.read_text())
            owner.kill()
            owner.wait(timeout=3)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                pid, status = os.waitpid(child, os.WNOHANG)
                if pid:
                    assert os.WIFSIGNALED(status)
                    assert os.WTERMSIG(status) == signal.SIGKILL
                    break
                time.sleep(.02)
            else:
                pytest.fail(f'{kind} child {child} survived its killed owner')
    finally:
        if owner is not None:
            # The session belongs exclusively to this test, including the
            # multiprocessing resource tracker and any unreaped fake child.
            try:
                os.killpg(owner.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            owner.wait(timeout=3)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                try:
                    pid, _ = os.waitpid(-owner.pid, os.WNOHANG)
                except ChildProcessError:
                    break
                if not pid:
                    time.sleep(.02)
        assert libc.prctl(36, previous.value, 0, 0, 0) == 0


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux process ownership')
def test_launcher_checks_parent_before_executing_worker(tmp_path):
    marker = tmp_path / 'must_not_exist'
    script = tmp_path / 'worker.py'
    script.write_text(f'from pathlib import Path\nPath({str(marker)!r}).touch()\n')
    # Simulate reparenting before registration: the expected owner is no longer
    # the launcher's actual parent. Only this fixture process is terminated.
    result = subprocess.run(
        [sys.executable, str(ROOT / 'efg/process_lifetime.py'),
         str(os.getpid() + 1), str(script)], timeout=5)
    assert result.returncode == -signal.SIGKILL
    assert not marker.exists()


def test_worker_exec_preserves_ignored_sigint_and_normal_shutdown(tmp_path):
    import select
    script = tmp_path / 'worker.py'
    script.write_text('print("ready", flush=True)\ninput()\nprint("done", flush=True)\n')
    child = subprocess.Popen([sys.executable, str(ROOT / 'efg/process_lifetime.py'),
                              str(os.getpid()), str(script)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert select.select([child.stdout], [], [], 3)[0]
        assert child.stdout.readline().strip() == 'ready'
        child.send_signal(signal.SIGINT)
        out, err = child.communicate('\n', timeout=3)
        assert child.returncode == 0, err
        assert out.strip() == 'done'
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=3)


@pytest.mark.parametrize('kind', ['camera', 'worker'])
def test_device_owner_must_be_the_long_lived_main_thread(kind):
    from concurrent.futures import ThreadPoolExecutor
    from efg.camera_process import ProcessCameraStream
    from efg.detectors.worker import WorkerDetector

    camera = ProcessCameraStream({'camera': {'width': 3, 'height': 2}}, live=False)
    try:
        action = camera.start if kind == 'camera' else lambda: WorkerDetector({}, name='fake')
        with ThreadPoolExecutor(max_workers=1) as thread:
            with pytest.raises(RuntimeError, match='main thread'):
                thread.submit(action).result(timeout=3)
        assert not camera._started
    finally:
        camera.stop()


if __name__ == '__main__':
    _owner(sys.argv[1], sys.argv[2])
