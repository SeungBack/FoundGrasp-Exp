"""Real worker threads with controlled operations; no device or robot I/O."""
import threading
from types import SimpleNamespace

import pytest

from efg.delivery_async import ScaleMeasurementWorker
from efg import delivery_async
from efg.scale import ScaleError, ScaleTimeout


class Operation:
    def __init__(self, result=None, error=None, released=False):
        self.result = result
        self.error = error
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.thread_id = None
        self.check_thread_ids = []
        if released:
            self.release.set()

    def run(self, check):
        self.thread_id = threading.get_ident()
        self.started.set()
        try:
            while True:
                self.check_thread_ids.append(threading.get_ident())
                check()
                if self.release.wait(.005):
                    break
            check()
            if self.error is not None:
                raise self.error
            return self.result
        finally:
            self.finished.set()


@pytest.fixture
def setup_worker():
    workers = []

    def make(*operations):
        pending = iter(operations)
        calls = []

        def begin(metadata, *, check):
            calls.append(('begin', metadata))
            return next(pending).run(check)

        def finish(outcome, reason, *, check):
            calls.append(('finish', outcome, reason))
            return next(pending).run(check)

        pilot = SimpleNamespace(begin=begin, finish=finish)
        worker = ScaleMeasurementWorker(pilot)
        workers.append(worker)
        return worker, calls

    yield make
    for worker in workers:
        worker.close()
        if worker.pending:
            try:
                worker.wait()
            except BaseException:
                pass  # Each test asserts the expected error; always join on failure too.


def test_begin_and_finish_share_one_worker_and_cannot_overlap(setup_worker):
    baseline = Operation(result={'weight_g': 100.})
    post = Operation(result={'delta_g': 20.}, released=True)
    worker, calls = setup_worker(baseline, post)
    worker.submit_begin({'cycle': 1})
    assert baseline.started.wait(1.)
    assert worker.pending
    with pytest.raises(RuntimeError, match='pending'):
        worker.submit_finish('success')
    baseline.release.set()
    assert worker.wait() == {'weight_g': 100.}
    assert not worker.pending
    worker.submit_finish('success', 'control completed')
    assert worker.wait() == {'delta_g': 20.}
    assert calls == [('begin', {'cycle': 1}), ('finish', 'success', 'control completed')]
    assert baseline.thread_id == post.thread_id != threading.get_ident()


def test_wait_runs_caller_checks_on_main_thread_while_worker_reads(setup_worker):
    operation = Operation(result='baseline')
    worker, _ = setup_worker(operation)
    worker.submit_begin({})
    assert operation.started.wait(1.)
    check_threads = []

    def check():
        check_threads.append(threading.get_ident())
        if len(check_threads) == 3:
            operation.release.set()

    assert worker.wait(check=check) == 'baseline'
    assert len(check_threads) >= 3
    assert set(check_threads) == {threading.get_ident()}
    assert set(operation.check_thread_ids) == {operation.thread_id}


@pytest.mark.parametrize('phase', ['begin', 'finish'])
def test_measurement_error_is_reraised_and_consumed(setup_worker, phase):
    operation = Operation(error=ScaleTimeout('no stable weight'), released=True)
    worker, calls = setup_worker(operation)
    if phase == 'begin':
        worker.submit_begin({})
    else:
        worker.submit_finish('success')
    with pytest.raises(ScaleTimeout, match='no stable weight'):
        worker.wait()
    assert calls[0][0] == phase
    assert not worker.pending


def test_close_joins_without_consuming_or_swallowing_result_error(setup_worker):
    operation = Operation(error=ScaleError('disconnected'), released=True)
    worker, _ = setup_worker(operation)
    worker.submit_finish('success')
    assert operation.finished.wait(1.)
    worker.close()
    assert worker.pending
    with pytest.raises(ScaleError, match='disconnected'):
        worker.poll_error()
    assert worker.pending
    with pytest.raises(ScaleError, match='disconnected'):
        worker.wait()
    assert not worker.pending
    worker.close()  # Idempotent teardown.


def test_completed_success_remains_pending_until_consumed(setup_worker):
    operation = Operation(result='post', released=True)
    worker, _ = setup_worker(operation)
    worker.submit_finish('success')
    assert operation.finished.wait(1.)
    worker.close()
    assert worker.pending
    worker.poll_error()
    assert worker.pending
    assert worker.wait() == 'post'
    assert not worker.pending


def test_cancel_stops_running_measurement_and_disallows_restart(setup_worker):
    operation = Operation()
    worker, _ = setup_worker(operation)
    worker.submit_begin({})
    assert operation.started.wait(1.)
    worker.cancel()
    with pytest.raises(ScaleError, match='취소'):
        worker.wait()
    assert operation.finished.is_set()
    assert not worker.pending
    with pytest.raises(ScaleError, match='취소'):
        worker.submit_begin({})


def test_caller_check_error_leaves_work_pending_for_cancellation(setup_worker):
    operation = Operation()
    worker, _ = setup_worker(operation)
    worker.submit_begin({})
    assert operation.started.wait(1.)

    def robot_check():
        assert threading.get_ident() != operation.thread_id
        raise RuntimeError('robot fault')

    with pytest.raises(RuntimeError, match='robot fault'):
        worker.wait(check=robot_check)
    assert worker.pending
    assert not operation.finished.is_set()
    worker.close()
    assert operation.finished.is_set()
    assert worker.pending
    with pytest.raises(ScaleError, match='취소'):
        worker.wait()


def test_caller_check_can_reject_an_already_completed_result_without_consuming(setup_worker):
    operation = Operation(result='baseline', released=True)
    worker, _ = setup_worker(operation)
    worker.submit_begin({})
    assert operation.finished.wait(1.)
    worker.close()

    def check():
        raise RuntimeError('user stop')

    with pytest.raises(RuntimeError, match='user stop'):
        worker.wait(check=check)
    assert worker.pending
    assert worker.wait() == 'baseline'


def test_closed_worker_rejects_new_work_and_empty_wait_is_explicit(setup_worker):
    worker, calls = setup_worker()
    with pytest.raises(RuntimeError, match='no pending'):
        worker.wait()
    worker.poll_error()
    worker.close()
    with pytest.raises(RuntimeError, match='closed'):
        worker.submit_finish('success')
    assert not calls


def test_close_defers_keyboard_interrupt_until_blocking_read_has_finished(setup_worker, monkeypatch):
    operation = Operation()

    def blocking_read(check):
        operation.started.set()
        try:
            # Simulate a device read that notices cancellation only on return.
            assert operation.release.wait(1.)
            check()
        finally:
            operation.finished.set()

    operation.run = blocking_read
    worker, _ = setup_worker(operation)
    worker.submit_begin({})
    assert operation.started.wait(1.)
    actual_wait = delivery_async.wait_futures
    waits = []

    def interrupted_wait(futures, timeout):
        assert not operation.finished.is_set()
        waits.append(timeout)
        if len(waits) == 1:
            raise KeyboardInterrupt('interrupt during scale cleanup')
        operation.release.set()
        return actual_wait(futures, timeout=timeout)

    actual_shutdown = worker._executor.shutdown

    def checked_shutdown(**kwargs):
        assert operation.finished.is_set()
        assert worker._future.done()
        return actual_shutdown(**kwargs)

    monkeypatch.setattr(delivery_async, 'wait_futures', interrupted_wait)
    monkeypatch.setattr(worker._executor, 'shutdown', checked_shutdown)
    with pytest.raises(KeyboardInterrupt, match='interrupt during scale cleanup'):
        worker.close()
    assert len(waits) == 2
    assert operation.finished.is_set()
    assert worker.pending
    with pytest.raises(ScaleError, match='취소'):
        worker.wait()
    worker.close()


def test_close_retries_interrupted_executor_join_after_operation_finishes(setup_worker, monkeypatch):
    operation = Operation(result='post', released=True)
    worker, _ = setup_worker(operation)
    worker.submit_finish('success')
    assert operation.finished.wait(1.)
    actual_shutdown = worker._executor.shutdown
    joins = []

    def interrupted_shutdown(**kwargs):
        assert worker._future.done()
        joins.append(kwargs)
        if len(joins) == 1:
            raise KeyboardInterrupt('interrupt during executor join')
        return actual_shutdown(**kwargs)

    monkeypatch.setattr(worker._executor, 'shutdown', interrupted_shutdown)
    with pytest.raises(KeyboardInterrupt, match='interrupt during executor join'):
        worker.close()
    assert joins == [{'wait': True}, {'wait': True}]
    assert worker.pending
    assert worker.wait() == 'post'
    worker.close()
