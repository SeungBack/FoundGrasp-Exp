"""Serialize scale measurements while the caller continues robot preparation.

Only the worker may access the pilot until ``wait()`` consumes its operation.
Robot/camera checks belong to the caller's thread and are never passed to the
pilot. Cancellation is for teardown; a cancelled worker cannot be restarted.
"""
from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
import threading

from .scale import ScaleError


class ScaleMeasurementCancelled(ScaleError):
    """A requested stop, distinct from a failed scale or missing report."""


class ScaleObservationSkipped(ScaleError):
    """Optional observation did not finish before the next physical action."""


class ScaleMeasurementWorker:
    """One outstanding pilot operation, including completed but unconsumed work.

    ``close()`` cancels and joins the worker without consuming or raising its
    result. The caller must use ``wait()`` to handle that result, then close the
    pilot itself. Never close the pilot/reader while an operation is running.
    Public methods other than ``cancel()`` are owned by the calling thread.
    """

    def __init__(self, pilot):
        self._pilot = pilot
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='scale-measurement')
        self._future = None
        self._cancelled = threading.Event()
        self._skip = threading.Event()
        self._closed = False
        self._shutdown_complete = False

    @property
    def pending(self):
        return self._future is not None

    def _check_cancelled(self):
        if self._cancelled.is_set():
            raise ScaleMeasurementCancelled('저울 비동기 측정 취소 요청')

    def _run(self, operation, *args):
        self._check_cancelled()
        def check():
            self._check_cancelled()
            if self._skip.is_set():
                raise ScaleObservationSkipped('저울 측정 미완료 — 동작을 기다리게 하지 않고 미측정 기록')
        return operation(*args, check=check)

    def _submit(self, operation, *args):
        if self._closed:
            raise RuntimeError('Scale measurement worker is closed')
        self._check_cancelled()
        if self.pending:
            raise RuntimeError('Wait for the pending scale measurement before submitting another')
        self._skip.clear()
        self._future = self._executor.submit(self._run, operation, *args)

    def skip_unfinished(self):
        """Finish this optional measurement without cancelling the run/worker."""
        if self._future is not None and not self._future.done():
            self._skip.set()

    def submit_begin(self, metadata):
        self._submit(self._pilot.begin, metadata)

    def submit_finish(self, outcome, reason=None):
        self._submit(self._pilot.finish, outcome, reason)

    def wait(self, check=None):
        """Consume a completed operation, checking the caller every <=50 ms.

        A caller check exception leaves the operation pending for cleanup. A
        measurement exception consumes the completed operation and is reraised.
        This method remains available after ``close()`` to retrieve its result.
        """
        future = self._future
        if future is None:
            raise RuntimeError('There is no pending scale measurement')
        while True:
            if check is not None:
                check()
            if future.done():
                self._future = None
                return future.result()
            wait_futures((future,), timeout=.05)

    def poll_error(self):
        """Reraise an available measurement failure without consuming its result."""
        if self._future is not None and self._future.done():
            error = self._future.exception()
            if error is not None:
                raise error

    def cancel(self):
        self._cancelled.set()

    def close(self):
        """Cancel/join before propagating an interrupt; do not consume the result.

        Wait for the operation itself before joining the thread: an interrupted
        Python thread join may report that thread stopped before its work ends.
        The caller can safely close the pilot even if this method then reraises
        a KeyboardInterrupt received during cleanup.
        """
        if self._shutdown_complete:
            return
        self._closed = True
        self.cancel()
        interrupted = None
        future = self._future
        while future is not None and not future.done():
            try:
                wait_futures((future,), timeout=.05)
            except KeyboardInterrupt as exc:
                interrupted = interrupted or exc
        while True:
            try:
                self._executor.shutdown(wait=True)
                break
            except KeyboardInterrupt as exc:
                interrupted = interrupted or exc
        self._shutdown_complete = True
        if interrupted is not None:
            raise interrupted
