"""Linux child lifetime binding, including blocked native SDK/model calls.

This file is also a stdlib-only launcher for workers in other Python environments.
PR_SET_PDEATHSIG follows the creating *thread*, so owners must spawn from their
main thread. Normal exec preserves the setting; set-ID/capability executables
are intentionally outside this ordinary-user Python worker path.
"""
import ctypes
import os
import signal
import sys
import threading


def require_main_thread():
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError('Device/model subprocesses must start from the main thread')


def ignore_terminal_interrupt():
    """The owner handles Ctrl+C and tears down its workers in order.

    Do not turn a terminal SIGINT into a device failure in a child. SIGTERM,
    forced kill and the parent-death binding remain available for teardown.
    """
    require_main_thread()
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def bind_to_parent(parent_pid):
    """Exit with the owner even if it died before this child reached the guard."""
    if sys.platform != 'linux':
        raise RuntimeError('Device/model parent lifetime binding requires Linux')
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    prctl.restype = ctypes.c_int
    if prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    # No signal is sent retroactively when the parent died before prctl.
    if os.getppid() != parent_pid:
        os.kill(os.getpid(), signal.SIGKILL)


if __name__ == '__main__':
    ignore_terminal_interrupt()
    bind_to_parent(int(sys.argv[1]))
    # Use the selected conda interpreter and restore the original script argv,
    # cwd, environment and PID. Avoid preexec_fn in the multithreaded owner.
    os.execv(sys.executable, [sys.executable] + sys.argv[2:])
