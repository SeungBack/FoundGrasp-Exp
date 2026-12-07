"""Opt-in M25 zero request; normal scale readers remain read-only.

The inspected descriptor advertises Output report 2, bit 1 Zero Scale and
bit 0 Enforced Zero Return (USB HID POS 1.02 §4.6). A successful write is not
proof of zeroing: DeliveryPilot must obtain a fresh normal zero window.
"""
from collections import deque
import fcntl
import os
import stat

from .scale import (DymoScale, ScaleError, ScalePermissionError, ScaleProtocolError,
                    ScaleStatus, discover_scales)


_DESCRIPTOR_SHA256 = '4dcea15499ae472bd6f152c2366867a7bd2b031f79b0b1770eddd422fb439e13'
# linux/hidraw.h HIDIOCGOUTPUT(2), _IOC(_IOC_WRITE | _IOC_READ, 'H', 0x0C, 2).
_GET_OUTPUT_2 = (3 << 30) | (2 << 16) | (ord('H') << 8) | 0x0C


class UnderZeroWindow:
    """Detect persistent negative reports, without treating them as valid weight."""
    def __init__(self, stability):
        self.config = stability
        self.samples = deque()

    def add(self, sample):
        if (sample.status != ScaleStatus.UNDER_ZERO or sample.invalid_reason is not None
                or sample.weight_g is None or sample.weight_g >= 0):
            self.samples.clear()
            return False
        if self.samples:
            previous = self.samples[-1]
            gap = sample.monotonic_s - previous.monotonic_s
            if (gap <= 0 or gap > self.config.max_gap_s
                    or (sample.unit_code, sample.exponent) != (previous.unit_code, previous.exponent)):
                self.samples.clear()
        self.samples.append(sample)
        count = max(3, self.config.min_samples)
        window = max(2., self.config.window_s)
        while len(self.samples) > count and sample.monotonic_s - self.samples[1].monotonic_s >= window:
            self.samples.popleft()
        while len(self.samples) > 1:
            values = [s.weight_g for s in self.samples]
            if max(values) - min(values) <= self.config.tolerance_g:
                break
            self.samples.popleft()
        values = [s.weight_g for s in self.samples]
        return (len(values) >= count
                and sample.monotonic_s - self.samples[0].monotonic_s >= window
                and max(values) - min(values) <= self.config.tolerance_g)


class AutoZeroDymoScale(DymoScale):
    def request_zero(self):
        """Pulse Zero Scale once, preserving EZR; no reconnect or blind fallback.

        Only called before a new baseline, after persistent UNDER_ZERO. The
        regular input descriptor stays open. Never reset USB or detach a driver.
        """
        if self._fd is None or self.device is None:
            raise ScaleError('Zero request needs an open scale')
        matches = [d for d in discover_scales() if d == self.device]
        if len(matches) != 1 or self.device.descriptor_sha256 != _DESCRIPTOR_SHA256:
            raise ScaleProtocolError('M25 zero-control descriptor or identity changed; zero not sent')
        try:
            fd = os.open(self.device.path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
        except PermissionError as exc:
            raise ScalePermissionError(
                '자동 영점에는 DYMO 쓰기 권한이 필요합니다: '
                'sudo bash scripts/setup_dymo_permissions.sh --allow-zero') from exc
        try:
            info = os.fstat(fd)
            if (not stat.S_ISCHR(info.st_mode) or info.st_rdev != self.device.device_number
                    or os.fstat(self._fd).st_rdev != info.st_rdev):
                raise ScaleError('DYMO identity changed before zero request')
            report = bytearray([2, 0])
            try:
                count = fcntl.ioctl(fd, _GET_OUTPUT_2, report, True)
            except OSError as exc:
                raise ScaleProtocolError('M25 control report read unsupported/failed; zero not sent') from exc
            if count != 2 or report[0] != 2 or report[1] & 0xFC or report[1] & 2:
                raise ScaleProtocolError('Unexpected M25 zero-control state; zero not sent')
            flags = report[1]

            def send(value):
                if os.write(fd, bytes([2, value])) != 2:
                    raise ScaleProtocolError('Incomplete M25 zero-control write')

            try:
                send(flags | 2)
            finally:
                send(flags)  # Deassert Zero Scale; preserve Enforced Zero Return.
            return dict(report_id=2, previous_flags=flags,
                        request_hex=bytes([2, flags | 2]).hex(), reset_hex=bytes([2, flags]).hex())
        except OSError as exc:
            raise ScaleError(f'M25 zero control failed: {exc}') from exc
        finally:
            os.close(fd)
