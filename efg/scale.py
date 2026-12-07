"""Read-only DYMO M25 HID scale, stable readings, and lossless JSONL replay.

Linux hidraw only; standard library only. Never sends tare, hold, or power commands.
Input layout is verified against the M25 descriptor and USB HID POS 1.02 §4/6.2.4:
https://www.usb.org/sites/default/files/pos1_02.pdf
Host receipt times are not hardware acquisition timestamps.
"""
from collections import Counter, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import IntEnum
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import select
import stat
import statistics
import time


VENDOR_ID = 0x0922
PRODUCT_ID = 0x8009
LOG_VERSION = 1

# HID timestamps describe host receipt, not acquisition. Permit at most 1 ms
# (and at most 0.1% of the window) at its duration boundary only. This never
# relaxes weight spread, sample count, gaps, units or device status checks.
_HOST_RECEIPT_WINDOW_TOLERANCE_S = .001
_HOST_RECEIPT_WINDOW_TOLERANCE_FRACTION = .001


class ScaleError(RuntimeError):
    pass


class ScaleTimeout(ScaleError):
    pass


class ScaleDisconnected(ScaleError):
    pass


class ScalePermissionError(ScaleError):
    pass


class ScaleProtocolError(ScaleError):
    def __init__(self, message, raw_hex=None):
        super().__init__(message)
        self.raw_hex = raw_hex


class ReplayFinished(ScaleError):
    """End of a recording, distinct from device silence or disconnection."""


class ScaleStatus(IntEnum):
    FAULT = 1
    ZERO = 2
    MOVING = 3
    STABLE = 4
    UNDER_ZERO = 5
    OVERLOAD = 6
    CALIBRATION_REQUIRED = 7
    ZERO_REQUIRED = 8


# Selectors follow this device's descriptor (not the HID usage IDs themselves).
# Unsupported units are rejected, never interpreted as grams.
_UNITS = {1: ('mg', .001), 2: ('g', 1.), 3: ('kg', 1000.),
          11: ('oz', 28.349523125), 12: ('lb', 453.59237)}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _finite(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')
    return float(value)


@dataclass(frozen=True)
class ScaleReading:
    timestamp_utc: str
    monotonic_s: float
    status: ScaleStatus
    unit_code: int
    unit: str
    exponent: int
    raw_value: int
    weight_g: float | None
    raw_hex: str
    invalid_reason: str | None = None

    @property
    def stable(self):
        # Under-zero is displayed as signed evidence, but requires operator
        # attention before accepting a new nonnegative weighing baseline.
        return self.weight_g is not None and self.status in (ScaleStatus.ZERO, ScaleStatus.STABLE)

    def to_record(self):
        record = asdict(self)
        record.update(type='sample', status=int(self.status), status_name=self.status.name)
        return record


def decode_report(raw, *, monotonic_s=None, timestamp_utc=None):
    """Decode one exact six-byte M25 input report, including report ID 3."""
    raw = bytes(raw)
    def reject(message):
        raise ScaleProtocolError(message, raw.hex())
    if len(raw) != 6 or raw[0] != 3:
        reject(f'Expected six-byte DYMO input report ID 3, received {raw.hex()}')
    try:
        status = ScaleStatus(raw[1])
    except ValueError:
        reject(f'Unknown scale status: {raw[1]}')
    if raw[2] != 0 and raw[2] not in _UNITS:
        reject(f'Unsupported scale unit selector: {raw[2]}')
    exponent = int.from_bytes(raw[3:4], 'little', signed=True)
    if exponent == -128:
        reject('Data exponent -128 is outside the M25 descriptor range')
    magnitude = int.from_bytes(raw[4:6], 'little')
    if status == ScaleStatus.ZERO and magnitude != 0:
        reject('Zero status with nonzero weight data')
    invalid_reason = None
    if raw[2] == 0:
        # Observed on the connected M25: 03 02 00 00 00 00 between normal
        # reports. Preserve this unusable report, without inheriting a prior
        # unit or inventing a zero reading. It invalidates a stability window.
        unit, weight, invalid_reason = 'unknown', None, 'unit_unavailable'
    else:
        unit, to_grams = _UNITS[raw[2]]
        weight = magnitude * (10. ** exponent) * to_grams
        if status == ScaleStatus.UNDER_ZERO:
            weight = -weight
        elif status in (ScaleStatus.FAULT, ScaleStatus.OVERLOAD,
                        ScaleStatus.CALIBRATION_REQUIRED, ScaleStatus.ZERO_REQUIRED):
            weight, invalid_reason = None, status.name.lower()
    stamp = time.monotonic() if monotonic_s is None else _finite(monotonic_s, 'monotonic_s')
    return ScaleReading(timestamp_utc or utc_now(), stamp, status, raw[2], unit,
                        exponent, magnitude, weight, raw.hex(), invalid_reason)


@dataclass(frozen=True)
class ScaleDevice:
    path: str
    name: str
    serial: str
    physical_path: str
    vendor_id: int
    product_id: int
    device_number: int
    descriptor_sha256: str


def discover_scales(sysfs_root='/sys/class/hidraw', dev_root='/dev'):
    """Discover M25s by kernel HID identity, independent of hidraw numbering."""
    result = []
    for entry in sorted(Path(sysfs_root).glob('hidraw*')):
        try:
            fields = dict(line.split('=', 1) for line in
                          (entry / 'device/uevent').read_text().splitlines() if '=' in line)
            bus, vendor, product = [int(v, 16) for v in fields['HID_ID'].split(':')]
            if (bus, vendor, product) != (3, VENDOR_ID, PRODUCT_ID):
                continue
            major, minor = [int(v) for v in (entry / 'dev').read_text().strip().split(':')]
            descriptor = (entry / 'device/report_descriptor').read_bytes()
            result.append(ScaleDevice(str(Path(dev_root) / entry.name),
                                      fields.get('HID_NAME', ''), fields.get('HID_UNIQ', ''),
                                      fields.get('HID_PHYS', ''), vendor, product,
                                      os.makedev(major, minor), hashlib.sha256(descriptor).hexdigest()))
        except FileNotFoundError:
            continue  # A device can disappear during enumeration.
        except (OSError, KeyError, ValueError) as exc:
            raise ScaleError(f'Cannot inspect HID identity at {entry}: {exc}') from exc
    return result


@dataclass(frozen=True)
class StabilityConfig:
    """Commissioning defaults, not validated grasp-success thresholds."""
    window_s: float = 1.0
    tolerance_g: float = 2.0
    min_samples: int = 3
    max_gap_s: float = 1.5

    def __post_init__(self):
        _finite(self.window_s, 'window_s', positive=True)
        _finite(self.tolerance_g, 'tolerance_g')
        _finite(self.max_gap_s, 'max_gap_s', positive=True)
        if isinstance(self.min_samples, bool) or not isinstance(self.min_samples, int) or self.min_samples < 2:
            raise ValueError('min_samples must be an integer >= 2')


@dataclass(frozen=True)
class StableWeight:
    weight_g: float
    spread_g: float
    samples: int
    start_monotonic_s: float
    end_monotonic_s: float
    timestamp_utc: str


class StabilityTracker:
    """Same receipt-time window for live input and accelerated log replay."""
    def __init__(self, config=None):
        self.config = config or StabilityConfig()
        self._minimum_duration_s = self.config.window_s - min(
            _HOST_RECEIPT_WINDOW_TOLERANCE_S,
            self.config.window_s * _HOST_RECEIPT_WINDOW_TOLERANCE_FRACTION)
        self._samples = deque()
        self._last_time = None

    def reset(self):
        self._samples.clear()

    def add(self, sample):
        now = sample.monotonic_s
        if self._last_time is not None and now <= self._last_time:
            raise ScaleProtocolError('Sample timestamps must be strictly increasing')
        self._last_time = now
        if not sample.stable or sample.weight_g is None:
            self.reset()
            return None
        if self._samples and (now - self._samples[-1].monotonic_s > self.config.max_gap_s
                              or (sample.unit_code, sample.exponent)
                              != (self._samples[-1].unit_code, self._samples[-1].exponent)):
            self.reset()
        self._samples.append(sample)
        # Keep the observation immediately preceding the left window boundary.
        while (len(self._samples) > self.config.min_samples
               and now - self._samples[1].monotonic_s >= self._minimum_duration_s):
            self._samples.popleft()
        while len(self._samples) > 1:
            values = [s.weight_g for s in self._samples]
            if max(values) - min(values) <= self.config.tolerance_g:
                break
            self._samples.popleft()
        if (len(self._samples) < self.config.min_samples
                or now - self._samples[0].monotonic_s < self._minimum_duration_s):
            return None
        values = [s.weight_g for s in self._samples]
        return StableWeight(statistics.median(values), max(values) - min(values), len(values),
                            self._samples[0].monotonic_s, now, sample.timestamp_utc)


class _ScaleReader:
    interruptible_stable_read = True

    def read_stable(self, timeout_s=10., *, config=None, on_sample=None, check=None):
        """Start a fresh window; finite timeout includes all subsequent reads.

        Live reads drain previously queued input first. A host-side window cannot
        establish device-side freshness (e.g. front-panel HOLD must remain off).
        Replay advances virtual time and never sleeps or repeats a cached sample.
        """
        _finite(timeout_s, 'timeout_s', positive=True)
        tracker = StabilityTracker(config or getattr(self, 'recorded_stability', None))
        deadline = self.now() + timeout_s
        self.discard_pending()
        last_sample = None
        statuses = Counter()
        while self.now() < deadline:
            if check is not None:
                check()
            remaining = deadline - self.now()
            if remaining <= 0:
                break
            try:
                sample = self.read(min(remaining, tracker.config.max_gap_s,
                                       .05 if check is not None else remaining))
            except ScaleTimeout:
                # Short cancellation polls are not a gap between reports.
                # StabilityTracker uses sample timestamps to detect real gaps.
                continue
            last_sample = sample
            statuses[sample.status] += 1
            if on_sample is not None:
                on_sample(sample)
            if self.now() > deadline:
                break
            stable = tracker.add(sample)
            if stable is not None:
                return stable
        hint = ''
        if last_sample is not None and last_sample.invalid_reason == 'unit_unavailable':
            # Observed with the LCD off, but not a definitive power-state bit.
            # Keep the reading invalid; never infer 0g from a missing unit.
            hint = ' — 단위 없는 보고 수신: 저울 LCD/전원을 확인하세요. 재기동 후에는 새 기준 무게가 필요합니다.'
        elif last_sample is not None and last_sample.status == ScaleStatus.UNDER_ZERO:
            # A constant negative report is not weight fluctuation. Preserve
            # the existing rejection and timeout, but expose the device state.
            raise ScaleTimeout(
                f'저울 기준 무게 확보 실패 ({timeout_s:g}s): 마지막 보고 UNDER_ZERO '
                f'(영점 아래 {last_sample.weight_g:.3f} g), '
                f'UNDER_ZERO 수신 {statuses[ScaleStatus.UNDER_ZERO]}/{sum(statuses.values())}회 '
                '— 음수 기준 무게를 채택하지 않았습니다. 저울의 영점/용기 상태를 확인하세요.')
        elif last_sample is not None:
            hint = (f' — 마지막 보고 {last_sample.status.name}, '
                    f'weight_g={last_sample.weight_g}, 수신 {sum(statuses.values())}회')
        raise ScaleTimeout(f'No stable weight within {timeout_s:g}s{hint}')

    def __enter__(self):
        return self.open()

    def __exit__(self, *args):
        self.close()


class DymoScale(_ScaleReader):
    """M25 read-only nonblocking hidraw connection; no automatic reconnect."""
    def __init__(self, device=None):
        self.requested_device = device
        self.device = None
        self._fd = None

    def open(self):
        if self._fd is not None:
            raise ScaleError('Scale is already open')
        devices = discover_scales()
        if self.requested_device is not None:
            path = Path(self.requested_device).resolve()
            devices = [d for d in devices if Path(d.path).resolve() == path]
        if len(devices) != 1:
            raise ScaleError(f'Expected one DYMO M25, found {len(devices)}; '
                             'use --list / --device to identify the scale')
        self.device = devices[0]
        try:
            fd = os.open(self.device.path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        except PermissionError as exc:
            raise ScalePermissionError(
                f'{self.device.path}: 읽기 권한이 없습니다. '
                'sudo bash scripts/setup_dymo_permissions.sh 를 실행하세요.') from exc
        except OSError as exc:
            raise ScaleDisconnected(f'Cannot open {self.device.path}: {exc}') from exc
        try:
            info = os.fstat(fd)
            if not stat.S_ISCHR(info.st_mode) or info.st_rdev != self.device.device_number:
                raise ScaleError('HID device changed during open; rediscover and retry')
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    @staticmethod
    def now():
        return time.monotonic()

    def _read_raw(self):
        if self._fd is None:
            raise ScaleError('Scale is not open')
        try:
            raw = os.read(self._fd, 64)
        except BlockingIOError:
            return None
        except OSError as exc:
            if exc.errno in (errno.ENODEV, errno.EIO, errno.ENXIO):
                raise ScaleDisconnected(f'DYMO disconnected: {exc}') from exc
            raise ScaleError(f'DYMO read failed: {exc}') from exc
        if not raw:
            raise ScaleDisconnected('DYMO device returned EOF')
        return raw

    def discard_pending(self):
        # Bounded even if a malfunctioning device continuously produces input.
        for count in range(256):
            if self._read_raw() is None:
                return count
        raise ScaleError('Could not drain the HID input queue; keep reading continuously')

    def read(self, timeout_s=2.):
        _finite(timeout_s, 'timeout_s', positive=True)
        if self._fd is None:
            raise ScaleError('Scale is not open')
        deadline = self.now() + timeout_s
        while True:
            remaining = deadline - self.now()
            if remaining <= 0:
                raise ScaleTimeout(f'No new DYMO report within {timeout_s:g}s')
            try:
                ready, _, _ = select.select([self._fd], [], [], remaining)
            except OSError as exc:
                raise ScaleError(f'DYMO wait failed: {exc}') from exc
            if not ready:
                raise ScaleTimeout(f'No new DYMO report within {timeout_s:g}s')
            raw = self._read_raw()
            if raw is not None:
                return decode_report(raw)


class ScaleLog:
    """One session per JSONL file. Exclusive creation prevents overwriting evidence."""
    def __init__(self, path, *, source, device=None, stability=None, monotonic_s=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open('x', encoding='utf-8')
        self.write({'type': 'session', 'schema_version': LOG_VERSION,
                    'created_utc': utc_now(), 'source': source,
                    'monotonic_s': time.monotonic() if monotonic_s is None else monotonic_s,
                    'device': asdict(device) if device is not None else None,
                    'stability': asdict(stability or StabilityConfig())})

    def write(self, record):
        self._file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        self._file.flush()

    def sample(self, sample):
        self.write(sample.to_record())

    def close(self):
        self._file.close()


class ReplayScale(_ScaleReader):
    """Accelerated, read-only replay using original receipt timestamps.

    Raw bytes are decoded again; saved derived weights are never trusted. Errors
    in a recording are preserved. Missing final 'end' is an interrupted log.
    """
    def __init__(self, path):
        self.path = Path(path)
        self._records = None
        self._index = 0
        self._clock = 0.
        self.metadata = None
        self.recorded_stability = None
        self.complete = False

    def open(self):
        if self._records is not None:
            raise ScaleError('Replay is already open')
        self.metadata = None
        self.complete = False
        records = []
        last_time = None
        last_event_time = None
        ended = False
        def reject_constant(value):
            raise ValueError(f'Nonfinite JSON value: {value}')
        try:
            with self.path.open(encoding='utf-8') as f:
                for line_number, line in enumerate(f, 1):
                    if not line.endswith('\n'):
                        raise ValueError('Truncated JSONL line')
                    record = json.loads(line, parse_constant=reject_constant)
                    if not isinstance(record, dict):
                        raise ValueError('Record must be an object')
                    kind = record.get('type')
                    if line_number == 1:
                        if (kind != 'session' or type(record.get('schema_version')) is not int
                                or record['schema_version'] != LOG_VERSION):
                            raise ValueError('Unsupported or missing scale session header')
                        _finite(record['monotonic_s'], 'session monotonic_s')
                        self.recorded_stability = StabilityConfig(**record['stability'])
                        self.metadata = record
                        last_event_time = record['monotonic_s']
                        continue
                    if ended:
                        raise ValueError('Records after end of session')
                    if 'monotonic_s' in record:
                        event_time = _finite(record['monotonic_s'], 'event monotonic_s')
                        if event_time < last_event_time:
                            raise ValueError('Record timestamps moved backwards')
                        last_event_time = event_time
                    if kind == 'sample':
                        stamp = _finite(record['monotonic_s'], 'monotonic_s')
                        if last_time is not None and stamp <= last_time:
                            raise ValueError('Sample timestamps must be strictly increasing')
                        if stamp < self.metadata['monotonic_s']:
                            raise ValueError('Sample precedes session start')
                        utc = datetime.fromisoformat(record['timestamp_utc'])
                        if utc.tzinfo is None or utc.utcoffset().total_seconds() != 0:
                            raise ValueError('timestamp_utc must include the UTC timezone')
                        raw = bytes.fromhex(record['raw_hex'])
                        decode_report(raw, monotonic_s=stamp, timestamp_utc=record['timestamp_utc'])
                        last_time = stamp
                    elif kind == 'error':
                        if not isinstance(record.get('message'), str):
                            raise ValueError('Error record needs a message')
                    elif kind == 'end':
                        ended = True
                    else:
                        raise ValueError(f'Unknown record type: {kind}')
                    records.append(record)
        except (OSError, ValueError, KeyError, TypeError, ScaleProtocolError) as exc:
            raise ScaleProtocolError(f'Invalid scale log {self.path}, line '
                                     f'{locals().get("line_number", 0)}: {exc}') from exc
        if self.metadata is None:
            raise ScaleProtocolError('Empty scale log')
        if not ended:
            records.append({'type': 'error', 'message': 'Recording interrupted: missing end record'})
        self.complete = ended
        self._records = records
        self._index = 0
        self._clock = self.metadata['monotonic_s']
        return self

    def close(self):
        self._records = None

    def now(self):
        return self._clock

    def discard_pending(self):
        return 0

    def read(self, timeout_s=2.):
        _finite(timeout_s, 'timeout_s', positive=True)
        if self._records is None:
            raise ScaleError('Replay is not open')
        if self._index >= len(self._records):
            raise ReplayFinished('End of scale recording')
        record = self._records[self._index]
        stamp = record.get('monotonic_s', self._clock)
        if stamp - self._clock > timeout_s:
            self._clock += timeout_s
            raise ScaleTimeout('Recorded gap without a new scale report')
        self._clock = stamp
        self._index += 1
        if record['type'] == 'sample':
            return decode_report(bytes.fromhex(record['raw_hex']), monotonic_s=self._clock,
                                 timestamp_utc=record['timestamp_utc'])
        if record['type'] == 'error':
            error = {'ScaleTimeout': ScaleTimeout, 'ScaleDisconnected': ScaleDisconnected,
                     'ScaleProtocolError': ScaleProtocolError}.get(record.get('error_type'), ScaleError)
            raise error(f'Recorded error: {record["message"]}')
        raise ReplayFinished('End of scale recording')
