"""Experimental M25 HID idle control and an exclusive libusb diagnostic.

Only report-ID-3 GET_IDLE and SET_IDLE are implemented. The explicit
DymoUsbProbe temporarily detaches this M25's interface to receive interrupt IN
reports and restores its driver on close. No configuration, reset, output report,
tare, calibration, or unit commands are sent.
An idle duration is in 4 ms ticks; zero asks for reports only when data changes.
This is a HID reporting setting, not a sensor sampling-rate setting. A caller
must read the original duration and restore it in finally after any experiment.
"""
import ctypes
import ctypes.util
from dataclasses import dataclass
import errno
import fcntl
import math
import os
from pathlib import Path
import stat
import sys
import time

from .scale import (PRODUCT_ID, VENDOR_ID, ScaleDisconnected, ScaleError,
                    ScalePermissionError, ScaleProtocolError, ScaleTimeout,
                    decode_report, discover_scales)


_SYSFS_ROOT = Path('/sys/class/hidraw')
_USB_ROOT = Path('/dev/bus/usb')
_REPORT_ID = 3


class _ControlTransfer(ctypes.Structure):
    # /usr/include/linux/usbdevice_fs.h: struct usbdevfs_ctrltransfer.
    _fields_ = [('bRequestType', ctypes.c_uint8), ('bRequest', ctypes.c_uint8),
                ('wValue', ctypes.c_uint16), ('wIndex', ctypes.c_uint16),
                ('wLength', ctypes.c_uint16), ('timeout', ctypes.c_uint32),
                ('data', ctypes.c_void_p)]


# Linux asm-generic/ioctl.h: _IOWR('U', 0, struct usbdevfs_ctrltransfer).
_USBDEVFS_CONTROL = (3 << 30) | (ctypes.sizeof(_ControlTransfer) << 16) | (ord('U') << 8)


def _usb_control(fd, request_type, request, value, interface, length):
    """Small replaceable transport boundary; return the complete IN payload."""
    data = (ctypes.c_uint8 * length)() if length else None
    transfer = _ControlTransfer(request_type, request, value, interface, length,
                                1000, ctypes.addressof(data) if data is not None else None)
    transferred = fcntl.ioctl(fd, _USBDEVFS_CONTROL, transfer, True)
    if transferred != length:
        raise ScaleProtocolError(
            f'HID control transfer returned {transferred} bytes; expected {length}')
    return bytes(data) if data is not None else b''


@dataclass(frozen=True)
class _Identity:
    hidraw_path: str
    hidraw_number: int
    hidraw_sysfs: str
    hidraw_sysfs_inode: int
    usb_path: str
    usb_number: int
    usb_sysfs: str
    usb_sysfs_inode: int
    interface: int


def _character_stat(path, expected_number):
    info = os.stat(path)
    if not stat.S_ISCHR(info.st_mode) or info.st_rdev != expected_number:
        raise ScaleError(f'Device identity mismatch at {path}; rediscover and retry')
    return info


def _identity(hidraw_path):
    """Bind the chosen HID node to exactly one USB interface and M25 device."""
    try:
        requested = Path(hidraw_path).resolve(strict=True)
        devices = [device for device in discover_scales()
                   if Path(device.path).resolve(strict=True) == requested]
        if len(devices) != 1:
            raise ScaleError(f'Expected one DYMO M25 at {requested}, found {len(devices)}')
        device = devices[0]
        if (device.vendor_id, device.product_id) != (VENDOR_ID, PRODUCT_ID):
            raise ScaleError('HID idle control is restricted to DYMO M25 (0922:8009)')
        _character_stat(requested, device.device_number)
        hid_sysfs = (_SYSFS_ROOT / Path(device.path).name / 'device').resolve(strict=True)
        # Validate the HID ancestor too, rather than trusting a reused hidraw name.
        fields = dict(line.split('=', 1) for line in (hid_sysfs / 'uevent').read_text().splitlines()
                      if '=' in line)
        if tuple(int(part, 16) for part in fields['HID_ID'].split(':')) != (3, VENDOR_ID, PRODUCT_ID):
            raise ScaleError('HID identity changed during USB discovery')
        interfaces = [path for path in hid_sysfs.parents if (path / 'bInterfaceNumber').is_file()]
        if len(interfaces) != 1:
            raise ScaleError(f'Expected one USB interface ancestor, found {len(interfaces)}')
        interface_path = interfaces[0]
        usb_sysfs = interface_path.parent
        vid = int((usb_sysfs / 'idVendor').read_text().strip(), 16)
        pid = int((usb_sysfs / 'idProduct').read_text().strip(), 16)
        if (vid, pid) != (VENDOR_ID, PRODUCT_ID):
            raise ScaleError('USB idle control is restricted to DYMO M25 (0922:8009)')
        interface = int((interface_path / 'bInterfaceNumber').read_text().strip(), 16)
        bus = int((usb_sysfs / 'busnum').read_text().strip(), 10)
        address = int((usb_sysfs / 'devnum').read_text().strip(), 10)
        major, minor = [int(part, 10) for part in (usb_sysfs / 'dev').read_text().strip().split(':')]
        if not (0 <= interface <= 255 and 1 <= bus <= 999 and 1 <= address <= 127):
            raise ScaleError('USB interface, bus, or device address is outside its valid range')
        usb_path = _USB_ROOT / f'{bus:03}' / f'{address:03}'
        usb_number = os.makedev(major, minor)
        _character_stat(usb_path, usb_number)
        return _Identity(str(requested), device.device_number, str(hid_sysfs),
                         hid_sysfs.stat().st_ino, str(usb_path), usb_number,
                         str(usb_sysfs), usb_sysfs.stat().st_ino, interface)
    except PermissionError as exc:
        raise ScalePermissionError(f'Cannot inspect DYMO USB identity: {exc}') from exc
    except FileNotFoundError as exc:
        raise ScaleDisconnected(f'DYMO disappeared during USB discovery: {exc}') from exc
    except (OSError, ValueError, KeyError) as exc:
        raise ScaleError(f'Cannot inspect DYMO USB identity: {exc}') from exc


class DymoIdleControl:
    """Explicit, temporary HID idle experiments for an existing M25 hidraw path.

    Construction performs identity discovery only. Opening requires read/write
    permission on the USB device node, distinct from read-only hidraw permission.
    Context exit closes the descriptor; the caller owns restoration because an
    unsupported GET_IDLE must never be followed by a blind SET_IDLE.
    """
    def __init__(self, hidraw_path):
        if sys.platform != 'linux':
            raise ScaleError('DYMO HID idle control requires Linux usbfs')
        self._identity = _identity(hidraw_path)
        self.hidraw_path = self._identity.hidraw_path
        self.usb_path = self._identity.usb_path
        self.interface = self._identity.interface
        self._fd = None
        self._idle_read = False

    def open(self):
        if self._fd is not None:
            raise ScaleError('DYMO USB idle control is already open')
        if _identity(self.hidraw_path) != self._identity:
            raise ScaleError('DYMO identity changed before USB open; rediscover and retry')
        try:
            fd = os.open(self.usb_path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
        except PermissionError as exc:
            raise ScalePermissionError(
                f'{self.usb_path}: HID idle control needs USB-node read/write permission; '
                'the existing hidraw read permission does not grant USB control access') from exc
        except OSError as exc:
            raise ScaleDisconnected(f'Cannot open DYMO USB device {self.usb_path}: {exc}') from exc
        try:
            self._validate_fd(fd)
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        self._idle_read = False
        return self

    def _validate_fd(self, fd):
        current = _identity(self.hidraw_path)
        if current != self._identity:
            raise ScaleError('DYMO identity changed during USB access; refusing control transfer')
        opened = os.fstat(fd)
        linked = _character_stat(self.usb_path, current.usb_number)
        if (not stat.S_ISCHR(opened.st_mode) or opened.st_rdev != current.usb_number
                or (opened.st_dev, opened.st_ino) != (linked.st_dev, linked.st_ino)):
            raise ScaleError('USB device node changed during open; refusing control transfer')

    def close(self):
        if self._fd is not None:
            fd, self._fd = self._fd, None
            self._idle_read = False
            os.close(fd)

    def __enter__(self):
        return self.open()

    def __exit__(self, *args):
        self.close()

    def _transfer(self, name, request_type, request, value, length):
        if self._fd is None:
            raise ScaleError('DYMO USB idle control is not open')
        self._validate_fd(self._fd)
        try:
            return _usb_control(self._fd, request_type, request, value, self.interface, length)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EPERM):
                raise ScalePermissionError(f'{name} USB control access denied: {exc}') from exc
            if exc.errno in (errno.ENODEV, errno.ENXIO, errno.ENOENT, errno.ESHUTDOWN):
                raise ScaleDisconnected(f'DYMO disconnected during {name}: {exc}') from exc
            if exc.errno == errno.EPIPE:
                raise ScaleProtocolError(f'DYMO stalled {name}; firmware may not support this request') from exc
            if exc.errno == errno.EBUSY:
                raise ScaleError(f'DYMO {name}: USB interface is owned by its kernel driver; '
                                 'use the explicit --exclusive-usb diagnostic to temporarily '
                                 'detach and restore only this scale interface') from exc
            raise ScaleError(f'DYMO {name} failed: {exc}') from exc

    def get_idle(self):
        """Return report-ID-3 duration as an integer number of 4 ms ticks."""
        data = self._transfer('GET_IDLE', 0xA1, 0x02, _REPORT_ID, 1)
        if len(data) != 1:
            raise ScaleProtocolError(f'GET_IDLE returned {len(data)} bytes; expected 1')
        self._idle_read = True
        return data[0]

    def set_idle(self, ticks):
        """Set report-ID-3 duration after a successful GET_IDLE on this open handle."""
        if isinstance(ticks, bool) or not isinstance(ticks, int) or not 0 <= ticks <= 255:
            raise ValueError('HID idle duration must be an integer from 0 through 255 (4 ms ticks)')
        if not self._idle_read:
            raise ScaleError('Read the original duration with GET_IDLE before SET_IDLE')
        data = self._transfer('SET_IDLE', 0x21, 0x0A, (ticks << 8) | _REPORT_ID, 0)
        if data:
            raise ScaleProtocolError('SET_IDLE unexpectedly returned data')


class _DeviceDescriptor(ctypes.Structure):
    _fields_ = [('bLength', ctypes.c_uint8), ('bDescriptorType', ctypes.c_uint8),
                ('bcdUSB', ctypes.c_uint16), ('bDeviceClass', ctypes.c_uint8),
                ('bDeviceSubClass', ctypes.c_uint8), ('bDeviceProtocol', ctypes.c_uint8),
                ('bMaxPacketSize0', ctypes.c_uint8), ('idVendor', ctypes.c_uint16),
                ('idProduct', ctypes.c_uint16), ('bcdDevice', ctypes.c_uint16),
                ('iManufacturer', ctypes.c_uint8), ('iProduct', ctypes.c_uint8),
                ('iSerialNumber', ctypes.c_uint8), ('bNumConfigurations', ctypes.c_uint8)]


def _load_libusb():
    """Bind only the libusb operations used by the diagnostic; no device calls."""
    name = ctypes.util.find_library('usb-1.0')
    if not name:
        raise ScaleError('Exclusive USB diagnostics require the libusb-1.0 runtime library')
    library = ctypes.CDLL(name)
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    byte, ushort, uint = ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint
    signatures = {
        'init': (integer, [ctypes.POINTER(ptr)]), 'exit': (None, [ptr]),
        'get_device_list': (ctypes.c_ssize_t, [ptr, ctypes.POINTER(ctypes.POINTER(ptr))]),
        'free_device_list': (None, [ctypes.POINTER(ptr), integer]),
        'get_bus_number': (byte, [ptr]), 'get_device_address': (byte, [ptr]),
        'get_device_descriptor': (integer, [ptr, ctypes.POINTER(_DeviceDescriptor)]),
        'get_device': (ptr, [ptr]), 'open': (integer, [ptr, ctypes.POINTER(ptr)]),
        'close': (None, [ptr]), 'kernel_driver_active': (integer, [ptr, integer]),
        'detach_kernel_driver': (integer, [ptr, integer]),
        'attach_kernel_driver': (integer, [ptr, integer]),
        'claim_interface': (integer, [ptr, integer]),
        'release_interface': (integer, [ptr, integer]),
        'control_transfer': (integer, [ptr, byte, byte, ushort, ushort,
                                      ctypes.POINTER(byte), ushort, uint]),
        'interrupt_transfer': (integer, [ptr, byte, ctypes.POINTER(byte), integer,
                                        ctypes.POINTER(integer), uint]),
    }
    for suffix, (result, arguments) in signatures.items():
        function = getattr(library, 'libusb_' + suffix)
        function.restype, function.argtypes = result, arguments
    return library


def _libusb_check(code, action):
    if code >= 0:
        return code
    descriptions = {-1: 'I/O error', -2: 'invalid parameter', -3: 'permission denied',
                    -4: 'device disconnected', -5: 'not found', -6: 'interface busy',
                    -7: 'timeout', -8: 'overflow', -9: 'request stalled',
                    -10: 'interrupted', -11: 'out of memory', -12: 'not supported'}
    error = { -3: ScalePermissionError, -4: ScaleDisconnected,
             -7: ScaleTimeout, -9: ScaleProtocolError}.get(code, ScaleError)
    raise error(f'DYMO {action}: {descriptions.get(code, "libusb error")} ({code})')


def _interrupt_endpoint(identity):
    hid = Path(identity.hidraw_sysfs)
    interfaces = [path for path in hid.parents if (path / 'bInterfaceNumber').is_file()]
    if len(interfaces) != 1:
        raise ScaleError('Cannot identify one DYMO USB interface for exclusive diagnostics')
    endpoints = []
    for path in interfaces[0].glob('ep_*'):
        address = int((path / 'bEndpointAddress').read_text().strip(), 16)
        attributes = int((path / 'bmAttributes').read_text().strip(), 16)
        if address & 0x80 and attributes & 3 == 3:
            if not 1 <= address & 0x7f <= 15:
                raise ScaleError('Invalid DYMO interrupt IN endpoint address')
            endpoints.append(address)
    if len(endpoints) != 1:
        raise ScaleError(f'Expected one DYMO interrupt IN endpoint, found {len(endpoints)}')
    return endpoints[0]


class DymoUsbProbe:
    """Temporary exclusive M25 reader/controller, never a robot-run backend.

    Only this verified M25 interface is detached, claimed, then released and
    reattached. A caller must restore the original HID idle duration in finally
    before close. Linux usbhid can issue its own SET_IDLE when reattached, so a
    pre-reattachment readback does not verify the final post-reattachment duration.
    cleanup_errors and driver_restored expose incomplete driver restoration.
    """
    def __init__(self, hidraw_path=None):
        if sys.platform != 'linux':
            raise ScaleError('Exclusive DYMO USB diagnostics require Linux')
        devices = discover_scales()
        if hidraw_path is not None:
            chosen = Path(hidraw_path).resolve()
            devices = [device for device in devices if Path(device.path).resolve() == chosen]
        if len(devices) != 1:
            raise ScaleError(f'Expected one DYMO M25, found {len(devices)}; select its hidraw path')
        self.device = devices[0]
        self._identity = _identity(self.device.path)
        self.hidraw_path = self._identity.hidraw_path
        self.usb_path = self._identity.usb_path
        self.interface = self._identity.interface
        self.endpoint = _interrupt_endpoint(self._identity)
        self._bus = int(Path(self.usb_path).parent.name)
        self._address = int(Path(self.usb_path).name)
        self._usb_node_inode = _character_stat(self.usb_path, self._identity.usb_number).st_ino
        self._library = None
        self._context = None
        self._handle = None
        self._claimed = False
        self._idle_read = False
        self.detached_driver = False
        self.driver_restored = False
        self.cleanup_errors = []

    def _verify_device(self, device):
        library = self._library
        descriptor = _DeviceDescriptor()
        _libusb_check(library.libusb_get_device_descriptor(device, ctypes.byref(descriptor)),
                      'read USB descriptor')
        if (descriptor.idVendor, descriptor.idProduct,
            library.libusb_get_bus_number(device), library.libusb_get_device_address(device)) != (
                VENDOR_ID, PRODUCT_ID, self._bus, self._address):
            raise ScaleError('Exclusive USB handle does not identify the selected DYMO M25')

    def _verify_usb(self):
        """USB identity survives HID removal; never rediscover a replacement HID."""
        identity = self._identity
        root = Path(identity.usb_sysfs)
        try:
            values = (int((root / 'idVendor').read_text().strip(), 16),
                      int((root / 'idProduct').read_text().strip(), 16),
                      int((root / 'busnum').read_text().strip()),
                      int((root / 'devnum').read_text().strip()))
            node = _character_stat(self.usb_path, identity.usb_number)
            if (values != (VENDOR_ID, PRODUCT_ID, self._bus, self._address)
                    or root.stat().st_ino != identity.usb_sysfs_inode
                    or node.st_ino != self._usb_node_inode):
                raise ScaleError('DYMO USB identity changed; refusing exclusive access')
        except FileNotFoundError as exc:
            raise ScaleDisconnected('DYMO disconnected during exclusive diagnostics') from exc
        if self._handle is not None:
            self._verify_device(self._library.libusb_get_device(self._handle))

    def open(self):
        if self._context is not None:
            raise ScaleError('Exclusive DYMO USB probe is already open')
        if _identity(self.hidraw_path) != self._identity:
            raise ScaleError('DYMO identity changed before exclusive open')
        self._library = _load_libusb()
        self.cleanup_errors = []
        self.detached_driver = False
        self.driver_restored = False
        context = ctypes.c_void_p()
        _libusb_check(self._library.libusb_init(ctypes.byref(context)), 'initialize libusb')
        self._context = context
        try:
            devices = ctypes.POINTER(ctypes.c_void_p)()
            count = _libusb_check(self._library.libusb_get_device_list(context, ctypes.byref(devices)),
                                 'enumerate USB devices')
            try:
                matches = [devices[index] for index in range(count)
                           if self._library.libusb_get_bus_number(devices[index]) == self._bus
                           and self._library.libusb_get_device_address(devices[index]) == self._address]
                if len(matches) != 1:
                    raise ScaleError(f'Expected one selected USB device, found {len(matches)}')
                self._verify_device(matches[0])
                handle = ctypes.c_void_p()
                _libusb_check(self._library.libusb_open(matches[0], ctypes.byref(handle)), 'open USB device')
                self._handle = handle
            finally:
                self._library.libusb_free_device_list(devices, 1)
            self._verify_usb()
            active = _libusb_check(self._library.libusb_kernel_driver_active(self._handle, self.interface),
                                   'inspect kernel driver')
            if active not in (0, 1):
                raise ScaleProtocolError(f'Unexpected kernel-driver state: {active}')
            if active:
                _libusb_check(self._library.libusb_detach_kernel_driver(self._handle, self.interface),
                              'temporarily detach kernel driver')
                self.detached_driver = True
            else:
                self.driver_restored = True  # No bound driver was changed.
            _libusb_check(self._library.libusb_claim_interface(self._handle, self.interface),
                          'claim scale interface')
            self._claimed = True
            self._idle_read = False
            self._verify_usb()
            return self
        except BaseException as original:
            try:
                self.close()
            except BaseException as cleanup:
                raise ScaleError(f'{original}; USB cleanup also failed: {cleanup}') from original
            raise

    def close(self):
        library, handle, context = self._library, self._handle, self._context
        if context is None:
            return
        self._handle = self._context = None
        self._idle_read = False
        errors = []
        def cleanup(action, function, *args):
            try:
                result = function(*args)
                if isinstance(result, int):
                    _libusb_check(result, action)
                return True
            except BaseException as exc:
                errors.append(f'{action}: {exc}')
                return False
        try:
            if handle is not None:
                if self._claimed:
                    cleanup('release scale interface', library.libusb_release_interface, handle, self.interface)
                    self._claimed = False
                if self.detached_driver and not self.driver_restored:
                    self.driver_restored = cleanup('restore kernel driver', library.libusb_attach_kernel_driver,
                                                   handle, self.interface)
                cleanup('close USB handle', library.libusb_close, handle)
        finally:
            cleanup('exit libusb context', library.libusb_exit, context)
        self.cleanup_errors.extend(errors)
        if errors:
            raise ScaleError('DYMO USB cleanup incomplete: ' + '; '.join(errors))

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.close()
        except BaseException as cleanup:
            if exc is not None:
                raise ScaleError(f'{exc}; USB cleanup also failed: {cleanup}') from exc
            raise

    @staticmethod
    def now():
        return time.monotonic()

    def _require_open(self):
        if self._handle is None or not self._claimed:
            raise ScaleError('Exclusive DYMO USB probe is not open')
        self._verify_usb()

    def _transfer(self, name, request_type, request, value, length):
        self._require_open()
        data = (ctypes.c_uint8 * length)() if length else None
        actual = _libusb_check(self._library.libusb_control_transfer(
            self._handle, request_type, request, value, self.interface, data, length, 1000), name)
        if actual != length:
            raise ScaleProtocolError(f'{name} returned {actual} bytes; expected {length}')
        return bytes(data) if data is not None else b''

    get_idle = DymoIdleControl.get_idle
    set_idle = DymoIdleControl.set_idle

    def _read_raw(self, timeout_ms):
        self._require_open()
        data, actual = (ctypes.c_uint8 * 64)(), ctypes.c_int()
        _libusb_check(self._library.libusb_interrupt_transfer(
            self._handle, self.endpoint, data, len(data), ctypes.byref(actual), timeout_ms),
            'read interrupt report')
        if not 0 < actual.value <= len(data):
            raise ScaleProtocolError(f'Invalid interrupt report length: {actual.value}')
        return bytes(data[:actual.value])

    def read(self, timeout_s=2.):
        if (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
                or not math.isfinite(timeout_s) or timeout_s <= 0
                or timeout_s > (2 ** 32 - 1) / 1000):
            raise ValueError('USB read timeout must be a positive finite duration')
        return decode_report(self._read_raw(max(1, math.ceil(timeout_s * 1000))))

    def discard_pending(self):
        # No host queue is synthesized. Drain immediately available transfers only.
        for count in range(256):
            try:
                self._read_raw(1)
            except ScaleTimeout:
                return count
        raise ScaleError('Could not drain DYMO interrupt reports within 256 transfers')
