"""M25-only USB identity, HID requests, and failure behavior without hardware."""
import ctypes
from dataclasses import replace
import errno
import os
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest

from efg.scale import (ScaleDevice, ScaleDisconnected, ScaleError,
                       ScalePermissionError, ScaleProtocolError)
import efg.scale_usb as usb


@pytest.fixture
def hardware(tmp_path, monkeypatch):
    """Synthetic sysfs plus fake character-device syscalls; never touch real USB."""
    sysfs = tmp_path / 'sys/class/hidraw'
    usb_device = tmp_path / 'sys/devices/usb10/10-2'
    interface = usb_device / '10-2:1.0'
    hid_device = interface / '0003:0922:8009.0007'
    hid_device.mkdir(parents=True)
    hid_entry = sysfs / 'hidraw7'
    hid_entry.mkdir(parents=True)
    (hid_entry / 'device').symlink_to(hid_device, target_is_directory=True)
    for filename, value in {'idVendor': '0922', 'idProduct': '8009', 'busnum': '10',
                            'devnum': '13', 'dev': '189:1164'}.items():
        (usb_device / filename).write_text(value)
    (interface / 'bInterfaceNumber').write_text('0a')
    (hid_device / 'uevent').write_text('HID_ID=0003:00000922:00008009\n')
    hid_path = tmp_path / 'dev/hidraw7'
    hid_path.parent.mkdir(parents=True)
    hid_path.touch()
    usb_root = tmp_path / 'dev/bus/usb'
    usb_path = usb_root / '010/013'
    usb_path.parent.mkdir(parents=True)
    usb_path.touch()
    device = ScaleDevice(str(hid_path), 'DYMO M25', '', '', 0x0922, 0x8009,
                         os.makedev(240, 7), 'dummy')
    nodes = {str(hid_path): SimpleNamespace(st_mode=stat.S_IFCHR | 0o660,
                                          st_rdev=device.device_number, st_dev=7, st_ino=31),
             str(usb_path): SimpleNamespace(st_mode=stat.S_IFCHR | 0o660,
                                          st_rdev=os.makedev(189, 1164), st_dev=7, st_ino=32)}
    original_stat, original_fstat = os.stat, os.fstat
    original_open, original_close = os.open, os.close
    fd = 123456789
    opened, closed, transfers = [], [], []
    def fake_stat(path, *args, **kwargs):
        if not isinstance(path, int) and str(path) in nodes:
            return nodes[str(path)]
        return original_stat(path, *args, **kwargs)
    def fake_open(path, flags, *args, **kwargs):
        if str(path) == str(usb_path):
            opened.append((str(path), flags))
            return fd
        return original_open(path, flags, *args, **kwargs)
    def fake_close(value):
        if value == fd:
            closed.append(value)
        else:
            original_close(value)
    def fake_control(*args):
        transfers.append(args)
        return b'\xfa' if args[-1] == 1 else b''
    monkeypatch.setattr(usb, '_SYSFS_ROOT', sysfs)
    monkeypatch.setattr(usb, '_USB_ROOT', usb_root)
    monkeypatch.setattr(usb, 'discover_scales', lambda: [device])
    monkeypatch.setattr(usb.os, 'stat', fake_stat)
    monkeypatch.setattr(usb.os, 'fstat', lambda value: nodes[str(usb_path)]
                        if value == fd else original_fstat(value))
    monkeypatch.setattr(usb.os, 'open', fake_open)
    monkeypatch.setattr(usb.os, 'close', fake_close)
    monkeypatch.setattr(usb, '_usb_control', fake_control)
    return SimpleNamespace(hid_path=str(hid_path), usb_path=str(usb_path), device=device,
                           usb_device=usb_device, interface=interface, hid_device=hid_device,
                           nodes=nodes, opened=opened, closed=closed, transfers=transfers, fd=fd)


def test_mapping_and_exact_get_set_requests(hardware):
    control = usb.DymoIdleControl(hardware.hid_path)
    assert control.hidraw_path == hardware.hid_path
    assert control.usb_path == hardware.usb_path
    assert control.interface == 10  # USB interface number is hexadecimal in sysfs.
    assert hardware.opened == []  # Construction only inspects identity.
    with control as same:
        assert same is control
        original = control.get_idle()
        assert original == 250
        control.set_idle(25)
        control.set_idle(original)
    assert hardware.transfers == [(hardware.fd, 0xA1, 0x02, 3, 10, 1),
                                  (hardware.fd, 0x21, 0x0A, (25 << 8) | 3, 10, 0),
                                  (hardware.fd, 0x21, 0x0A, (250 << 8) | 3, 10, 0)]
    assert hardware.opened[0][1] == os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW
    assert hardware.closed == [hardware.fd]
    control.close()
    assert hardware.closed == [hardware.fd]


@pytest.mark.parametrize('ticks', [0, 1, 25, 255])
def test_all_boundary_durations_are_encoded_without_reinterpretation(hardware, ticks):
    with usb.DymoIdleControl(hardware.hid_path) as control:
        control.get_idle()
        control.set_idle(ticks)
    assert hardware.transfers[-1][3] == (ticks << 8) | 3


@pytest.mark.parametrize('ticks', [-1, 256, 1.0, True, None, '25'])
def test_duration_must_be_integer_byte(hardware, ticks):
    with usb.DymoIdleControl(hardware.hid_path) as control:
        with pytest.raises(ValueError):
            control.set_idle(ticks)
    assert not hardware.transfers


def test_original_must_be_read_on_each_open_handle(hardware):
    control = usb.DymoIdleControl(hardware.hid_path)
    with control:
        with pytest.raises(ScaleError, match='original'):
            control.set_idle(25)
        control.get_idle()
    with control:
        with pytest.raises(ScaleError, match='original'):
            control.set_idle(25)
    assert len(hardware.transfers) == 1


def test_closed_and_double_open_rejected(hardware):
    control = usb.DymoIdleControl(hardware.hid_path)
    with pytest.raises(ScaleError, match='not open'):
        control.get_idle()
    with control:
        with pytest.raises(ScaleError, match='already open'):
            control.open()
    assert not hardware.transfers


@pytest.mark.parametrize('where', ['USB', 'HID', 'discovery'])
def test_wrong_ids_rejected_at_each_identity_source(hardware, monkeypatch, where):
    if where == 'USB':
        (hardware.usb_device / 'idProduct').write_text('800a')
    elif where == 'HID':
        (hardware.hid_device / 'uevent').write_text('HID_ID=0003:00000922:0000800a\n')
    else:
        monkeypatch.setattr(usb, 'discover_scales',
                            lambda: [replace(hardware.device, product_id=0x800a)])
    with pytest.raises(ScaleError):
        usb.DymoIdleControl(hardware.hid_path)
    assert not hardware.opened


@pytest.mark.parametrize('count', [0, 2])
def test_missing_or_ambiguous_hid_identity_rejected(hardware, monkeypatch, count):
    monkeypatch.setattr(usb, 'discover_scales', lambda: [hardware.device] * count)
    with pytest.raises(ScaleError, match=f'found {count}'):
        usb.DymoIdleControl(hardware.hid_path)


def test_ambiguous_interface_ancestors_rejected(hardware):
    (hardware.usb_device / 'bInterfaceNumber').write_text('00')
    with pytest.raises(ScaleError, match='interface ancestor, found 2'):
        usb.DymoIdleControl(hardware.hid_path)


@pytest.mark.parametrize(('where', 'value'), [('busnum', '0'), ('devnum', '128'),
                                            ('bInterfaceNumber', '100')])
def test_invalid_usb_address_rejected(hardware, where, value):
    parent = hardware.interface if where == 'bInterfaceNumber' else hardware.usb_device
    (parent / where).write_text(value)
    with pytest.raises(ScaleError, match='valid range'):
        usb.DymoIdleControl(hardware.hid_path)


def test_hidraw_reused_with_different_device_number_rejected(hardware):
    hardware.nodes[hardware.hid_path].st_rdev += 1
    with pytest.raises(ScaleError, match='identity mismatch'):
        usb.DymoIdleControl(hardware.hid_path)


def test_usb_regular_file_rejected(hardware):
    hardware.nodes[hardware.usb_path].st_mode = stat.S_IFREG | 0o660
    with pytest.raises(ScaleError, match='identity mismatch'):
        usb.DymoIdleControl(hardware.hid_path)


def test_change_before_open_rejected(hardware, monkeypatch):
    control = usb.DymoIdleControl(hardware.hid_path)
    changed = replace(control._identity, usb_sysfs_inode=999)
    monkeypatch.setattr(usb, '_identity', lambda path: changed)
    with pytest.raises(ScaleError, match='changed before USB open'):
        control.open()
    assert not hardware.opened


def test_change_during_open_closes_descriptor_without_request(hardware, monkeypatch):
    control = usb.DymoIdleControl(hardware.hid_path)
    values = iter([control._identity, replace(control._identity, usb_sysfs_inode=999)])
    monkeypatch.setattr(usb, '_identity', lambda path: next(values))
    with pytest.raises(ScaleError, match='changed during USB access'):
        control.open()
    assert hardware.closed == [hardware.fd]
    assert not hardware.transfers


@pytest.mark.parametrize('field', ['st_ino', 'st_rdev'])
def test_open_descriptor_must_match_current_device_node(hardware, monkeypatch, field):
    control = usb.DymoIdleControl(hardware.hid_path)
    opened_stat = SimpleNamespace(**vars(hardware.nodes[hardware.usb_path]))
    setattr(opened_stat, field, getattr(opened_stat, field) + 1)
    monkeypatch.setattr(usb.os, 'fstat', lambda fd: opened_stat)
    with pytest.raises(ScaleError, match='node changed during open'):
        control.open()
    assert hardware.closed == [hardware.fd]
    assert not hardware.transfers


def test_identity_checked_again_before_each_transfer(hardware, monkeypatch):
    with usb.DymoIdleControl(hardware.hid_path) as control:
        control.get_idle()
        monkeypatch.setattr(usb, '_identity', lambda path: replace(control._identity, interface=9))
        with pytest.raises(ScaleError, match='changed during USB access'):
            control.set_idle(25)
    assert len(hardware.transfers) == 1


def test_usb_permission_error_explains_distinction_from_hidraw(hardware, monkeypatch):
    control = usb.DymoIdleControl(hardware.hid_path)
    def denied(*args):
        raise PermissionError(errno.EACCES, 'denied')
    monkeypatch.setattr(usb.os, 'open', denied)
    with pytest.raises(ScalePermissionError, match='hidraw read permission'):
        control.open()
    assert not hardware.closed


@pytest.mark.parametrize(('code', 'error'), [(errno.EPIPE, ScaleProtocolError),
                                           (errno.ENODEV, ScaleDisconnected),
                                           (errno.EACCES, ScalePermissionError),
                                           (errno.EBUSY, ScaleError)])
def test_control_errors_are_actionable_and_never_trigger_blind_set(hardware, monkeypatch, code, error):
    def failed(*args):
        raise OSError(code, 'test failure')
    monkeypatch.setattr(usb, '_usb_control', failed)
    with usb.DymoIdleControl(hardware.hid_path) as control:
        with pytest.raises(error, match='GET_IDLE'):
            control.get_idle()
        with pytest.raises(ScaleError, match='original'):
            control.set_idle(25)


@pytest.mark.parametrize('payload', [b'', b'\0\0'])
def test_invalid_get_payload_does_not_allow_set(hardware, monkeypatch, payload):
    monkeypatch.setattr(usb, '_usb_control', lambda *args: payload)
    with usb.DymoIdleControl(hardware.hid_path) as control:
        with pytest.raises(ScaleProtocolError, match='expected 1'):
            control.get_idle()
        with pytest.raises(ScaleError, match='original'):
            control.set_idle(25)


def test_usbfs_struct_and_ioctl_use_kernel_layout(monkeypatch):
    def fake_ioctl(fd, request, transfer, mutate):
        assert (fd, request, mutate) == (12, usb._USBDEVFS_CONTROL, True)
        assert (transfer.bRequestType, transfer.bRequest, transfer.wValue,
                transfer.wIndex, transfer.wLength, transfer.timeout) == (0xA1, 2, 3, 7, 1, 1000)
        ctypes.cast(transfer.data, ctypes.POINTER(ctypes.c_uint8))[0] = 250
        return 1
    monkeypatch.setattr(usb.fcntl, 'ioctl', fake_ioctl)
    assert usb._usb_control(12, 0xA1, 2, 3, 7, 1) == b'\xfa'
    # Native alignment leaves data at offset 16 on 64-bit, 12 on 32-bit Linux.
    assert ctypes.sizeof(usb._ControlTransfer) == (24 if ctypes.sizeof(ctypes.c_void_p) == 8 else 16)
    assert usb._USBDEVFS_CONTROL & 0xffff == 0x5500


def test_set_control_transfer_has_no_data_buffer(monkeypatch):
    def fake_ioctl(fd, request, transfer, mutate):
        assert transfer.wLength == 0
        assert transfer.data is None
        return 0
    monkeypatch.setattr(usb.fcntl, 'ioctl', fake_ioctl)
    assert usb._usb_control(12, 0x21, 0x0A, (25 << 8) | 3, 7, 0) == b''


@pytest.mark.parametrize(('length', 'returned'), [(1, 0), (1, 2), (0, 1)])
def test_short_or_unexpected_usb_transfer_is_protocol_error(monkeypatch, length, returned):
    monkeypatch.setattr(usb.fcntl, 'ioctl', lambda *args: returned)
    with pytest.raises(ScaleProtocolError, match='expected'):
        usb._usb_control(12, 0xA1, 2, 3, 7, length)


class FakeLibusb:
    """Native call boundary with real ctypes buffers, no runtime/device use."""
    def __init__(self):
        self.calls = []
        self.fail = {}
        self.devices = (ctypes.c_void_p * 2)(42, None)
        self.vendor = 0x0922
        self.active = 1
        self.idle = 250
        self.reports = []

    def __getattr__(self, name):
        assert name.startswith('libusb_')
        suffix = name.removeprefix('libusb_')
        def call(*args):
            self.calls.append((suffix, args))
            if suffix in self.fail:
                return self.fail[suffix]
            if suffix == 'init':
                args[0]._obj.value = 1
            elif suffix == 'get_device_list':
                ctypes.cast(args[1], ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0] = self.devices
                return 1
            elif suffix == 'get_device_descriptor':
                args[1]._obj.idVendor, args[1]._obj.idProduct = self.vendor, 0x8009
            elif suffix == 'get_bus_number':
                return 10
            elif suffix == 'get_device_address':
                return 13
            elif suffix == 'get_device':
                return 42
            elif suffix == 'open':
                args[1]._obj.value = 2
            elif suffix == 'kernel_driver_active':
                return self.active
            elif suffix == 'control_transfer':
                handle, request_type, request, value, interface, data, length, timeout = args
                if request == 2:
                    data[0] = self.idle
                elif request == 0x0a:
                    self.idle = value >> 8
                else:
                    raise AssertionError('Unexpected control request')
                return length
            elif suffix == 'interrupt_transfer':
                if not self.reports:
                    return -7
                result, raw = self.reports.pop(0)
                args[4]._obj.value = len(raw)
                for index, value in enumerate(raw):
                    args[2][index] = value
                return result
            elif suffix in ('free_device_list', 'close', 'exit'):
                return None
            elif suffix not in ('detach_kernel_driver', 'attach_kernel_driver',
                                 'claim_interface', 'release_interface'):
                raise AssertionError(f'Unexpected native function {suffix}')
            return 0
        return call


@pytest.fixture
def exclusive(hardware, monkeypatch):
    endpoint = hardware.interface / 'ep_82'
    endpoint.mkdir()
    (endpoint / 'bEndpointAddress').write_text('82')
    (endpoint / 'bmAttributes').write_text('03')
    native = FakeLibusb()
    monkeypatch.setattr(usb, '_load_libusb', lambda: native)
    return hardware, native


def lifecycle(native):
    return [name for name, args in native.calls if name in
            ('init', 'open', 'detach_kernel_driver', 'claim_interface',
             'release_interface', 'attach_kernel_driver', 'close', 'exit')]


def test_exclusive_probe_reads_interrupt_and_restores_driver(exclusive):
    hardware, native = exclusive
    probe = usb.DymoUsbProbe()  # Autodiscover the sole M25.
    assert not native.calls
    with probe:
        assert probe.device == hardware.device
        assert probe.endpoint == 0x82
        assert probe.detached_driver and not probe.driver_restored
        assert probe.get_idle() == 250
        probe.set_idle(25)
        assert probe.get_idle() == 25
        native.reports.append((0, bytes.fromhex('030402006400')))
        sample = probe.read(.1)
        assert sample.weight_g == 100
        probe.set_idle(250)
    assert probe.driver_restored and probe.cleanup_errors == []
    assert lifecycle(native) == ['init', 'open', 'detach_kernel_driver', 'claim_interface',
                                  'release_interface', 'attach_kernel_driver', 'close', 'exit']
    controls = [args for name, args in native.calls if name == 'control_transfer']
    assert [(args[1], args[2], args[3], args[4], args[6]) for args in controls] == [
        (0xa1, 2, 3, 10, 1), (0x21, 0x0a, (25 << 8) | 3, 10, 0),
        (0xa1, 2, 3, 10, 1), (0x21, 0x0a, (250 << 8) | 3, 10, 0)]
    probe.close()
    assert lifecycle(native).count('close') == 1


def test_exclusive_probe_never_detaches_wrong_libusb_identity(exclusive):
    hardware, native = exclusive
    native.vendor = 0xffff
    with pytest.raises(ScaleError, match='selected DYMO M25'):
        usb.DymoUsbProbe(hardware.hid_path).open()
    assert lifecycle(native) == ['init', 'exit']
    assert 'free_device_list' in [name for name, _ in native.calls]


def test_exclusive_probe_without_bound_driver_does_not_attach_one(exclusive):
    hardware, native = exclusive
    native.active = 0
    with usb.DymoUsbProbe(hardware.hid_path) as probe:
        assert not probe.detached_driver
    assert lifecycle(native) == ['init', 'open', 'claim_interface', 'release_interface', 'close', 'exit']


@pytest.mark.parametrize(('operation', 'expected'), [
    ('get_device_list', ['init', 'exit']),
    ('open', ['init', 'open', 'exit']),
    ('detach_kernel_driver', ['init', 'open', 'detach_kernel_driver', 'close', 'exit']),
    ('claim_interface', ['init', 'open', 'detach_kernel_driver', 'claim_interface',
                         'attach_kernel_driver', 'close', 'exit']),
])
def test_exclusive_open_failure_unwinds_every_completed_step(exclusive, operation, expected):
    hardware, native = exclusive
    native.fail[operation] = -6
    with pytest.raises(ScaleError):
        usb.DymoUsbProbe(hardware.hid_path).open()
    assert lifecycle(native) == expected


def test_exclusive_get_idle_stall_restores_driver_without_setting_idle(exclusive):
    hardware, native = exclusive
    native.fail['control_transfer'] = -9
    probe = usb.DymoUsbProbe(hardware.hid_path)
    with pytest.raises(ScaleProtocolError, match='stalled'):
        with probe:
            probe.get_idle()
    controls = [args for name, args in native.calls if name == 'control_transfer']
    assert len(controls) == 1 and controls[0][2] == 2
    assert probe.driver_restored


def test_exclusive_release_failure_still_attempts_attach_close_exit(exclusive):
    hardware, native = exclusive
    native.fail['release_interface'] = -1
    probe = usb.DymoUsbProbe(hardware.hid_path)
    with pytest.raises(ScaleError, match='cleanup incomplete'):
        with probe:
            pass
    assert lifecycle(native)[-4:] == ['release_interface', 'attach_kernel_driver', 'close', 'exit']
    assert probe.driver_restored
    assert len(probe.cleanup_errors) == 1


def test_exclusive_attach_failure_is_visible_with_cleanup_and_original_error(exclusive):
    hardware, native = exclusive
    native.fail['attach_kernel_driver'] = -1
    probe = usb.DymoUsbProbe(hardware.hid_path)
    with pytest.raises(ScaleError, match='original failure; USB cleanup also failed'):
        with probe:
            raise RuntimeError('original failure')
    assert not probe.driver_restored and probe.cleanup_errors
    assert lifecycle(native)[-2:] == ['close', 'exit']


def test_exclusive_handles_hidraw_removal_but_rejects_usb_identity_change(exclusive, monkeypatch):
    hardware, native = exclusive
    with usb.DymoUsbProbe(hardware.hid_path) as probe:
        # HID sysfs intentionally disappears after detach; it is not consulted.
        monkeypatch.setattr(usb, '_identity', lambda path: pytest.fail('HID identity reused after detach'))
        assert probe.get_idle() == 250
        hardware.nodes[hardware.usb_path].st_ino += 1
        with pytest.raises(ScaleError, match='identity changed'):
            probe.get_idle()
    assert probe.driver_restored


def test_exclusive_interrupt_timeout_and_bounded_queue_drain(exclusive):
    hardware, native = exclusive
    with usb.DymoUsbProbe(hardware.hid_path) as probe:
        with pytest.raises(usb.ScaleTimeout):
            probe.read(.1)
        native.reports.extend([(0, bytes.fromhex('030402006400'))] * 2)
        assert probe.discard_pending() == 2
        native.reports.extend([(0, bytes.fromhex('030402006400'))] * 256)
        with pytest.raises(ScaleError, match='256 transfers'):
            probe.discard_pending()


@pytest.mark.parametrize('timeout', [0, -1, True, float('inf'), float('nan')])
def test_exclusive_rejects_invalid_timeout_without_transfer(exclusive, timeout):
    hardware, native = exclusive
    with usb.DymoUsbProbe(hardware.hid_path) as probe:
        with pytest.raises(ValueError):
            probe.read(timeout)
    assert not [name for name, _ in native.calls if name == 'interrupt_transfer']


@pytest.mark.parametrize('operation', ['control', 'interrupt'])
def test_exclusive_partial_transfers_do_not_become_measurements(exclusive, operation):
    hardware, native = exclusive
    with usb.DymoUsbProbe(hardware.hid_path) as probe:
        if operation == 'control':
            native.fail['control_transfer'] = 0
            with pytest.raises(ScaleProtocolError, match='expected 1'):
                probe.get_idle()
        else:
            native.reports.append((0, b'\x03\x04'))
            with pytest.raises(ScaleProtocolError):
                probe.read(.1)
