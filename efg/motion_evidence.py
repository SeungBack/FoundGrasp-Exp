"""Bounded read-only xArm evidence; never changes motion or controller settings.

The SDK already receives these reports. The callback copies values to memory;
it performs no queries, file writes, motion commands, or deliberate waits.
Host callback time is not a controller timestamp. Cached speed/effort values
can belong to a different report than callback joints/pose (SDK 1.18.4 parses
rich-report speed fields after invoking the normal-report callback).
Rich-report joint/TCP fields are controller targets, not encoder feedback.
Explicit boundary snapshots query feedback separately, outside the callback.
"""
from collections import deque
from dataclasses import asdict
import math
from numbers import Integral, Real
import threading
import time


def _plain(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return repr(value)[:300]


def _cached(arm, name):
    try:
        return _plain(getattr(arm, name))
    except Exception as exc:
        return {'unavailable': f'{type(exc).__name__}: {exc}'}


def _vector(value, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    if not all(isinstance(item, Real) and math.isfinite(item) for item in value):
        return None
    return [float(item) for item in value]


class MotionEvidence:
    def __init__(self, arm, *, report_capacity=4096, event_capacity=1024):
        self.arm = arm
        self._reports = deque(maxlen=report_capacity)
        self._events = deque(maxlen=event_capacity)
        self._lock = threading.Lock()
        self._registered = False
        self._closed = False
        self._callback_failures = 0
        self._registration_error = None
        self._readbacks = {}
        self.begin('connection')

    def settings(self):
        names = ('version_number', 'default_is_radian', 'mode',
                 'tcp_offset', 'tcp_load', 'collision_sensitivity',
                 'gravity_direction', 'tcp_jerk', 'tcp_speed_limit', 'tcp_acc_limit',
                 'joint_jerk', 'joint_speed_limit', 'joint_acc_limit')
        return {'source': 'SDK report cache; not independently verified configuration',
                'host_monotonic_s': time.monotonic(),
                'values': {name: _cached(self.arm, name) for name in names},
                'connection_readbacks': dict(self._readbacks)}

    def start(self):
        # Two read-only requests once per connection, before any task motion.
        # Unsupported/failed replies remain evidence; they never block motion.
        for name in ('get_allow_approx_motion', 'get_report_tau_or_i'):
            started = time.monotonic()
            try:
                read = getattr(self.arm, name, None)
                reply = read() if callable(read) else 'API unavailable'
                result = {'reply': _plain(reply)}
            except Exception as exc:
                result = {'error': f'{type(exc).__name__}: {exc}'}
            self._readbacks[name] = dict(result, host_monotonic_s=started)
        try:
            self._registered = self.arm.register_report_callback(
                self._report, report_cartesian=True, report_joints=True,
                report_state=True, report_error_code=True, report_warn_code=True,
                report_mtable=False, report_mtbrake=False, report_cmd_num=True) is True
            if not self._registered:
                self._registration_error = 'SDK report callback registration declined'
        except Exception as exc:
            self._registration_error = f'{type(exc).__name__}: {exc}'

    def begin(self, label):
        settings = self.settings()
        with self._lock:
            self._reports.clear()
            self._events.clear()
            self._report_count = self._event_count = 0
            self._callback_failures = 0
            self._started = time.monotonic()
            self._wall_started = time.time()
            self._phase = str(label)
            self._settings = settings
        self.mark('cycle_begin', label=str(label))

    def _report(self, data):
        if self._closed:
            return
        try:
            received = time.monotonic()
            joints = _vector(data.get('joints'), 7)
            pose = _vector(data.get('cartesian'), 6)
            row = dict(host_monotonic_s=received, joints=joints, tcp=pose,
                       state=_plain(data.get('state')), error=_plain(data.get('error_code')),
                       warning=_plain(data.get('warn_code')), pending=_plain(data.get('cmdnum')),
                       cached_joint_speed=_vector(_cached(self.arm, 'realtime_joint_speeds'), 7),
                       cached_joint_effort=_vector(_cached(self.arm, 'joints_torque'), 7))
            with self._lock:
                row['phase'] = self._phase
                self._reports.append(row)
                self._report_count += 1
        except Exception:
            with self._lock:
                self._callback_failures += 1

    def mark(self, event, **details):
        row = dict(event=str(event), host_monotonic_s=time.monotonic(), **_plain(details))
        with self._lock:
            if event == 'phase':
                self._phase = str(details.get('name', self._phase))
            row['phase'] = self._phase
            self._events.append(row)
            self._event_count += 1

    def native_command(self, command, check_type, started, code, error=None):
        self.mark('native_check' if check_type else 'native_submit',
                  command=asdict(command), only_check_type=check_type,
                  submitted_host_monotonic_s=started, code=_plain(code),
                  only_check_result=(_cached(self.arm, 'only_check_result')
                                     if check_type else None), exception=error)

    def snapshot(self, *, include_samples=True, max_samples=None):
        settings_end = self.settings()
        with self._lock:
            reports, events = list(self._reports), list(self._events)
            result = dict(schema_version=1, clock='host monotonic seconds; callback receipt time',
                          started_host_monotonic_s=self._started,
                          started_unix_s=self._wall_started,
                          registered=self._registered, registration_error=self._registration_error,
                          callback_failures=self._callback_failures,
                          reports_seen=self._report_count, reports_retained=len(reports),
                          reports_overwritten=self._report_count - len(reports),
                          events_seen=self._event_count,
                          events_overwritten=self._event_count - len(events),
                          settings_begin=self._settings, settings_end=settings_end, events=events)
        radians = result['settings_begin']['values'].get('default_is_radian')
        factor = 180. / math.pi if radians is True else 1. if radians is False else None
        peak = [0.] * 7 if factor is not None else None
        intervals = []
        joint_intervals = 0
        for before, after in zip(reports, reports[1:]):
            dt = after['host_monotonic_s'] - before['host_monotonic_s']
            if dt > 0:
                intervals.append(dt)
                if peak is not None and before['joints'] is not None and after['joints'] is not None:
                    joint_intervals += 1
                    peak = [max(old, abs(b - a) * factor / dt)
                            for old, a, b in zip(peak, before['joints'], after['joints'])]
        report_errors = {row['error'] for row in reports
                         if isinstance(row['error'], int) and row['error'] != 0}
        # A fault query can complete between callbacks and the final snapshot.
        # Native preflight rejections are planning results, not actual faults.
        query_errors = {row['error'] for row in events
                        if row['event'] == 'controller_fault'
                        and row.get('source') == 'post_fault_controller_query'
                        and isinstance(row.get('error'), int) and row['error'] != 0}
        result['summary'] = dict(
            max_callback_interval_s=max(intervals) if intervals else None,
            min_callback_interval_s=min(intervals) if intervals else None,
            joint_intervals_used=joint_intervals,
            max_joint_interval_average_deg_s=peak if joint_intervals else None,
            velocity_meaning='Finite differences over host callback intervals; not instantaneous '
                             'encoder velocity. The report contains controller target positions; '
                             'callback scheduling can distort these estimates.',
            error_codes=sorted(report_errors | query_errors),
            report_error_codes=sorted(report_errors),
            query_error_codes=sorted(query_errors))
        result['signal_semantics'] = dict(
            samples_joints_tcp='Controller target/reference fields from the SDK report cache; '
                               'not proof of physical arrival or physical distance traveled.',
            joint_feedback_events='Explicit get_joint_states encoder feedback; TCP is controller '
                                  'FK of those joint angles. Sequential queries have host time bounds.',
            effort='Native SDK values, not independently calibrated contact force.')
        result['units'] = dict(joints='radians' if radians is True else 'degrees' if radians is False else 'unknown',
                               tcp='mm plus the same angular unit as joints',
                               cached_joint_speed='joint angular unit/s; cache may be from another report',
                               cached_joint_effort='native SDK values; get_report_tau_or_i reply 0=torque, '
                                                   '1=current. Units/scaling not asserted here')
        if not include_samples:
            samples = []
        elif max_samples is not None and 2 <= max_samples < len(reports):
            samples = [reports[round(i * (len(reports) - 1) / (max_samples - 1))]
                       for i in range(max_samples)]
        else:
            samples = reports
        result['sample_selection'] = dict(
            method='all_retained' if len(samples) == len(reports) else 'uniform_index_including_endpoints'
                   if samples else 'omitted', saved=len(samples), available=len(reports))
        result['samples'] = samples
        result['limitations'] = ('No report packet sequence/controller timestamps; callback report pose/joints '
                                 'and SDK cached speed/effort are not guaranteed synchronous. Bounded ring '
                                 'and optional sample reduction can omit a short transient. Native check '
                                 'acceptance is not proof that the executed trajectory is feasible.')
        return result

    def close(self):
        self._closed = True
        if self._registered:
            try:
                self.arm.release_report_callback(self._report)
            finally:
                self._registered = False


def _recorder(arm):
    value = getattr(arm, '__dict__', {}).get('_efg_motion_evidence')
    return value if isinstance(value, MotionEvidence) else None


def attach_motion_evidence(arm):
    """Best-effort attachment, without changing SDK settings or task behavior."""
    recorder = MotionEvidence(arm)
    arm._efg_motion_evidence = recorder
    recorder.start()
    return recorder


def begin_motion_evidence(robot, label='cycle'):
    try:
        recorder = _recorder(robot.arm)
        if recorder is not None:
            recorder.begin(label)
    except Exception:
        pass


def mark_motion_evidence(robot, event, **details):
    try:
        recorder = _recorder(robot.arm)
        if recorder is not None:
            recorder.mark(event, **details)
    except Exception:
        pass


def record_feedback_snapshot(robot, label, *, record=None):
    """Compare reference and encoder state at a boundary; diagnostic only.

    get_servo_angle() defaults to the controller reference. get_joint_states()
    queries encoder feedback without overwriting the SDK's reference-angle
    cache (get_servo_angle(is_real=True) would overwrite that shared cache).
    No fallback substitutes reference values when feedback is unavailable.
    A read failure is recorded and must not replace the original motion fault.
    """
    recorder = _recorder(robot.arm)
    if recorder is None:
        return None
    arm = robot.arm
    result = dict(label=str(label), host_started_s=time.monotonic(),
                  source='get_joint_states(num=3) + controller FK; read-only',
                  units='joint rad, rad/s, native effort; TCP mm/rad',
                  meaning='Sequential boundary observation; not the exact fault instant '
                          'and not a calibrated force or contact detector')

    def vector_reply(reply, length, name):
        if not isinstance(reply, (tuple, list)) or len(reply) != 2:
            raise ValueError(f'{name}: malformed reply')
        code, values = reply
        vector = _vector(values, length)
        if type(code) is not int or code != 0 or vector is None:
            raise ValueError(f'{name}: invalid data (code={code})')
        return vector

    try:
        reply = arm.get_joint_states(is_radian=True, num=3)
        result['feedback_received_host_s'] = time.monotonic()
        # Malformed/nonfinite replies remain JSON-safe evidence.
        result['feedback_reply'] = repr(reply)[:1000]
        if (not isinstance(reply, (tuple, list)) or len(reply) != 2
                or type(reply[0]) is not int or reply[0] != 0
                or not isinstance(reply[1], (tuple, list)) or len(reply[1]) != 3):
            raise ValueError('get_joint_states: unsuccessful or malformed reply')
        for name, values in zip(('joints_rad', 'velocity_rad_s', 'effort_native'), reply[1]):
            vector = _vector(values, 7)
            if vector is None:
                raise ValueError(f'get_joint_states: invalid {name}')
            result[name] = vector
        result['reference_joints_rad'] = vector_reply(
            arm.get_servo_angle(is_radian=True, is_real=False), 7, 'reference joints')
        result['reference_minus_feedback_deg'] = [
            math.degrees(reference - actual)
            for reference, actual in zip(result['reference_joints_rad'], result['joints_rad'])]
        result['controller_tcp_mm_rad'] = vector_reply(
            arm.get_position(is_radian=True), 6, 'controller TCP')
        result['feedback_fk_tcp_mm_rad'] = vector_reply(arm.get_forward_kinematics(
            result['joints_rad'], input_is_radian=True, return_is_radian=True), 6, 'feedback FK')
        result['controller_minus_feedback_xyz_mm'] = [
            reference - actual for reference, actual in zip(
                result['controller_tcp_mm_rad'][:3], result['feedback_fk_tcp_mm_rad'][:3])]
    except Exception as exc:
        result['unavailable'] = f'{type(exc).__name__}: {exc}'
    result['host_finished_s'] = time.monotonic()
    # Keep diagnostics optional even if the recorder itself fails.
    try:
        recorder.mark('joint_feedback', **result)
        if record is not None:
            record['joint_feedback'] = result
    except Exception:
        pass
    return result


def snapshot_motion_evidence(robot, **kwargs):
    try:
        recorder = _recorder(robot.arm)
        return recorder.snapshot(**kwargs) if recorder is not None else {'unavailable': 'not attached'}
    except Exception as exc:
        return {'unavailable': f'{type(exc).__name__}: {exc}'}


def record_native_command(arm, command, check_type, started, code, error=None):
    try:
        recorder = _recorder(arm)
        if recorder is not None:
            recorder.native_command(command, check_type, started, code, error)
    except Exception:
        pass
