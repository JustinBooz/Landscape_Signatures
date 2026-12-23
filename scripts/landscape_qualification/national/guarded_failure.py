"""Linux failure-reporting candidate: pinned output, bounded reporting, fail closed.

This is separate from the previously executed measurement instrument. It does
not implement a resource watchdog; call its terminal functions from a watchdog
or outer exception handler. No measurement or model-loading code is included.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import threading
import uuid


class OutputIdentityChanged(RuntimeError):
    pass


def _mount_id(fd: int) -> int:
    for line in Path(f'/proc/self/fdinfo/{fd}').read_text().splitlines():
        if line.startswith('mnt_id:'):
            return int(line.split()[1])
    raise RuntimeError('Linux mount identity unavailable; refuse output writes')


def _identity(fd: int) -> tuple[int, int, int]:
    stat = os.fstat(fd)
    return stat.st_dev, stat.st_ino, _mount_id(fd)


class PinnedReportDirectory:
    """Pin an existing directory before work; never recreate a missing path.

    Directory device/inode/mount ID are bound at construction. Descriptor-
    relative writes target the original directory even if its pathname changes
    after validation. A symlink at the final path component is refused.
    """
    def __init__(self, path: str | Path):
        self.path = Path(os.path.abspath(path))
        self._lock = threading.Lock()
        self._fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            self.expected = _identity(self._fd)
        except BaseException:
            os.close(self._fd)
            self._fd = None
            raise

    def clone(self) -> 'PinnedReportDirectory':
        """A reporting thread owns its own FD, unaffected by caller close/reuse."""
        with self._lock:
            if self._fd is None:
                raise ValueError('Report directory is closed')
            new = object.__new__(PinnedReportDirectory)
            new.path, new.expected = self.path, self.expected
            new._lock, new._fd = threading.Lock(), os.dup(self._fd)
            return new

    def close(self) -> None:
        with self._lock:
            fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _assert_current(self) -> None:
        if self._fd is None or _identity(self._fd) != self.expected:
            raise OutputIdentityChanged('Pinned output descriptor changed')
        probe = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            if _identity(probe) != self.expected:
                raise OutputIdentityChanged('Output directory or mount changed')
        finally:
            os.close(probe)

    def write_json(self, name: str, value: object) -> None:
        """Small atomic report, relative to the pinned directory only.

        A late replacement can invalidate the pathname check but cannot redirect
        descriptor-relative writes to the replacement. No path-based fallback.
        This method may block on a failed filesystem; terminal callers use the
        bounded reporting worker below, never await it without a deadline.
        """
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*\.json', name):
            raise ValueError('Report name must be a JSON basename')
        data = (json.dumps(value, allow_nan=False) + '\n').encode()
        if len(data) > 1 << 20:
            raise ValueError('Failure report exceeds 1 MiB')
        self._assert_current()
        temp = f'.{name}.{uuid.uuid4().hex}.tmp'
        fd = None
        created = False
        try:
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                         0o600, dir_fd=self._fd)
            created = True
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError('Short failure-report write')
                view = view[written:]
            os.fsync(fd)
            os.close(fd); fd = None
            self._assert_current()
            os.replace(temp, name, src_dir_fd=self._fd, dst_dir_fd=self._fd)
            created = False
            os.fsync(self._fd)
        finally:
            if fd is not None:
                os.close(fd)
            if created:
                try:
                    os.unlink(temp, dir_fd=self._fd)
                except OSError:
                    pass


@dataclass(frozen=True)
class ReportAttempt:
    status: str
    reporting_error_type: str | None = None


def best_effort_failure_report(sink: PinnedReportDirectory, error: BaseException,
                               phase: str, *, timeout_s: float = 0.1) -> ReportAttempt:
    """Never raise; cap reporting wait at 0.25 s, including blocked filesystem I/O.

    The reporter is a daemon holding a duplicate pinned descriptor. A timed-out
    outer handler may leave that reporter pending until process exit; it cannot
    redirect writes to a replacement path. A watchdog always exits next.
    """
    try:
        wait = min(0.25, max(0.0, float(timeout_s)))
        if wait != wait:  # NaN
            wait = 0.1
        done = threading.Event()
        result = []

        def report():
            try:
                # Clone inside the bounded worker too: descriptor/lock failure
                # must not block the terminal caller before its deadline starts.
                with sink.clone() as worker_sink:
                    worker_sink.write_json('failure.json',
                        dict(status='failed_closed', phase=phase, error=repr(error)))
                result.append(ReportAttempt('written'))
            except BaseException as report_error:
                result.append(ReportAttempt('report_failed', type(report_error).__name__))
            finally:
                done.set()

        thread = threading.Thread(target=report, daemon=True, name='bounded-failure-reporter')
        thread.start()
        if not done.wait(wait):
            return ReportAttempt('report_timeout')
        return result[0]
    except BaseException as report_error:
        return ReportAttempt('report_failed', type(report_error).__name__)


def fatal_guard_failure(sink: PinnedReportDirectory, error: BaseException,
                        phase: str, *, timeout_s: float = 0.1) -> None:
    """For a watchdog thread: always terminate the entire process with code 70."""
    try:
        best_effort_failure_report(sink, error, phase, timeout_s=timeout_s)
    finally:
        os._exit(70)


def propagate_guard_failure(sink: PinnedReportDirectory, error: BaseException,
                            phase: str, *, timeout_s: float = 0.1) -> None:
    """For an outer exception handler: preserve the original exception object."""
    try:
        best_effort_failure_report(sink, error, phase, timeout_s=timeout_s)
    finally:
        raise error
