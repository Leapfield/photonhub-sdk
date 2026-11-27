"""One local run at a time in an output directory.

``run_local`` writes ``sim.json`` (and ``client.json``) into the caller's
``output_dir``, and the solver writes its monitor files and, last,
``manifest.json`` there. Two runs given one directory overwrite each other's
input and results, so either can come back with the other's data.
:func:`claim` gives one run the directory for its whole length and refuses a
second one at once. Nothing an earlier run left there is removed: a run
stopped early in a reused directory leaves the earlier results beside its own
``sim.json``, and :class:`~photonhub.RunResult` refuses that pair, since the
manifest records the digest of the input the solver ran.

The claim is a lock on :data:`LOCK_FILE` inside the directory (``flock`` on
POSIX, ``msvcrt.locking`` on Windows) plus a set of the directories this
process is running in, since a network file system's emulated lock does not
conflict within one process. The operating system drops the lock when its
process ends, however it ends, so a file left behind by a killed run never
blocks the next one; a run that ends normally removes the file. On a file
system that cannot lock files the claim warns and holds only within this
process.
"""

import errno
import json
import os
import socket
import threading
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from .._compat import caller_stacklevel
from .phsolver import SolverRunError

#: The lock file a running local run keeps in its output directory.
LOCK_FILE = ".photonhub-run.lock"

_HELD: set = set()
_HELD_GUARD = threading.Lock()
_ATTEMPTS = 8
# A lock another process holds. EACCES is how fcntl locks say so on some
# systems; flock gives EWOULDBLOCK (EAGAIN on Linux).
_HELD_ELSEWHERE = {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}


def _directory_key(directory: Path) -> tuple:
    """What names this directory however its path is spelled (a symlink, a
    relative path, another letter case on a case-insensitive disk)."""
    st = directory.stat()
    if st.st_ino:
        return ("inode", st.st_dev, st.st_ino)
    return ("path", os.path.normcase(str(directory.resolve())))


def _in_use(directory: Path, holder: str) -> SolverRunError:
    return SolverRunError(
        f"output_dir {directory} is in use by another run ({holder}). Two runs "
        "in one directory overwrite each other's sim.json and results, so this "
        "run did not start. Give it another output_dir, or wait for that run "
        "to finish.")


def _holder(fd: int) -> str:
    """The process the lock file names, for the refusal; best effort."""
    try:
        text = os.pread(fd, 256, 0) if hasattr(os, "pread") else b""
        record = json.loads(text.decode("utf-8")) if text else {}
        pid, host = int(record["pid"]), str(record["host"])
    except (OSError, ValueError, KeyError, TypeError, UnicodeDecodeError):
        return "another process"
    return f"process {pid} on {host}" if host != socket.gethostname() else f"process {pid}"


def _try_lock(fd: int) -> Optional[OSError]:
    """Lock ``fd`` without waiting; the OSError when it cannot be locked."""
    try:
        if os.name == "nt":                          # pragma: no cover - Windows
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        return exc
    return None


def _unlock_and_remove(fd: int, path: Path) -> None:
    if os.name == "nt":                              # pragma: no cover - Windows
        import msvcrt
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        os.close(fd)
        try:
            # Refused while another process has it open, which is then its
            # lock to keep.
            path.unlink()
        except OSError:
            pass
        return
    # Remove the name while still holding the lock, then close (which drops
    # it): a run that opened the old file meanwhile sees, once it locks it,
    # that the name no longer leads there and starts again.
    try:
        if _same_file(fd, path):
            path.unlink()
    except OSError:
        pass
    os.close(fd)


def _same_file(fd: int, path: Path) -> bool:
    try:
        st = os.stat(path, follow_symlinks=False)
    except OSError:
        return False
    own = os.fstat(fd)
    return (st.st_dev, st.st_ino) == (own.st_dev, own.st_ino)


def _lock_directory(directory: Path) -> Optional[int]:
    """The descriptor holding the directory's lock file locked, or None on a
    file system that cannot lock (after a warning). Raises SolverRunError
    when another process holds it."""
    path = directory / LOCK_FILE
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    for _ in range(_ATTEMPTS):
        fd = os.open(path, flags, 0o644)
        failure = _try_lock(fd)
        if failure is not None:
            if failure.errno in _HELD_ELSEWHERE or os.name == "nt":
                holder = _holder(fd)
                os.close(fd)
                raise _in_use(directory, holder) from failure
            os.close(fd)
            warnings.warn(
                f"output_dir {directory}: its file system does not lock files "
                f"({failure.strerror}); make sure no other run uses this "
                "directory at the same time", UserWarning,
                stacklevel=caller_stacklevel())
            return None
        if os.name != "nt" and not _same_file(fd, path):
            os.close(fd)        # a finishing run removed it after we opened it
            continue
        try:
            os.ftruncate(fd, 0)
            record = {"pid": os.getpid(), "host": socket.gethostname()}
            os.write(fd, json.dumps(record).encode("utf-8"))
        except OSError:
            pass                # who holds it is only for the message
        return fd
    raise SolverRunError(
        f"could not lock output_dir {directory}: its lock file {LOCK_FILE} kept "
        "being replaced. Give this run another output_dir.")


@contextmanager
def claim(directory: Path) -> Iterator[None]:
    """Hold ``directory`` for one run: refuse at once, with
    :class:`SolverRunError`, when another run in this process or another one
    holds it, and release it on every way out (a result, an error, a timeout,
    a KeyboardInterrupt). ``directory`` must exist."""
    key = _directory_key(directory)
    with _HELD_GUARD:
        if key in _HELD:
            raise _in_use(directory, "in this process")
        _HELD.add(key)
    try:
        fd = _lock_directory(directory)
        try:
            yield
        finally:
            if fd is not None:
                _unlock_and_remove(fd, directory / LOCK_FILE)
    finally:
        with _HELD_GUARD:
            _HELD.discard(key)
