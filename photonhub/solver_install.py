"""Install, record and locate a managed ``phsolver``.

The engine is a separate, invitation-gated download: `pip install photonhub`
gives you the client, and one command gives you the solver it drives. This
module is what that command is made of, and it deliberately uses the standard
library only, because the machines that need it most are headless: an SSH
session, a build server, a cluster node with no browser and no package manager.

Two ways in, and both end at the same place:

* ``install_archive`` / ``install_url`` unpack a release archive into a managed
  directory under :func:`solver_home` and record it.
* ``link_solver`` records a solver the user already has, unpacked wherever they
  like, without copying it.

"Record" means a small JSON pointer file rather than a symlink: it works the
same on Windows, it can point outside the managed root, and it carries the
provenance the archive shipped with, so ``which-solver`` can explain where a
binary came from. :func:`installed_solver` reads it, and ``find_solver``
consults that between ``$PHOTONHUB_SOLVER`` and ``PATH``. An explicit install
beats a stray binary on the path, and the environment variable still beats
everything.
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Optional, Union

from ._env import env
from ._folders import PARENT_MODE, make_folders

__all__ = [
    "SolverInstallError",
    "solver_home",
    "installed_solver",
    "installed_record",
    "stale_record",
    "writable_by_others",
    "install_archive",
    "install_url",
    "link_solver",
    "uninstall",
]

# Ceilings for a hostile or truncated archive. The real payload is under a
# megabyte; these are three orders of magnitude of headroom, not a fit.
_MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024
_MAX_EXPANDED_BYTES = 512 * 1024 * 1024
_MAX_MEMBERS = 512
_COPY_CHUNK = 1 << 20

#: Modes the installer creates folders and files in the solver home with.
#: None has a group or other write bit, so whatever the umask (0002 on many
#: Linux systems) nobody else can write there, and the umask can only make
#: them stricter: whoever can write there decides which binary the client
#: runs. Nothing is chmod-ed after it is made.
_FOLDER_MODE = PARENT_MODE
_FILE_MODE = 0o644
_EXECUTABLE_MODE = 0o755
_OTHERS_WRITE = stat.S_IWGRP | stat.S_IWOTH
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
#: What the installer keeps in the solver home, besides ``versions/``. The
#: terms record is written by ``photonhub upgrade`` (``_upgrade.TERMS_RECORD``).
_HOME_FILES = ("current.json", "terms.json")
#: How deep the tightening walks into ``versions/``; an install is a few
#: levels deep.
_MAX_TIGHTEN_DEPTH = 32

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
# One directory-name component taken from provenance.json (version, git_sha).
# Letters, digits and ``. _ + -`` only, so it can never carry a separator, a
# drive or a root; ``.`` and ``..`` are refused separately.
_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9._+-]+")


class SolverInstallError(RuntimeError):
    """A solver could not be downloaded, verified, unpacked or recorded."""


def solver_home() -> Path:
    """Directory holding managed solver installs and the pointer file.

    ``$PHOTONHUB_SOLVER_HOME`` overrides it, for a per-project install or a
    home directory on another disk; a relative value is taken from the current
    directory and made absolute. The directory, and the pointer file in it,
    must be writable only by you: whoever can write to them decides which
    binary your client runs, so do not point this at a group-writable shared
    directory. The installer creates what it puts there writable only by
    you, whatever the umask. Each install, link or ``photonhub upgrade`` also
    takes write permission for the group and others away from the home, its
    ``current.json`` and ``terms.json`` and everything under ``versions/``,
    for what you own, so a home a client before 0.1.9 left group-writable is
    closed again; with the default home, its parent ``~/.cache/photonhub``
    too. That holds for a home set with ``$PHOTONHUB_SOLVER_HOME`` as well.
    ``photonhub which-solver`` warns when it finds the home, the pointer or
    the default home's parent writable by others (:func:`writable_by_others`),
    for instance a home that is a link, which is never changed.
    """
    override = env("SOLVER_HOME")
    if override:
        return Path(os.path.abspath(Path(override).expanduser()))
    return Path.home() / ".cache" / "photonhub" / "solver"


def _default_home() -> bool:
    """Whether the solver home is the default ``~/.cache/photonhub/solver``,
    whose parent PhotonHub makes too."""
    return not env("SOLVER_HOME")


def writable_by_others() -> list:
    """The solver home and pointer file, if either is group- or world-writable,
    and, for the default home, its parent ``~/.cache/photonhub``: whoever can
    write there can put another folder in the home's place.

    POSIX only; on Windows access control lists decide this and the list is
    always empty. Missing paths are skipped.
    """
    if os.name != "posix":
        return []
    found = []
    home = solver_home()
    parent = [home.parent] if _default_home() else []
    for path in (*parent, home, _pointer_path()):
        try:
            mode = path.stat().st_mode
        except OSError:
            continue
        if mode & (stat.S_IWGRP | stat.S_IWOTH):
            found.append(path)
    return found


def _make_folder(path: Path) -> None:
    """``mkdir -p path``, each folder it makes with mode 0o755 under the
    umask, so none is writable by others (:func:`_folders.make_folders`)."""
    make_folders(path, _FOLDER_MODE)


def _create(path: Path, mode: int) -> int:
    """A descriptor on a new file at ``path``, for writing, made with ``mode``
    under the umask. Anything already there, a link included, is refused
    (:class:`FileExistsError`)."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_BINARY
    return os.open(path, flags, mode)


def _write_file(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` atomically, made with mode 0o644 under
    the umask, so never writable by others."""
    tmp = path.with_name(path.name + ".tmp")
    # One left by an interrupted write keeps its own mode, and could be a
    # link: start from a new file, created exclusively so none is followed.
    tmp.unlink(missing_ok=True)
    with os.fdopen(_create(tmp, _FILE_MODE), "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(tmp, path)


#: Whether this system can walk a tree through folder descriptors (read at
#: import, as ``os.fwalk`` does).
_DESCRIPTOR_WALK = (os.name == "posix" and {os.open, os.stat} <= os.supports_dir_fd
                    and os.scandir in os.supports_fd)


def _owned(info: os.stat_result, *, folder: bool) -> bool:
    """A folder, or a regular file with no other name, the current user owns.

    A file with a second hard link may be one outside the home as well, so it
    is left alone."""
    if info.st_uid != os.geteuid():
        return False
    if folder:
        return stat.S_ISDIR(info.st_mode)
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


def _open_owned(name: Union[str, Path], *, dir_fd: Optional[int],
                folder: bool) -> Optional[int]:
    """A descriptor on ``name`` (relative to ``dir_fd`` when given) when it is
    an entry :func:`_owned` accepts, opened without following a link and
    checked to be the entry looked at; ``None`` otherwise."""
    try:
        before = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except (OSError, ValueError):
        return None
    if not _owned(before, folder=folder):
        return None
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if folder:
        flags |= os.O_DIRECTORY
    try:
        descriptor = os.open(name, flags, dir_fd=dir_fd)
    except (OSError, ValueError):
        return None
    try:
        found = os.fstat(descriptor)
    except OSError:
        found = None
    if (found is None or not _owned(found, folder=folder)
            or (found.st_dev, found.st_ino) != (before.st_dev, before.st_ino)):
        os.close(descriptor)
        return None
    return descriptor


def _clear_others_write(descriptor: int) -> bool:
    """``chmod go-w`` through ``descriptor``: whether the mode changed. A file
    system that refuses the change is left as it is."""
    try:
        mode = stat.S_IMODE(os.fstat(descriptor).st_mode)
        if not mode & _OTHERS_WRITE:
            return False
        os.fchmod(descriptor, mode & ~_OTHERS_WRITE)
        return True
    except OSError:
        return False


def _close_file(name: str, path: Path, changed: list, *, dir_fd: int) -> None:
    descriptor = _open_owned(name, dir_fd=dir_fd, folder=False)
    if descriptor is None:
        return
    try:
        if _clear_others_write(descriptor):
            changed.append(path)
    finally:
        os.close(descriptor)


def _close_tree(descriptor: int, path: Path, changed: list, depth: int = 0) -> None:
    """Close the open folder ``descriptor`` (at ``path``) and all it holds.

    Top down, and through folder descriptors only: each folder is closed to
    others before what it holds is looked at, and nothing is reached by its
    path again, so a folder swapped for a link meanwhile cannot lead the walk
    elsewhere.
    """
    if _clear_others_write(descriptor):
        changed.append(path)
    if depth >= _MAX_TIGHTEN_DEPTH:
        return
    entries = []
    try:
        with os.scandir(descriptor) as listing:
            for entry in listing:
                try:
                    entries.append((entry.name, entry.is_dir(follow_symlinks=False)))
                except OSError:
                    continue
    except OSError:
        return
    for name, is_folder in entries:
        if not is_folder:
            _close_file(name, path / name, changed, dir_fd=descriptor)
            continue
        child = _open_owned(name, dir_fd=descriptor, folder=True)
        if child is not None:
            try:
                _close_tree(child, path / name, changed, depth + 1)
            finally:
                os.close(child)


def _tighten_home() -> list:
    """Take write permission for the group and others away from what the
    installer keeps in the solver home.

    That is the home itself, ``current.json``, ``terms.json``, and
    ``versions/`` with everything in it; with the default home, its parent
    ``~/.cache/photonhub`` as well (that folder only, not what it holds).
    Only folders, and regular files with a single name, that the current
    user owns are changed, and only their group and other write bits. Links
    are never followed, the walk goes through folder descriptors, and
    nothing else in the home or outside it is touched (a solver recorded
    with :func:`link_solver` stays as it is). An entry that cannot be changed
    is left alone; ``which-solver`` still warns then. A home that is not a
    folder of yours, a link for instance, is left entirely. Returns the paths
    changed; POSIX only, and nothing where folder descriptors are missing.
    """
    if not _DESCRIPTOR_WALK:
        return []
    home = solver_home()
    changed = []
    parent = (_open_owned(str(home.parent), dir_fd=None, folder=True)
              if _default_home() else None)
    if parent is None:
        descriptor = _open_owned(str(home), dir_fd=None, folder=True)
    else:
        try:
            if _clear_others_write(parent):
                changed.append(home.parent)
            descriptor = _open_owned(home.name, dir_fd=parent, folder=True)
        finally:
            os.close(parent)
    if descriptor is None:
        return changed
    try:
        if _clear_others_write(descriptor):
            changed.append(home)
        for name in _HOME_FILES:
            _close_file(name, home / name, changed, dir_fd=descriptor)
        versions = _open_owned("versions", dir_fd=descriptor, folder=True)
        if versions is not None:
            try:
                _close_tree(versions, home / "versions", changed)
            finally:
                os.close(versions)
    finally:
        os.close(descriptor)
    return changed


def _prepare_home() -> Path:
    """The solver home, created if missing (:func:`_make_folder`) and closed
    to others (:func:`_tighten_home`), before an install or a link."""
    home = solver_home()
    _make_folder(home)
    _tighten_home()
    return home


def _pointer_path() -> Path:
    return solver_home() / "current.json"


def _read_pointer() -> Optional[dict]:
    """The pointer file's content, whether or not its binary still exists."""
    try:
        record = json.loads(_pointer_path().read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(record, dict) or not isinstance(record.get("path"), str):
        return None
    return record


def installed_record() -> Optional[dict]:
    """The recorded install, or ``None`` when nothing is recorded.

    A pointer to a binary that has since been deleted reads as nothing
    recorded, so a stale pointer degrades to "not installed" rather than to an
    error in the middle of someone's run. :func:`stale_record` reports it.
    """
    record = _read_pointer()
    if record is None or not _is_executable(Path(record["path"])):
        return None
    return record


def stale_record() -> Optional[dict]:
    """The recorded install when its binary is gone or not executable.

    ``None`` when nothing is recorded or the record is usable.

    ``find_solver`` skips such a record and carries on down its order; this is
    how ``which-solver`` can say so instead of leaving the user to wonder why a
    different binary was chosen.
    """
    record = _read_pointer()
    if record is None or _is_executable(Path(record["path"])):
        return None
    return record


def installed_solver() -> Optional[Path]:
    """Path to the recorded solver, or ``None``."""
    record = installed_record()
    return Path(record["path"]) if record else None


def _is_executable(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_COPY_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_sha256(text: str) -> str:
    """The digest in ``text``: a bare digest or a line of a ``.sha256`` file.

    ``shasum -a 256`` writes ``<digest>  <file name>``, so the first field is
    taken and compared case-insensitively. Anything that is not 64 hexadecimal
    characters is refused here, before a download or an unpack, rather than
    reported later as a mismatch that reads like tampering.
    """
    fields = str(text).split()
    digest = fields[0].lower() if fields else ""
    if not _SHA256_HEX.fullmatch(digest):
        raise SolverInstallError(
            "the digest given is not a SHA-256 digest: expected 64 hexadecimal "
            "characters, the first field of the archive's .sha256 file")
    return digest


def _within(root: Union[str, Path], path: Union[str, Path]) -> bool:
    """Whether ``path`` is ``root`` or lies under it, compared lexically."""
    root = os.path.abspath(root)
    path = os.path.abspath(path)
    try:
        return os.path.commonpath([root, path]) == root
    except ValueError:  # different drives on Windows
        return False


def _safe_members(tar: tarfile.TarFile):
    """Yield the members worth extracting, refusing anything unsafe.

    Regular files and directories only. A symlink, hard link, device or fifo is
    refused outright rather than skipped, because an archive containing one is
    not an archive we produced and the difference matters more than the
    convenience of continuing.
    """
    seen = 0
    expanded = 0
    for member in tar:
        seen += 1
        if seen > _MAX_MEMBERS:
            raise SolverInstallError(
                f"archive exceeds the {_MAX_MEMBERS} member limit")
        name = member.name
        if not name or "\x00" in name or "\\" in name:
            raise SolverInstallError(f"unsafe path in archive: {name!r}")
        parts = Path(name).parts
        if (name.startswith("/") or ".." in parts
                or any(part.startswith("/") for part in parts)):
            raise SolverInstallError(f"unsafe path in archive: {name!r}")
        if not (member.isfile() or member.isdir()):
            raise SolverInstallError(
                f"archive contains a non-regular entry: {name!r}")
        if member.isfile():
            if member.size < 0 or member.size > _MAX_EXPANDED_BYTES - expanded:
                raise SolverInstallError(
                    "archive exceeds the expanded-byte limit "
                    f"({_MAX_EXPANDED_BYTES} bytes)")
            expanded += member.size
        yield member


def _extract(archive: Path, dest: Path) -> None:
    # Folders and files are made with the installer's modes under the umask,
    # never the archive's: no group or other write, whatever either says.
    dest.mkdir(mode=_FOLDER_MODE)
    try:
        with tarfile.open(archive, "r:gz") as tar:
            for member in _safe_members(tar):
                target = dest / member.name
                # Belt and braces: the member names were validated above, and
                # the joined path is checked against the destination as well.
                if not _within(dest, target):
                    raise SolverInstallError(
                        f"archive escapes the destination: {member.name!r}")
                if member.isdir():
                    _make_folder(target)
                    continue
                _make_folder(target.parent)
                source = tar.extractfile(member)
                if source is None:
                    raise SolverInstallError(
                        f"unreadable file in archive: {member.name!r}")
                # Carry the executable bit and nothing else from the archive.
                mode = _EXECUTABLE_MODE if member.mode & stat.S_IXUSR else _FILE_MODE
                try:
                    descriptor = _create(target, mode)
                except FileExistsError as exc:
                    # Exclusive creation also refuses a pre-existing symlink at
                    # the destination instead of following it out of the tree.
                    source.close()
                    raise SolverInstallError(
                        f"archive names {member.name!r} more than once") from exc
                with source, os.fdopen(descriptor, "wb") as handle:
                    shutil.copyfileobj(source, handle, _COPY_CHUNK)
    except (tarfile.TarError, EOFError, zlib.error, gzip.BadGzipFile) as exc:
        raise SolverInstallError(
            "not a readable solver archive. The download may be truncated, or "
            "it is not a .tar.gz at all (an expired link often returns a web "
            f"page instead): {exc}") from exc


def _payload_solver(root: Path) -> Path:
    """The solver inside an extracted payload, whatever the archive nested it in."""
    direct = root / "solver" / "phsolver"
    if direct.is_file():
        return direct
    matches = sorted(root.rglob("phsolver"))
    matches = [m for m in matches if m.is_file()]
    if not matches:
        raise SolverInstallError(
            "the archive does not contain solver/phsolver; this does not look "
            "like a PhotonHub solver archive")
    return matches[0]


def _verify_provenance(payload_root: Path) -> Optional[dict]:
    """Check the unpacked files against the archive's own provenance file.

    This proves the archive is internally consistent, not that it came from us;
    ``expected_sha256`` on the archive is what does that. It is still worth
    doing, because it catches a truncated download that happens to unpack.
    Every file the provenance lists must be present, inside the archive, and
    match its digest.
    """
    provenance_path = payload_root / "provenance.json"
    if not provenance_path.is_file():
        return None
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except RecursionError as exc:
        raise SolverInstallError(
            "provenance.json is nested too deeply to read") from exc
    except (OSError, ValueError) as exc:
        raise SolverInstallError(
            f"provenance.json is not readable JSON: {exc}") from exc
    if not isinstance(provenance, dict):
        raise SolverInstallError("provenance.json is not a JSON object")
    digests = provenance.get("sha256")
    if digests is None:
        return provenance
    if not isinstance(digests, dict):
        raise SolverInstallError(
            "provenance.json: sha256 is not a table of file digests")
    for relative, expected in digests.items():
        candidate = payload_root / str(relative)
        if Path(str(relative)).is_absolute() or not _within(payload_root, candidate):
            raise SolverInstallError(
                f"provenance.json lists a path outside the archive: {relative!r}")
        if not candidate.is_file():
            raise SolverInstallError(
                f"{relative} is listed in provenance.json but missing from the "
                "archive")
        expected_text = str(expected).strip().lower()
        actual = _sha256_file(candidate)
        if actual != expected_text:
            raise SolverInstallError(
                f"{relative} does not match the digest recorded in "
                f"provenance.json (expected {expected_text}, got {actual})")
    return provenance


def _install_name(provenance: Optional[dict]) -> str:
    """The ``versions/`` directory name, from provenance the archive carries.

    The archive is not trusted yet at this point, so each component must be a
    plain name: see ``_SAFE_COMPONENT``.
    """
    if not provenance:
        return "unversioned"
    parts = []
    for key in ("version", "git_sha"):
        value = provenance.get(key)
        if not value:
            continue
        text = str(value)
        if not _SAFE_COMPONENT.fullmatch(text) or text in (".", ".."):
            raise SolverInstallError(
                f"provenance.json {key} {text!r} cannot name an install "
                "directory; this is not an archive we produced")
        parts.append(text)
    return "-".join(parts) or "unversioned"


def _record(solver: Path, *, source: str, provenance: Optional[dict],
            checked: Optional[list] = None) -> dict:
    record = {
        "path": str(solver),
        "source": source,
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if checked is not None:
        record["checked"] = list(checked)
    if provenance:
        for key in ("version", "git_sha", "platform", "macos_floor"):
            if key in provenance:
                record[key] = provenance[key]
    _write_pointer(record)
    return record


def _write_pointer(record: dict) -> None:
    """Replace the pointer file with ``record``, atomically, mode 0o644."""
    pointer = _pointer_path()
    _make_folder(pointer.parent)
    _write_file(pointer, json.dumps(record, indent=2) + "\n")


def install_archive(archive: Union[str, Path], *,
                    expected_sha256: Optional[str] = None,
                    force: bool = False) -> dict:
    """Unpack a solver archive into the managed directory and record it.

    ``expected_sha256`` is the digest published with the archive, bare or as
    the line of its ``.sha256`` file. Pass it whenever you have it: it is the
    only check that says these bytes are the bytes we released, as opposed to
    bytes that merely unpack. The returned record's ``checked`` lists what was
    verified: ``"sha256"`` and, when the archive carries one,
    ``"provenance"``.
    """
    archive = Path(archive).expanduser()
    return _install(archive, expected_sha256=expected_sha256, force=force,
                    source=str(archive))


def _install(archive: Path, *, expected_sha256: Optional[str], force: bool,
             source: str) -> dict:
    expected = _parse_sha256(expected_sha256) if expected_sha256 else None
    if not archive.is_file():
        raise SolverInstallError(f"archive not found: {archive}")
    checked = []
    if expected:
        actual = _sha256_file(archive)
        if actual != expected:
            raise SolverInstallError(
                "archive digest mismatch: expected "
                f"{expected}, got {actual}. Do not use this download.")
        checked.append("sha256")

    home = _prepare_home()
    staging = Path(tempfile.mkdtemp(prefix="install-", dir=str(home)))
    payload = staging / "payload"
    try:
        _extract(archive, payload)
        solver = _payload_solver(payload)
        provenance = _verify_provenance(payload)
        if provenance is not None:
            checked.append("provenance")
        if not _is_executable(solver):
            # Execute wherever it may be read, nothing more: in the private
            # staging folder, so no one else can swap the file meanwhile.
            mode = stat.S_IMODE(solver.stat().st_mode)
            solver.chmod(mode | (mode & 0o444) >> 2)

        versions = home / "versions"
        _make_folder(versions)
        destination = versions / _install_name(provenance)
        # The name was validated above; this checks the resolved result too,
        # before anything is deleted or moved: it must be a direct child of
        # versions/, so a symlink planted there cannot redirect the rmtree.
        real_versions = os.path.realpath(versions)
        real_destination = os.path.realpath(destination)
        if (not _within(real_versions, real_destination)
                or os.path.dirname(real_destination) != real_versions):
            raise SolverInstallError(
                f"refusing to install outside {versions}: {destination}")
        if os.path.lexists(destination):
            if not force:
                raise SolverInstallError(
                    f"{destination} already exists; pass force=True to replace it")
            if destination.is_symlink() or not destination.is_dir():
                # Not something this module made; replacing it is not ours to do.
                raise SolverInstallError(
                    f"{destination} is a symlink or a file, not an install "
                    "directory, so it is not replaced even with force; remove "
                    "it by hand if it should go")
            shutil.rmtree(destination)
        relative = solver.relative_to(payload)
        payload.rename(destination)
        installed = destination / relative
        return _record(installed, source=source, provenance=provenance,
                       checked=checked)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to another https URL.

    The plaintext check on the first URL is not a transport guarantee on its
    own: urllib follows https to http redirects by default.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        scheme = urllib.parse.urlsplit(newurl).scheme.lower()
        if scheme != "https":
            raise SolverInstallError(
                f"refusing a redirect to a non-https URL ({scheme or 'no'} "
                "scheme); the solver is only fetched over https")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _public_url(url: str) -> str:
    """``url`` without credentials, query or fragment, fit to be recorded.

    An issued link usually carries its signature in the query string.
    """
    parts = urllib.parse.urlsplit(url)
    host = parts.netloc.rpartition("@")[2]
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))


def _download(request: urllib.request.Request, destination: Path,
              timeout: float) -> None:
    opener = urllib.request.build_opener(_HttpsOnlyRedirects)
    try:
        with opener.open(request, timeout=timeout) as response, \
                destination.open("wb") as handle:
            total = 0
            while True:
                chunk = response.read(_COPY_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_DOWNLOAD_BYTES:
                    raise SolverInstallError(
                        f"download exceeds the {_MAX_DOWNLOAD_BYTES}-byte limit")
                handle.write(chunk)
    except urllib.error.HTTPError as exc:
        detail = {
            401: "the link or token was rejected",
            403: "the link has expired or is not valid for this object",
            404: "no archive at that link",
        }.get(exc.code, exc.reason)
        raise SolverInstallError(f"download failed ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise SolverInstallError(f"download failed: {exc.reason}") from exc
    except ValueError as exc:
        # http.client refuses a URL it cannot send: non-ASCII characters
        # (UnicodeEncodeError) or a malformed host or port (InvalidURL).
        raise SolverInstallError(
            "not a usable download link (it must be plain ASCII, with any "
            f"other characters percent-encoded): {exc}") from exc
    except (TimeoutError, http.client.HTTPException, OSError) as exc:
        raise SolverInstallError(
            f"download failed: {exc or type(exc).__name__}") from exc


def install_url(url: str, *, expected_sha256: Optional[str] = None,
                token: Optional[str] = None, force: bool = False,
                timeout: float = 60.0) -> dict:
    """Download a solver archive and install it.

    ``url`` is normally a short-lived, object-specific link issued for one
    recipient. ``token``, when given, is sent as a bearer credential instead,
    for an endpoint that authenticates the caller and then redirects; it
    defaults to ``$PHOTONHUB_SOLVER_TOKEN``. The token is never forwarded
    across a redirect, and every redirect must stay on https. The record's
    ``source`` is the URL without its query string.
    """
    if urllib.parse.urlsplit(url).scheme.lower() not in ("https", "file"):
        raise SolverInstallError(
            "refusing to download over a plaintext transport; use https")
    if expected_sha256:
        expected_sha256 = _parse_sha256(expected_sha256)  # before downloading
    if token is None:
        token = env("SOLVER_TOKEN")
    request = urllib.request.Request(url)
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    home = solver_home()
    _make_folder(home)
    descriptor, name = tempfile.mkstemp(
        prefix="download-", suffix=".tar.gz", dir=str(home))
    os.close(descriptor)
    downloaded = Path(name)
    try:
        _download(request, downloaded, timeout)
        return _install(downloaded, expected_sha256=expected_sha256,
                        force=force, source=_public_url(url))
    finally:
        downloaded.unlink(missing_ok=True)


def link_solver(path: Union[str, Path]) -> dict:
    """Record a solver the user already has, without copying it.

    ``path`` is the binary, or a directory holding it as ``solver/phsolver``
    (an unpacked archive) or ``phsolver``. Only those two places are looked
    at, so pointing at a large directory by mistake does not walk it.
    """
    solver = Path(path).expanduser()
    if solver.is_dir():
        candidates = (solver / "solver" / "phsolver", solver / "phsolver")
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            raise SolverInstallError(
                f"no solver in {solver}: looked for "
                f"{candidates[0]} and {candidates[1]}")
        solver = found
    if not solver.is_file():
        raise SolverInstallError(f"not a file: {solver}")
    if not _is_executable(solver):
        raise SolverInstallError(
            f"not executable: {solver}. Run `chmod +x {solver}` first.")
    provenance = None
    for parent in (solver.parent, solver.parent.parent):
        candidate = parent / "provenance.json"
        if candidate.is_file():
            try:
                provenance = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError):
                provenance = None
            if not isinstance(provenance, dict):
                provenance = None
            break
    _prepare_home()
    return _record(solver.resolve(), source="link", provenance=provenance)


def uninstall() -> bool:
    """Forget the recorded solver. Returns whether there was one."""
    pointer = _pointer_path()
    if not pointer.exists():
        return False
    pointer.unlink()
    return True
