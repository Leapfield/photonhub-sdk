"""``photonhub upgrade``: move the client and the local solver to the build
the service names for this account.

The service decides the version: a signed-in client sends this computer's
platform and the installed build to ``POST /v1/local-solver/release`` with the
local-solver credential, and the answer names the client version, the solver
build, its archive's SHA-256 and, when asked for, a short-lived download link.

The client never moves backward. An older target is reported and left alone;
a target of the same version with another build is installed, because the
service names the build. Each solver lands in its own
``versions/<version>-<git_sha>`` folder, so the previous one is kept and one
``photonhub link-solver`` goes back to it.

Whenever something would move, the release notes link
(:data:`RELEASE_NOTES_URL`) is shown first. When the client moves, everything
the solver step can refuse is found before pip runs, in the old client: pip
itself, the link, the download, its SHA-256, provenance and EULA, and the
terms, which are accepted there. pip then moves the client in this Python
environment, and the solver step runs in the new client as ``python -P -m
photonhub upgrade --solver-only``, with the accepted terms' digest passed as
the hidden ``--accepted-terms-sha256``; both stay a stable contract from 0.1.9
on. If that step still fails, the output says the client moved and the solver
did not. After the install the new solver's license is activated, by the path
a local run takes; if that fails, the previous solver is used again.

The terms that come with a solver (the archive's ``CLOSED-TEST-NOTICE.md``,
``COMMUNITY-BETA-EULA.md`` and ``PRIVACY.md``, whichever exist; the EULA is
in every archive the release packer makes, so one without it is refused) are
shown and must be accepted the first time and whenever they change;
``terms.json`` in :func:`solver_install.solver_home` records the last accepted
set.

``photonhub whoami`` asks the same question without a link, for at most
:data:`WHOAMI_TIMEOUT_S` seconds end to end, when the sign-in is kept in its
file (never from the system keyring), and prints one line when a newer solver
is available; it prints nothing about updates on any failure. Local runs never
ask.
"""
from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import gzip
import hashlib
import json
import os
import platform as _platform
import pydoc
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Optional

from . import _signin, solver_install

RELEASE_PATH = "/v1/local-solver/release"
#: Shown before anything changes, and by ``--check``, whenever the client or
#: the solver would move.
RELEASE_NOTES_URL = "https://leapfield.ai/docs/release-notes/"
RESTART_LINE = "Restart any Python sessions or Jupyter kernels that use photonhub."
#: The whoami line waits at most this long, from reading the sign-in to the
#: answer, and is left out when the wait runs over.
WHOAMI_TIMEOUT_S = 5.0
_DOWNLOAD_TIMEOUT_S = 60.0
_INFO_TIMEOUT_S = 30.0
#: The schemes a download link may use. The tests add ``file`` here; nothing a
#: user sets, no environment variable and no flag, changes it.
_DOWNLOAD_SCHEMES = ("https",)
#: The terms files read from the archive root, by exact name.
TERMS_FILES = ("CLOSED-TEST-NOTICE.md", "COMMUNITY-BETA-EULA.md", "PRIVACY.md")
#: Every archive the release packer makes carries this one; one without it is
#: not an archive PhotonHub produced.
REQUIRED_TERMS = "COMMUNITY-BETA-EULA.md"
TERMS_RECORD = "terms.json"
#: Ceiling for each terms file and for provenance.json read before the install.
_MAX_DOCUMENT_BYTES = 1 << 20

_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+){1,3}\Z")
_GIT_SHA = re.compile(r"[0-9a-f]{40}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_HEX = re.compile(r"[0-9a-f]{7,40}\Z")
_LEADING_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)*")
_FLOOR = re.compile(r"[0-9]+(?:\.[0-9]+){0,2}\Z")

#: The name the command was typed as (``upgrade`` or ``install``), for its
#: messages; the re-run of a new client is always named ``upgrade``.
_COMMAND = contextvars.ContextVar("photonhub_upgrade_command", default="upgrade")


def _name() -> str:
    return f"photonhub {_COMMAND.get()}"


#: The pip install and the re-run of the new client; the tests replace it.
_run_command = subprocess.run


class UpgradeError(RuntimeError):
    """The upgrade stopped; the message says why and what to do next."""


class TermsNotAccepted(UpgradeError):
    """The solver's terms were declined, or could not be asked about."""


# --- what this computer is and has -------------------------------------------

def host_facts() -> dict:
    """``os``, ``arch``, and the floor the service matches builds against:
    ``glibc`` on Linux, ``macos`` on macOS, None elsewhere."""
    if sys.platform == "darwin":
        system = "macos"
    elif sys.platform.startswith("linux"):
        system = "linux"
    elif sys.platform == "win32":
        system = "windows"
    else:
        system = re.sub(r"[^a-z0-9]", "", sys.platform.lower()) or "unknown"
    machine = re.sub(r"[^a-z0-9_]", "", _platform.machine().lower())
    arch = {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}.get(machine, machine or "unknown")
    glibc = macos = None
    if system == "linux":
        try:
            text = os.confstr("CS_GNU_LIBC_VERSION")  # "glibc 2.35"; None or ValueError without glibc
        except (AttributeError, ValueError, OSError):
            text = None
        name, _, version = (text or "").partition(" ")
        if name == "glibc" and _FLOOR.fullmatch(version):
            glibc = version
    elif system == "macos":
        release = _platform.mac_ver()[0]
        if _FLOOR.fullmatch(release or ""):
            macos = release
        if arch == "x86_64" and _rosetta():
            # An Intel Python on Apple silicon: the machine runs arm64 builds.
            arch = "arm64"
    return {"os": system, "arch": arch, "glibc": glibc, "macos": macos}


def _rosetta() -> bool:
    """Whether this process is translated by Rosetta (``sysctl.proc_translated``
    is 1); False when the name does not exist or cannot be read."""
    try:
        import ctypes
        libc = ctypes.CDLL("/usr/lib/libc.dylib")
        value = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if libc.sysctlbyname(b"sysctl.proc_translated", ctypes.byref(value), ctypes.byref(size),
                             None, ctypes.c_size_t(0)) != 0:
            return False
        return value.value == 1
    except (OSError, AttributeError, ValueError):
        return False


def _installed_facts(record: Optional[dict]) -> Optional[dict]:
    """The installed build as the request names it, or None when the record
    carries no released version and full commit (a linked source build)."""
    if not record:
        return None
    version = record.get("version")
    git_sha = str(record.get("git_sha") or "").lower()
    if isinstance(version, str) and _VERSION.fullmatch(version) and _GIT_SHA.fullmatch(git_sha):
        return {"version": version, "git_sha": git_sha}
    return None


def _client_version() -> str:
    from . import __version__
    return __version__


def _version_key(text) -> Optional[tuple]:
    """The numeric release of a version string, trailing zeros dropped, so
    ``0.1.9`` and ``0.1.9.0`` compare equal; None when it has none."""
    match = _LEADING_VERSION.match(text) if isinstance(text, str) else None
    if match is None:
        return None
    parts = [int(part) for part in match.group(0).split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def _build(version, git_sha) -> str:
    """``0.1.9 (g1234abcd)``, as the up-to-date line writes a build."""
    sha = str(git_sha or "")
    return f"{version or 'unknown version'} (g{sha[:8]})" if sha else str(version or "an unversioned build")


# --- the service ---------------------------------------------------------------

def _parse_release(value, *, link: bool) -> dict:
    def invalid(field: str) -> UpgradeError:
        return UpgradeError(f"The PhotonHub service returned an invalid solver release ({field}).")

    if not isinstance(value, dict):
        raise invalid("not an object")
    release = {}
    for field in ("version", "client_version"):
        text = value.get(field)
        if not (isinstance(text, str) and _VERSION.fullmatch(text)):
            raise invalid(field)
        release[field] = text
    git_sha = value.get("git_sha")
    if not (isinstance(git_sha, str) and _GIT_SHA.fullmatch(git_sha.lower())):
        raise invalid("git_sha")
    release["git_sha"] = git_sha.lower()
    digest = value.get("sha256")
    if not (isinstance(digest, str) and _SHA256.fullmatch(digest.lower())):
        raise invalid("sha256")
    release["sha256"] = digest.lower()
    size = value.get("bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise invalid("bytes")
    release["bytes"] = size
    release["platform"] = _signin._printable(value.get("platform"), 128) or "unknown platform"
    release["filename"] = _signin._printable(value.get("filename"), 255)
    release["request_id"] = _signin._printable(value.get("request_id"), 128)
    release["download_url"] = release["expires_at"] = None
    if link:
        url = value.get("download_url")
        if not (isinstance(url, str) and url and len(url) <= 8192
                and all(" " < c <= "~" for c in url)):
            raise invalid("download_url")
        release["download_url"] = url
        release["expires_at"] = _signin._printable(value.get("expires_at"), 64)
    return release


def ask(service: str, token: str, *, link: bool, record: Optional[dict],
        timeout: float = _signin._TIMEOUT_S) -> dict:
    """The release the service names for this account and computer. With
    ``link`` false no download link is minted."""
    body = {"host": host_facts(), "installed": _installed_facts(record),
            "client_version": _client_version(), "link": bool(link)}
    reply = _signin._call(service, "POST", RELEASE_PATH, body, bearer=token, timeout=timeout)
    return _parse_release(reply, link=link)


NOT_OFFERED = ("This PhotonHub service does not offer solver upgrades yet. Your client and "
               "solver are unchanged.")
NO_ACCESS = "This account has no local solver access."


WINDOWS_WSL = ("On Windows, PhotonHub runs inside WSL: install WSL, then run these commands in "
               "its Ubuntu window. Windows on an ARM processor is not supported.")


def _refusal(exc: _signin.ServiceError) -> Optional[UpgradeError]:
    """What a refusal of the release question means to the user, or None to
    show the service's own message. A service without the route (404), one
    that does not let the local-solver credential ask it yet (a plain 403),
    and one with delivery switched off (403 ``delivery_unavailable``) all
    mean no upgrades are offered; ``no_solver_for_platform`` keeps the
    service's message, which names this computer's platform, and on native
    Windows adds that PhotonHub runs inside WSL."""
    if exc.status == 404 and exc.code == "no_solver_for_platform":
        if host_facts()["os"] == "windows":
            return UpgradeError(f"{exc}\n{WINDOWS_WSL}")
        return None
    if exc.status == 404:
        return UpgradeError(NOT_OFFERED)
    if exc.status == 403:
        return UpgradeError(NO_ACCESS if exc.code == "beta_ineligible" else NOT_OFFERED)
    return None


def _ask(service: str, token: str, *, link: bool, record: Optional[dict]) -> tuple[dict, str]:
    """:func:`ask`, minting the local-solver credential again once when the
    service refuses it (HTTP 401), as a license renewal does, and saying
    plainly when the service offers no upgrades (:func:`_refusal`)."""
    try:
        try:
            return ask(service, token, link=link, record=record), token
        except _signin.ServiceError as exc:
            if exc.status != 401:
                raise
            fresh = _signin.remint_local_credential(service, token)
            if not fresh or fresh == token:
                raise
            return ask(service, fresh, link=link, record=record), fresh
    except _signin.ServiceError as exc:
        mapped = _refusal(exc)
        if mapped is None:
            raise
        raise mapped from exc


# --- what would change ---------------------------------------------------------

def _same_build(record: Optional[dict], release: dict) -> bool:
    if not record or _version_key(record.get("version")) != _version_key(release["version"]):
        return False
    installed = str(record.get("git_sha") or "").lower()
    # A record may carry a short commit; a -dirty one is never the release.
    return bool(_HEX.fullmatch(installed)) and release["git_sha"].startswith(installed)


def _solver_action(record: Optional[dict], release: dict) -> str:
    """``current``, ``older`` (the target is older: left alone) or ``install``."""
    if _same_build(record, release):
        return "current"
    installed = _version_key((record or {}).get("version"))
    if installed is not None and _version_key(release["version"]) < installed:
        return "older"
    return "install"


def _client_action(release: dict) -> str:
    """``current``, ``newer`` (this client is newer: left alone) or ``install``."""
    here = _version_key(_client_version())
    target = _version_key(release["client_version"])
    if here is None or target > here:
        return "install"
    return "current" if target == here else "newer"


def _up_to_date_line(record: dict, release: dict) -> str:
    return (f"Up to date: client {_client_version()}, solver "
            f"{_build(record.get('version'), release['git_sha'])}.")


def _older_line(record: dict, release: dict) -> str:
    return (f"Solver {_build(record.get('version'), record.get('git_sha'))} is installed; the service "
            f"offers {_build(release['version'], release['git_sha'])}, which is older, so it was "
            "not installed.")


def _plan_lines(record: Optional[dict], release: dict, client: str, solver: str, *,
                editable: bool) -> list:
    lines = []
    here, target = _client_version(), release["client_version"]
    if editable:
        lines.append(f"Client: {here} is an editable install, so pip would not move it to {target}.")
    elif client == "install":
        lines.append(f"Client: would move from {here} to {target} with pip.")
    elif client == "current":
        lines.append(f"Client: {here}, up to date.")
    elif client == "newer":
        lines.append(f"Client: {here}, newer than {target}; left as it is.")
    offered = _build(release["version"], release["git_sha"])
    if solver == "current":
        lines.append(f"Solver: {offered}, up to date.")
    elif solver == "older":
        lines.append(f"Solver: {_build(record.get('version'), record.get('git_sha'))} is newer than "
                     f"the {offered} offered; left as it is.")
    elif record:
        lines.append(f"Solver: would move from {_build(record.get('version'), record.get('git_sha'))} "
                     f"to {offered} for {release['platform']}.")
    else:
        lines.append(f"Solver: would install {offered} for {release['platform']}.")
    if client == "install" and not editable:
        lines.append(f"Run `{_name()}` to make these changes.")
    elif solver == "install" and (editable or client == "skipped"):
        lines.append(f"Run `{_name()} --solver-only` to move the solver.")
    elif solver == "install":
        lines.append(f"Run `{_name()}` to make these changes.")
    return lines


# --- the command ---------------------------------------------------------------

def upgrade(*, check: bool = False, accept_terms: bool = False, solver_only: bool = False,
            accepted_terms_sha256: Optional[str] = None, command: str = "upgrade") -> int:
    """See :func:`_upgrade`; ``command`` is the name typed (``upgrade`` or
    ``install``), which the messages use."""
    token = _COMMAND.set(command)
    try:
        return _upgrade(check=check, accept_terms=accept_terms, solver_only=solver_only,
                        accepted_terms_sha256=accepted_terms_sha256)
    finally:
        _COMMAND.reset(token)


def _upgrade(*, check: bool, accept_terms: bool, solver_only: bool,
             accepted_terms_sha256: Optional[str]) -> int:
    """``photonhub upgrade``. Returns the exit code; raises
    :class:`UpgradeError`, :class:`_signin.SignInError`,
    :class:`solver_install.SolverInstallError` or :class:`OSError` on a
    failure, with a message that says what to do.

    ``accepted_terms_sha256`` is the digest of the terms the parent of a
    client move had accepted (the hidden ``--accepted-terms-sha256``): the
    terms are not asked about again when this archive's digest equals it.

    Except with ``check``, which changes nothing, the solver home is first
    closed to others (``solver_install._tighten_home``), even when nothing
    then moves: a client before 0.1.9 left it group-writable under a umask
    of 0002."""
    if not check:
        solver_install._tighten_home()
    service = _signin.signed_in_service()
    if service is None:
        raise UpgradeError("Run `photonhub login` first.")
    token = _signin.local_solver_token(service)
    if token is None:
        raise UpgradeError(
            "The account signed in on this computer has no local solver access, so there is no "
            "solver to upgrade. If it was granted recently, sign in again with `photonhub login`.")
    record = solver_install.installed_record()
    release, token = _ask(service, token, link=False, record=record)
    client = "skipped" if solver_only else _client_action(release)
    solver = _solver_action(record, release)
    if client != "install" and solver == "current":
        print(_up_to_date_line(record, release))
        return 0
    editable = client == "install" and _editable_install()
    moves = (client == "install" and not editable) or solver == "install"
    if moves and accepted_terms_sha256 is None:  # the parent of a client move said it already
        print(f"What changed: {RELEASE_NOTES_URL}", flush=True)
    if check:
        for line in _plan_lines(record, release, client, solver, editable=editable):
            print(line)
        return 0
    if client == "install":
        return _client_step(service, token, record, release, solver, accept_terms=accept_terms)
    if solver == "older":
        print(_older_line(record, release))
        return 0
    return _solver_step(service, token, record, accept_terms=accept_terms,
                        accepted_digest=accepted_terms_sha256)


def _shell(command) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def _editable_install() -> bool:
    """Whether the installed ``photonhub`` distribution is an editable
    install of a source tree (its ``direct_url.json`` says
    ``dir_info.editable``), which pip must not replace with a release."""
    try:
        from importlib import metadata
        text = metadata.distribution("photonhub").read_text("direct_url.json")
        record = json.loads(text) if text else None
    except Exception:  # noqa: BLE001 - no distribution or no readable record: not editable
        return False
    info = record.get("dir_info") if isinstance(record, dict) else None
    return isinstance(info, dict) and info.get("editable") is True


def _uv_environment() -> bool:
    """Whether this environment was made by uv (its ``pyvenv.cfg`` names uv),
    which installs no pip unless asked to (``uv venv --seed``)."""
    try:
        text = (Path(sys.prefix) / "pyvenv.cfg").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return any(line.split("=", 1)[0].strip() == "uv" for line in text.splitlines())


def _check_pip(target: str) -> None:
    """Refuse, before anything changes, when this environment's pip does not
    run: a uv environment made without ``--seed`` has none."""
    probe = [sys.executable, "-P", "-m", "pip", "--version"]
    try:
        works = _run_command(probe, check=False, capture_output=True).returncode == 0
    except OSError:
        works = False
    if works:
        return
    if _uv_environment():
        by_hand = [["uv", "pip", "install", "--python", sys.executable, f"photonhub=={target}"]]
    else:
        by_hand = [[sys.executable, "-P", "-m", "ensurepip", "--upgrade"],
                   [sys.executable, "-P", "-m", "pip", "install", f"photonhub=={target}"]]
    lines = "\n".join(f"  {_shell(command)}" for command in by_hand)
    raise UpgradeError(
        f"pip does not run in this Python environment (`{_shell(probe)}` failed), so nothing was "
        f"changed. Move the client to {target} by hand, then the solver:\n{lines}\n"
        f"  {_name()} --solver-only")


def _wait_child(command) -> tuple[int, bool]:
    """Run ``command`` and wait for it; returns its exit code and whether
    Ctrl-C was pressed meanwhile. While it runs, Ctrl-C is the child's to
    handle: the parent's SIGINT handler only notes it (a handler, not
    SIG_IGN, so the child starts with the default and can answer 130).
    A child ended by a signal gives 128 plus its number, as a shell does."""
    pressed = []
    try:
        previous = signal.signal(signal.SIGINT, lambda signum, frame: pressed.append(signum))
    except ValueError:  # not the main thread: wait as usual
        previous = None
    try:
        code = _run_command(command, check=False).returncode
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    return (128 - code if code < 0 else code), bool(pressed)


def _solver_after(before: Optional[dict]) -> str:
    """The solver after a client move whose solver step did not finish, read
    from the record again: the new client may have installed one, or gone
    back to the previous one."""
    now = solver_install.installed_record()
    finish = f"Run `{_name()} --solver-only` to finish."
    if now is None:
        return f"no solver is installed yet. {finish}" if before is None else (
            f"no usable solver is recorded now. {finish}")
    if before is not None and now.get("path") == before.get("path"):
        return f"the solver is still {_build(before.get('version'), before.get('git_sha'))}. {finish}"
    return (f"the solver recorded now is {_build(now.get('version'), now.get('git_sha'))}, at "
            f"{now['path']}, and the solver step reported a problem above; "
            "`photonhub which-solver --info` checks it.")


def _client_step(service: str, token: str, record: Optional[dict], release: dict, solver: str,
                 *, accept_terms: bool) -> int:
    """Move the client with pip in this Python environment, then the solver in
    the new client (``python -P -m photonhub upgrade --solver-only``).

    Everything the solver step can refuse is found first, in this client:
    pip itself, and, when the solver moves too, the link, the download, its
    SHA-256, provenance and EULA, and the terms, which are accepted here and
    passed on by digest (``--accepted-terms-sha256``). The download is then
    deleted; the new client fetches its own. Both children run with ``-P``,
    so a ``photonhub`` or ``pip`` folder in the current directory is never
    imported in place of the installed ones."""
    target = release["client_version"]
    if not sys.executable:
        raise UpgradeError(
            f"This Python interpreter's path is unknown, so the client cannot be moved to {target} "
            f"here. Run `python -m pip install photonhub=={target}` with the Python you use, then "
            f"`{_name()} --solver-only`.")
    install = [sys.executable, "-P", "-m", "pip", "install", f"photonhub=={target}"]
    if _editable_install():
        # A source checkout: replacing it with a release is not this command's
        # call. Nothing is changed; the solver can move on its own.
        raise UpgradeError(
            f"This client ({_client_version()}) is an editable install, so pip was not run and nothing "
            f"was changed. To move the client to {target}, run:\n  {_shell(install)}\nTo move only "
            f"the solver, run `{_name()} --solver-only`.")
    _check_pip(target)
    digest = None
    if solver == "install":
        digest = _accept_ahead(service, token, record, accept_terms=accept_terms)
    print(f"Moving the client from {_client_version()} to {target}: {_shell(install)}", flush=True)
    try:
        code, pressed = _wait_child(install)
    except OSError as exc:
        code, pressed = f"could not start ({exc})", False
    if code != 0 and (pressed or code == 128 + int(signal.SIGINT)):
        # pip answers Ctrl-C by exiting 1: a cancel, not a failure to report.
        raise KeyboardInterrupt
    if code != 0:
        why = f"pip exited {code}" if isinstance(code, int) else f"pip {code}"
        raise UpgradeError(
            f"The client could not be moved to {target} ({why}); nothing else was changed. Run "
            f"this by hand, then `{_name()} --solver-only`:\n  {_shell(install)}")
    rerun = [sys.executable, "-P", "-m", "photonhub", "upgrade", "--solver-only"]
    if accept_terms:
        rerun.append("--accept-terms")
    if digest is not None:
        rerun += ["--accepted-terms-sha256", digest]
    print(f"Client {target} installed. Continuing with the solver in the new client.", flush=True)
    try:
        code = _wait_child(rerun)[0]  # the new client answers Ctrl-C with 130 itself
    except OSError as exc:
        code = None
        print(f"{_name()}: the new client could not be started ({exc}).", file=sys.stderr)
    if code != 0:
        print(f"The client is now {target}; {_solver_after(record)}", file=sys.stderr)
    print(RESTART_LINE)
    return 1 if code is None else code


# --- the archive -----------------------------------------------------------------

def _archive_documents(archive: Path) -> tuple[dict, Optional[dict]]:
    """The terms files and ``provenance.json`` at the archive root, by exact
    member name (``NAME`` or ``./NAME``, as the release packer writes them),
    each a regular file under :data:`_MAX_DOCUMENT_BYTES`."""
    wanted = {}
    for name in (*TERMS_FILES, "provenance.json"):
        wanted[name] = wanted["./" + name] = name
    found = {}
    try:
        with tarfile.open(archive, "r:gz") as tar:
            for count, member in enumerate(tar, 1):
                if count > solver_install._MAX_MEMBERS:
                    raise UpgradeError(
                        f"The archive exceeds the {solver_install._MAX_MEMBERS} member limit; nothing "
                        "was installed.")
                name = wanted.get(member.name)
                if name is None:
                    continue
                if name in found:
                    raise UpgradeError(f"The archive names {name} more than once; nothing was installed.")
                if not member.isfile() or not 0 <= member.size <= _MAX_DOCUMENT_BYTES:
                    raise UpgradeError(
                        f"The archive's {name} is not a regular file of at most "
                        f"{_MAX_DOCUMENT_BYTES} bytes; nothing was installed.")
                handle = tar.extractfile(member)
                if handle is None:
                    raise UpgradeError(f"The archive's {name} cannot be read; nothing was installed.")
                with handle:  # reads at most member.size bytes, checked above
                    found[name] = handle.read()
    except (tarfile.TarError, EOFError, zlib.error, gzip.BadGzipFile, OSError) as exc:
        raise UpgradeError(f"The download is not a readable solver archive ({exc}); nothing was "
                           "installed.") from exc
    provenance = None
    if "provenance.json" in found:
        try:
            provenance = json.loads(found.pop("provenance.json").decode("utf-8"))
        except (ValueError, UnicodeError, RecursionError):
            provenance = None
        if not isinstance(provenance, dict):
            raise UpgradeError("The archive's provenance.json is not a JSON object; nothing was installed.")
    return found, provenance


def _check_provenance(provenance: Optional[dict], release: dict) -> None:
    """The archive must say it is the build the service named, so the install
    folder is that build's and nothing else."""
    if provenance is None:
        raise UpgradeError("The archive carries no provenance.json, so it cannot be checked against "
                           "the build the service named; nothing was installed.")
    # Compared exactly as written: these two values name the install folder
    # (``versions/<version>-<git_sha>``), which the forced install replaces.
    version = provenance.get("version")
    git_sha = provenance.get("git_sha")
    if version != release["version"] or git_sha != release["git_sha"]:
        raise UpgradeError(
            f"The archive says it is {_build(version, git_sha)}, not the "
            f"{_build(release['version'], release['git_sha'])} the service named; nothing was installed.")


def terms_digest(terms: dict) -> str:
    """SHA-256 over the sorted ``name NUL bytes NUL`` pairs."""
    digest = hashlib.sha256()
    for name in sorted(terms):
        digest.update(name.encode("utf-8") + b"\0" + terms[name] + b"\0")
    return digest.hexdigest()


def _terms_path() -> Path:
    return solver_install.solver_home() / TERMS_RECORD


def accepted_terms() -> Optional[dict]:
    """The last accepted terms (``terms.json``), or None when none are
    recorded or the record cannot be read."""
    try:
        record = json.loads(_terms_path().read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError, RecursionError):
        return None
    if not isinstance(record, dict) or not isinstance(record.get("terms_sha256"), str):
        return None
    return record


def _interactive() -> bool:
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):  # a closed or replaced stream
        return False


def _terms_text(terms: dict) -> str:
    rule = "=" * 72
    parts = []
    for name in sorted(terms):
        parts.append(f"{rule}\n{name}\n{rule}\n\n{terms[name].decode('utf-8', errors='replace')}\n")
    return "\n".join(parts)


def _accept(terms: dict, digest: str, *, accept_terms: bool,
            accepted_digest: Optional[str] = None) -> bool:
    """Whether the terms are newly accepted here (and so to be recorded):
    False when they match the recorded ones. ``accepted_digest`` is what the
    parent of a client move had accepted: equal to ``digest``, the terms are
    accepted without asking again. Raises :class:`TermsNotAccepted`."""
    previous = accepted_terms()
    if previous is not None and previous["terms_sha256"] == digest:
        return False
    if accepted_digest is not None and accepted_digest == digest:
        return True
    names = ", ".join(sorted(terms))
    if previous is not None:
        when = _signin._printable(previous.get("accepted_at"), 64)
        since = f" since you accepted them on {when}" if when else " since you last accepted them"
        intro = f"The terms that come with this solver changed{since}: {names}."
    else:
        intro = f"This solver comes with these terms: {names}."
    if accept_terms:
        print(intro)
        print("Accepted with --accept-terms.")
        return True
    if not _interactive():
        raise TermsNotAccepted(
            f"Terms not accepted; nothing installed. Run `{_name()}` in a terminal to read "
            "them, or add --accept-terms to accept them without a prompt.")
    print(intro, flush=True)
    pydoc.pager(_terms_text(terms))
    try:
        answer = input("Accept these terms? [y/N] ")
    except EOFError:
        answer = ""
    if answer.strip().lower() not in ("y", "yes"):
        raise TermsNotAccepted("Terms not accepted; nothing installed.")
    return True


def _record_terms(digest: str, provenance: dict, solver_version: str) -> None:
    record = {
        "terms_sha256": digest,
        "legal_version": _signin._printable(provenance.get("legal_version"), 128),
        "privacy_version": _signin._printable(provenance.get("privacy_version"), 128),
        "accepted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "solver_version": solver_version,
    }
    solver_install._write_file(_terms_path(), json.dumps(record, indent=2) + "\n")


# --- the solver step ---------------------------------------------------------------

@dataclasses.dataclass
class _Fetched:
    release: dict
    archive: Path
    terms: dict
    provenance: dict
    digest: str


@contextlib.contextmanager
def _verified_download(service: str, token: str, record: Optional[dict], *, quiet: bool = False):
    """Ask for a fresh link, download the archive into the solver home and
    check it: SHA-256 before reading anything, then provenance against the
    build the service named and the EULA at its root. Yields a
    :class:`_Fetched`, or None when the answer with the link names the
    installed build or an older one (said, unless ``quiet``). The download is
    deleted on leaving, whatever happens."""
    # A fresh link, asked for just before the download: it lives minutes.
    release, token = _ask(service, token, link=True, record=record)
    action = _solver_action(record, release)
    if action != "install":
        if not quiet:
            print(_up_to_date_line(record, release) if action == "current"
                  else _older_line(record, release))
        yield None
        return
    url = release["download_url"]
    if urllib.parse.urlsplit(url).scheme.lower() not in _DOWNLOAD_SCHEMES:
        raise UpgradeError("The PhotonHub service returned a download link that is not https; "
                           "nothing was downloaded.")
    if release["bytes"] > solver_install._MAX_DOWNLOAD_BYTES:
        raise UpgradeError(f"The solver archive is larger than the {solver_install._MAX_DOWNLOAD_BYTES}-byte "
                           "download limit; nothing was downloaded.")
    home = solver_install.solver_home()
    solver_install._make_folder(home)
    descriptor, name = tempfile.mkstemp(prefix="download-", suffix=".tar.gz", dir=str(home))
    os.close(descriptor)
    archive = Path(name)
    try:
        offered = _build(release["version"], release["git_sha"])
        print(f"Downloading solver {offered} for {release['platform']} "
              f"({release['bytes'] / 1e6:.1f} MB).", flush=True)
        solver_install._download(urllib.request.Request(url), archive, _DOWNLOAD_TIMEOUT_S)
        actual = solver_install._sha256_file(archive)
        if actual != release["sha256"]:
            raise UpgradeError(
                f"The download does not match the SHA-256 the PhotonHub service gave (expected "
                f"{release['sha256']}, got {actual}); nothing was installed.")
        terms, provenance = _archive_documents(archive)
        _check_provenance(provenance, release)
        if REQUIRED_TERMS not in terms:
            raise UpgradeError(
                f"The archive carries no {REQUIRED_TERMS} at its root, so it is not an archive "
                "PhotonHub produced; nothing was installed.")
        yield _Fetched(release, archive, terms, provenance, terms_digest(terms))
    finally:
        archive.unlink(missing_ok=True)


def _accept_ahead(service: str, token: str, record: Optional[dict], *, accept_terms: bool) -> Optional[str]:
    """Before the client moves: fetch and check the solver the service names,
    and have its terms accepted, so nothing the solver step can refuse is
    found only after pip. Returns the accepted terms' digest, for the new
    client; None when the answer with the link offers nothing to install."""
    with _verified_download(service, token, record, quiet=True) as fetched:
        if fetched is None:
            return None
        _accept(fetched.terms, fetched.digest, accept_terms=accept_terms)
        return fetched.digest


def _solver_step(service: str, token: str, record: Optional[dict], *, accept_terms: bool,
                 accepted_digest: Optional[str] = None) -> int:
    with _verified_download(service, token, record) as fetched:
        if fetched is None:
            return 0
        newly_accepted = _accept(fetched.terms, fetched.digest, accept_terms=accept_terms,
                                 accepted_digest=accepted_digest)
        # The service's build, checked: a folder of the same name can only be
        # an earlier install of these bytes (left by a rollback), so it is
        # replaced rather than refused.
        installed = solver_install.install_archive(
            fetched.archive, expected_sha256=fetched.release["sha256"], force=True)
    if newly_accepted:
        try:
            _record_terms(fetched.digest, fetched.provenance, fetched.release["version"])
        except OSError as exc:
            print(f"{_name()}: the accepted terms could not be recorded ({exc}); they will "
                  "be shown again next time.", file=sys.stderr)
    return _report(installed, record)


def _info(path: str) -> dict:
    from ._env import without_credentials
    proc = subprocess.run([path, "info"], capture_output=True, text=True, timeout=_INFO_TIMEOUT_S,
                          env=without_credentials(os.environ), check=False)
    if proc.returncode != 0:
        raise UpgradeError(f"`{path} info` exited {proc.returncode}: {proc.stderr.strip()[:400]}")
    try:
        info = json.loads(proc.stdout)
    except ValueError as exc:
        raise UpgradeError(f"`{path} info` printed no JSON") from exc
    if not isinstance(info, dict):
        raise UpgradeError(f"`{path} info` printed no JSON object")
    return info


def _activate(path: str) -> None:
    """Activate the new solver's license now, by the path a local run takes
    (:func:`local_license.prepare_for_run`): a new solver version has none.
    It writes that version's license file, the licensing service's
    ``service-url`` and the entitlement record, and this computer's
    installation id when there is none yet; other versions' license files
    are left as they are."""
    from . import local_license
    local_license.prepare_for_run(Path(path))


def _report(installed: dict, previous: Optional[dict]) -> int:
    from ._cli import _print_record
    from ._env import env
    _print_record(installed, verb="Installed")
    has_previous = bool(previous) and previous.get("path") != installed["path"]
    previous = previous if has_previous else None
    try:
        info = _info(installed["path"])
    except (UpgradeError, OSError, subprocess.SubprocessError) as exc:
        return _fall_back(installed, previous, f"the installed solver does not run here: {exc}")
    version = _signin._printable(info.get("version"), 64) or "unknown"
    print(f"  The solver reports version {version}.")
    if info.get("local_license_required") is True:
        print(f"Activating the license for solver {version}.", flush=True)
    try:
        _activate(installed["path"])
    except Exception as exc:  # noqa: BLE001 - whatever stops it, the fallback must hold
        if previous is None:
            print(f"{_name()}: the license for solver {version} could not be activated now "
                  f"({exc}). It stays installed; its first run activates the license, which needs a "
                  "connection.", file=sys.stderr)
            return 0
        return _fall_back(installed, previous,
                          f"the license for solver {version} could not be activated: {exc}",
                          retry=True)
    if previous:
        print(f"Previous solver {_build(previous.get('version'), previous.get('git_sha'))} is kept. "
              "To go back to it:")
        print(f"  photonhub link-solver {shlex.quote(previous['path'])}")
    if env("SOLVER"):
        print("Note: PHOTONHUB_SOLVER is set, so runs use that solver, not this one, until it is unset.")
    return 0


def _fall_back(installed: dict, previous: Optional[dict], why: str, *, retry: bool = False) -> int:
    """The new solver cannot be used: write the previous record back exactly,
    or say how to remove the new one when there was none. Returns 1."""
    print(f"{_name()}: {why}", file=sys.stderr)
    folder = Path(installed["path"]).parent
    while folder.parent.name != "versions" and folder.parent != folder:
        folder = folder.parent
    again = f" Run `{_name()} --solver-only` to try again." if retry else ""
    if previous:
        try:
            # The previous record exactly as it was, so `which-solver` still
            # names where it came from and what was checked.
            solver_install._write_pointer(previous)
        except OSError as exc:
            print(f"{_name()}: the previous solver could not be used again ({exc}). Run "
                  f"`photonhub link-solver <path>` with a solver that runs here.", file=sys.stderr)
            return 1
        print(f"{_name()}: switched back to the previous solver "
              f"{_build(previous.get('version'), previous.get('git_sha'))}, {previous['path']}. "
              f"The new one stays in {folder}.{again}", file=sys.stderr)
        return 1
    print(f"{_name()}: there is no previous solver to go back to. Run `photonhub "
          f"uninstall-solver` to stop using the new one, and delete {folder} to remove it.",
          file=sys.stderr)
    return 1


# --- photonhub whoami ----------------------------------------------------------------

def _solver_note_now(timeout: float) -> Optional[str]:
    state = _signin.load(secrets=False)
    # A sign-in kept in the system keyring is never read here: whoami does not
    # unlock a keyring.
    if state is None or state.storage != "file" or not state.entitlements.get("local_cpu"):
        return None
    # The saved credential only, as session.json holds it for a file sign-in:
    # no keyring, no refresh, no new credential and no lock, so this never
    # changes the sign-in.
    secret = state.secrets.get("local_credential")
    if not _signin._usable(state.local_credential, secret):
        return None
    record = solver_install.installed_record()
    release = ask(state.service, secret, link=False, record=record, timeout=timeout)
    if _solver_action(record, release) != "install":
        return None
    same_version = bool(record) and _version_key(record.get("version")) == _version_key(release["version"])
    name = _build(release["version"], release["git_sha"]) if same_version else release["version"]
    return f"Solver {name} is available: run photonhub upgrade"


def solver_note(timeout: Optional[float] = None) -> Optional[str]:
    """The whoami line saying a newer solver is available, or None: when not
    signed in with local solver access, when up to date, on any failure, and
    when the answer takes longer than ``timeout`` (default
    :data:`WHOAMI_TIMEOUT_S`). Never raises.

    The work runs on a daemon thread joined for at most ``timeout``, so a
    name lookup or a keyring that does not answer cannot hold whoami up."""
    limit = WHOAMI_TIMEOUT_S if timeout is None else timeout
    result = []

    def work():
        try:
            result.append(_solver_note_now(limit))
        except Exception:  # noqa: BLE001 - a hint, never an error
            pass

    thread = threading.Thread(target=work, name="photonhub-whoami-release", daemon=True)
    thread.start()
    thread.join(limit)
    return result[0] if result and not thread.is_alive() else None
