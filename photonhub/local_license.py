"""Activation and offline-license storage for the local CPU solver.

Cloud credentials never enter the solver process. A newly received license is
verified by that exact solver before replacing the last usable license.

The license belongs to the computer and is shared by the SDK and Workbench.
Each client marks its own sign-out in the license folder (``signed-out.sdk``,
``signed-out.workbench``); a run stops only when no client holds a session,
when the legacy ``signed-out`` marker says every client signed out, or when
the computer was deactivated (``deactivated``). The solver applies the same
rule next to the license file.

Inside Workbench (its local server and notebook workers) the SDK neither
activates nor renews: Workbench keeps the shared license with its own
sign-in.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import functools
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat as _stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from ._env import without_credentials
from ._folders import make_folders

MAX_LICENSE = 16 * 1024
_ID = re.compile(r"[0-9a-f]{32}\Z")
_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+\Z")
_CODE = re.compile(r"[a-z0-9_]{1,64}\Z")
_renew_lock = threading.Lock()
_next_renew_attempt = 0.0

#: Markers in the license folder. The two client markers are written by each
#: client's own sign-out; the legacy marker means every client signed out.
SDK_SIGNED_OUT = "signed-out.sdk"
WORKBENCH_SIGNED_OUT = "signed-out.workbench"
ALL_SIGNED_OUT = "signed-out"
DEACTIVATED = "deactivated"
#: The licenses an explicit activation installed with a credential that is
#: not the SDK sign-in's (``photonhub license activate`` or ``renew`` with
#: PHOTONHUB_LOCAL_SOLVER_TOKEN, a remembered or a typed credential), each by
#: the SHA-256 of its file: such a license belongs to no sign-in, so a logout
#: with no saved sign-in keeps it. Any other writer of that file (a renewal
#: with the sign-in's credential, Workbench, a hand edit) breaks the match, so
#: the marker describes one license, never an event. A sign-out and a
#: deactivation remove it.
EXPLICIT_ACTIVATION = "activated.explicit"
EXPLICIT_LOCK = ".activated.explicit.lock"
_LICENSE_NAME = re.compile(r"license(?:-[0-9]+\.[0-9]+\.[0-9]+)?\.json\Z")
#: The plan the service last reported for this computer's license, written by
#: each SDK activation or renewal.
ENTITLEMENT_FILE = "entitlement.json"
ENTITLEMENT_KINDS = ("education", "paid", "trial", "closed_test")
# An ISO 8601 UTC time as the service and Workbench write it: a full date and
# time, optional fraction, and Z or +00:00 only.
_UTC_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?(?:Z|\+00:00)\Z")
_ACCOUNT = re.compile(r"[A-Za-z0-9_.-]{1,128}\Z")
#: When the SDK last tried an automatic renewal, for every process here.
RENEWAL_STAMP = "renewal-attempt.sdk"
#: A license this close to expiry is renewed before a run rather than after.
_RUN_MARGIN_S = 60
#: The solver accepts a lease this long before its start (a slow clock).
_CLOCK_SKEW_S = 24 * 60 * 60
#: Automatic SDK renewals on this computer are at least this far apart.
_RENEWAL_INTERVAL_S = 900
#: A Workbench sign-in lasts at most 30 days from sign-in (the service's cap
#: for Workbench sessions); one more day covers the save made just before it.
WORKBENCH_SESSION_CAP_S = 31 * 24 * 60 * 60
#: How a solver that needs a license refuses a run it was handed none for.
#: Its other refusals (an expired license, the clock, a signature, a
#: deactivated computer) begin the same way and end differently.
_NO_LICENSE_REFUSAL = "local license denied: local license is required"
#: The variables a caller sets to hand the solver a license of its own choice;
#: with either one set the SDK passes none of this computer's.
_CALLER_LICENSE_ENV = ("PHOTONHUB_LOCAL_LICENSE_FILE", "PHOTONHUB_LOCAL_LICENSE_INSTALLATION_ID")
_info_cache: dict = {}


class LicenseError(RuntimeError):
    """A licensing step failed. ``status`` is the service's HTTP status and
    ``code`` its error code, when the service answered."""

    def __init__(self, message: str, *, status: int | None = None,
                 code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


class LicenseNotRequired(LicenseError):
    """The selected solver runs without a local license."""


def license_home() -> Path:
    override = os.environ.get("PHOTONHUB_LICENSE_HOME")
    return Path(override).expanduser().absolute() if override else Path.home() / ".photonhub" / "local-license"


def _directory() -> Path:
    root = license_home()
    # A missing ~/.photonhub is made with no group or other write as well.
    make_folders(root, 0o700)
    return root


def _present(path: Path) -> bool:
    """Whether a marker exists. One that cannot be checked, in a folder that
    cannot be read, counts as present, as in the solver and Workbench."""
    try:
        os.stat(path)
        return True
    except (FileNotFoundError, NotADirectoryError):
        return False
    except (OSError, ValueError):
        return True


def _is_file(path: Path) -> bool:
    try:
        return _stat.S_ISREG(os.stat(path).st_mode)
    except (OSError, ValueError):
        return False


def folder_unreadable(root: Path | None = None) -> bool:
    """Whether the license folder exists but cannot be searched. Like the
    solver, a run needs only to reach files by name, not to list them."""
    root = license_home() if root is None else root
    try:
        mode = os.stat(root).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return False  # created by the first activation
    except (OSError, ValueError):
        return True
    return not (_stat.S_ISDIR(mode) and os.access(root, os.X_OK))


def _unreadable_error(root: Path) -> LicenseError:
    return LicenseError(
        f"The local license folder {root} cannot be read, so local runs are blocked. "
        "Make it readable by your user again (or set PHOTONHUB_LICENSE_HOME to a folder you own).")


def runs_blocked(root: Path | None = None) -> bool:
    """Whether the markers stop local runs: the solver's own rule. An
    unreadable folder blocks them."""
    root = license_home() if root is None else root
    return (_present(root / DEACTIVATED) or _present(root / ALL_SIGNED_OUT)
            or (_present(root / SDK_SIGNED_OUT) and _present(root / WORKBENCH_SIGNED_OUT)))


def _sdk_renewal_blocked(root: Path) -> bool:
    """Whether the SDK may not renew or activate on its own: the computer was
    deactivated, every client signed out, or the SDK signed out."""
    return any(_present(root / name) for name in (DEACTIVATED, ALL_SIGNED_OUT, SDK_SIGNED_OUT))


def in_workbench() -> bool:
    """Whether this process is Workbench's local server (started with its
    private cloud configuration) or one of its notebook workers. Workbench
    keeps the shared license with its own sign-in, so the SDK's sign-in and
    keyring are not used here."""
    from .cloud import config
    return bool(config._NOTEBOOK_WORKER_MODE or config._PRIVATE_DELIVERY_MODE)


def workbench_session_path() -> Path:
    """Where Workbench keeps its saved sign-in on this computer."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".config"
    return base / "PhotonHub" / "credentials" / "beta-session.v1.json"


def workbench_signed_in() -> bool:
    """Whether Workbench holds a sign-in on this computer: it has saved one,
    has not marked its sign-out, and saved it within the last 31 days.

    Workbench encrypts its session, so its expiry cannot be read here. A
    Workbench sign-in ends at most 30 days after it began, and Workbench
    saves the session file when it signs in, so a file last written more
    than 31 days ago belongs to a sign-in that has ended, even when it ended
    without a sign-out. A younger file counts as signed in."""
    root = license_home()
    if _present(root / WORKBENCH_SIGNED_OUT) or _present(root / ALL_SIGNED_OUT):
        return False
    try:
        session = os.stat(workbench_session_path())
    except (OSError, ValueError):
        return False
    return _stat.S_ISREG(session.st_mode) and time.time() - session.st_mtime < WORKBENCH_SESSION_CAP_S


def has_installation() -> bool:
    """Whether this computer already has a local installation identity."""
    return _is_file(license_home() / "installation-id")


def license_files() -> list[Path]:
    """The cached license files on this computer, each solver version's and
    the legacy ``license.json``; none when the folder cannot be read."""
    root = license_home()
    try:
        found = sorted(path for path in root.glob("license-*.json") if _LICENSE_NAME.fullmatch(path.name))
    except OSError:
        return []
    return [path for path in found if _is_file(path)] + (
        [root / "license.json"] if _is_file(root / "license.json") else [])


def has_licenses() -> bool:
    """Whether a cached license file of any solver version is on this
    computer."""
    return bool(license_files())


def _explicit_stamps(root: Path) -> dict | None:
    """File name -> the SHA-256 digests the record names for it (more than
    one only while an explicit install is under way); None when the marker
    cannot be read now. A damaged marker binds nothing."""
    try:
        raw = (root / EXPLICIT_ACTIVATION).read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError):
        return None
    try:
        document = json.loads(raw)
        stamps = document["licenses"] if document.get("version") == 1 else {}
        if not isinstance(stamps, dict):
            raise ValueError
    except (ValueError, TypeError, KeyError, AttributeError):
        return {}
    found = {}
    for name, digests in stamps.items():
        if isinstance(digests, str):
            digests = [digests]
        if (isinstance(name, str) and _LICENSE_NAME.fullmatch(name) and isinstance(digests, list)
                and all(isinstance(digest, str) for digest in digests)):
            found[name] = list(digests)
    return found


def explicit_licenses() -> list[Path] | None:
    """The license files on disk that an explicit activation with a
    credential other than the SDK sign-in's installed, unchanged since. None
    when that cannot be checked (the marker or a license cannot be read), so
    nothing is removed on a guess."""
    root = license_home()
    stamps = _explicit_stamps(root)
    if stamps is None:
        return None
    kept = []
    for path in license_files():
        if path.name not in stamps:
            continue
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return None
        if digest in stamps[path.name]:
            kept.append(path)
    return kept


@contextlib.contextmanager
def _record_lock(root: Path):
    """Serialize every change to the record of explicit activations, across
    processes (two activations of different versions, or the background
    renewal and a command, would otherwise each drop the other's stamp)."""
    fd = os.open(root / EXPLICIT_LOCK, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            import fcntl
        except ImportError:  # Windows: waits up to about ten seconds
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # closing releases the lock


def _write_stamps(root: Path, stamps: dict) -> None:
    if stamps:
        _atomic_bytes(root / EXPLICIT_ACTIVATION,
                      json.dumps({"version": 1, "licenses": stamps}, sort_keys=True).encode("ascii"))
    else:
        (root / EXPLICIT_ACTIVATION).unlink(missing_ok=True)


def _stamp_before_install(root: Path, name: str, document: bytes) -> str:
    """Record, before the install, that the license about to be installed as
    ``name`` is an explicit one, keeping the digest of the one on disk until
    the install is done: a stop between the two leaves whichever file is
    there recorded. Raises OSError when the record cannot be read or written,
    so an explicit license is never installed unrecorded."""
    digest = hashlib.sha256(document).hexdigest()
    with _record_lock(root):
        stamps = _explicit_stamps(root)
        if stamps is None:
            raise OSError(f"The record of explicit activations in {root} cannot be read.")
        stamps[name] = sorted(set(stamps.get(name, [])) | {digest})
        _write_stamps(root, stamps)
    return digest


def _stamp_after_install(root: Path, name: str, digest: str | None) -> None:
    """After the install: the entry names only the file now on disk (an
    explicit one, ``digest``), or goes (``None``: the sign-in's credential).
    Best effort: a digest left behind names bytes no longer on disk."""
    try:
        with _record_lock(root):
            stamps = _explicit_stamps(root)
            if stamps is None:
                return
            if digest is not None:
                stamps[name] = [digest]
            else:
                stamps.pop(name, None)
            _write_stamps(root, stamps)
    except OSError:
        pass


def _saved_identity(root: Path) -> str | None:
    """This computer's installation identity, without creating one."""
    try:
        value = (root / "installation-id").read_text(encoding="ascii")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise LicenseError("The local installation identity could not be read.") from exc
    if not _ID.fullmatch(value):
        raise LicenseError("The local installation identity is damaged. Contact support before resetting it.")
    return value


def installation_id() -> str:
    root = _directory()
    path = root / "installation-id"
    if not path.exists():
        fd, temporary = tempfile.mkstemp(prefix=".identity-", dir=root)
        try:
            with os.fdopen(fd, "w", encoding="ascii") as file:
                file.write(secrets.token_hex(16))
                file.flush()
                os.fsync(file.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass  # Another process installed a complete identity first.
            except OSError as exc:
                raise LicenseError("The local license directory must support creating hard links. Use a local user profile or contact support.") from exc
        finally:
            try:
                Path(temporary).unlink(missing_ok=True)
            except OSError:
                pass  # The installed identity is already complete.
    value = path.read_text(encoding="ascii")
    if not _ID.fullmatch(value):
        raise LicenseError("The local installation identity is damaged. Contact support before resetting it.")
    return value


def _environment(path: Path, identity: str) -> dict[str, str]:
    return {**without_credentials(os.environ), "PHOTONHUB_LOCAL_LICENSE_FILE": str(path),
            "PHOTONHUB_LOCAL_LICENSE_INSTALLATION_ID": identity}


def solver_info(solver: Path) -> dict:
    """The solver's ``info``, asked once per binary in a process: the answer
    is kept by path, size, modification time and file identity, so a
    replaced binary is asked again."""
    try:
        found = os.stat(solver)
        key = (os.path.abspath(solver), found.st_size, found.st_mtime_ns, found.st_ino)
    except (OSError, ValueError):
        key = None
    cached = _info_cache.get(key) if key is not None else None
    if cached is not None:
        if cached is LicenseNotRequired:
            raise LicenseNotRequired("The selected solver does not require a local license.")
        return dict(cached)
    try:
        result = subprocess.run([str(solver), "info"], capture_output=True, text=True,
                                timeout=15, env=without_credentials(os.environ), check=True)
        info = json.loads(result.stdout)
        if not isinstance(info, dict) or not _VERSION.fullmatch(info.get("version", "")):
            raise ValueError()
        if info.get("local_license_required") is not True:
            if key is not None:
                _info_cache[key] = LicenseNotRequired
            raise LicenseNotRequired("The selected solver does not require a local license.")
        if key is not None:
            _info_cache[key] = dict(info)
        return info
    except LicenseError:
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise LicenseError("Could not read the selected solver's license profile.") from exc


def _verify(solver: Path, path: Path, identity: str) -> None:
    try:
        result = subprocess.run([str(solver), "license-status"], capture_output=True, text=True,
                                timeout=15, env=_environment(path, identity))
        response = json.loads(result.stdout)
        if result.returncode != 0 or response.get("valid") is not True:
            reason = response.get("reason")
            if isinstance(reason, str) and len(reason) <= 200 and reason.isprintable():
                raise LicenseError(f"The solver rejected the license: {reason}.")
            raise LicenseError("The solver rejected the license for this installation or version.")
    except LicenseError:
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise LicenseError("Could not verify the local license with the selected solver.") from exc


def _license_path(version: str) -> Path:
    if not _VERSION.fullmatch(version):
        raise LicenseError("The local solver version is invalid.")
    return _directory() / f"license-{version}.json"


def _usable_claims(path: Path, version: str, identity: str | None) -> dict | None:
    """The claims of the license at ``path`` when the solver would accept
    them now: version 1 of the local CPU product, this solver version and
    installation, started (allowing the solver's slow-clock tolerance) and
    not about to expire. The signature is the solver's to check."""
    try:
        claims = json.loads(json.loads(path.read_text(encoding="utf-8"))["payload"])
        now = time.time()
        if (isinstance(claims, dict) and type(claims.get("version")) is int and claims["version"] == 1
                and claims.get("product") == "local-cpu" and claims.get("solver_version") == version
                and identity is not None and claims.get("installation_id") == identity
                and int(claims["not_before"]) <= now + _CLOCK_SKEW_S
                and int(claims["expires_at"]) > now + _RUN_MARGIN_S):
            return {**claims, "renew_after": int(claims["renew_after"])}
    except (OSError, ValueError, KeyError, TypeError, UnicodeError):
        pass
    return None


def _atomic_bytes(path: Path, content: bytes) -> None:
    fd, name = tempfile.mkstemp(prefix=".license-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, path)
    finally:
        try:
            os.unlink(name)
        except OSError:
            pass


def _loopback(hostname: str) -> bool:
    from .cloud.config import _is_loopback_host
    return _is_loopback_host(hostname)


def _service_url(url: str) -> str:
    """The service origin: HTTPS, or plain HTTP on this computer's loopback
    interface for a development server, as for the cloud client."""
    if (not isinstance(url, str) or not url or len(url) > 2048 or not url.isascii()
            or any(c.isspace() or ord(c) < 32 for c in url)):
        raise LicenseError("The licensing service must be an HTTPS origin.")
    try:
        parsed = urllib.parse.urlsplit(url)
        parsed.port  # reject malformed port numbers before constructing a request
    except ValueError as exc:
        raise LicenseError("The licensing service must be an HTTPS origin.") from exc
    secure = parsed.scheme == "https" or (
        parsed.scheme == "http" and bool(parsed.hostname) and _loopback(parsed.hostname))
    if (not secure or not parsed.hostname or parsed.username or parsed.password
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise LicenseError("The licensing service must be an HTTPS origin.")
    return origin(parsed)


def origin(parsed: urllib.parse.SplitResult) -> str:
    """A URL's origin as browsers write it (Workbench's ``URL.origin``): the
    scheme and host in lower case, and no default port, so ``https://Example.com:443``
    and ``https://example.com`` are one service."""
    scheme = parsed.scheme.lower()
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"  # an IPv6 address
    port = parsed.port
    if port is None or port == {"https": 443, "http": 80}.get(scheme):
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # a redirect is answered as an error, never followed


@functools.lru_cache(maxsize=1)
def _opener() -> urllib.request.OpenerDirector:
    """No redirects, and the cloud client's TLS context: default verification,
    with its CA bundle fallback for an interpreter that trusts no CA. Built
    once and shared by licensing and the sign-in."""
    from .cloud.client import _https_context
    return urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=_https_context()), _NoRedirect())


def _printable(value, limit: int = 300) -> str | None:
    if isinstance(value, str) and value and len(value) <= limit and all(" " <= c <= "~" for c in value):
        return value
    return None


def _request(service: str, token: str, operation: str, data: dict) -> dict:
    if not token or len(token) > 8192 or any(c.isspace() for c in token):
        raise LicenseError("The local solver credential is invalid.")
    from . import __version__
    from ._signin import client_platform
    req = urllib.request.Request(_service_url(service) + "/v1/local-licenses/" + operation,
        data=json.dumps(data, separators=(",", ":")).encode(),
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json",
                 "X-PhotonHub-Client-Version": __version__,
                 "X-PhotonHub-Platform": client_platform()}, method="POST")
    try:
        with _opener().open(req, timeout=10) as response:
            body = response.read(MAX_LICENSE * 2 + 1)
        if len(body) > MAX_LICENSE * 2:
            raise LicenseError("The licensing service returned an oversized response.")
        return json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        code = message = None
        try:
            error = json.loads(exc.read(4096)).get("error", {})
            if isinstance(error, dict):
                code = error.get("code") if isinstance(error.get("code"), str) and _CODE.fullmatch(error["code"]) else None
                message = _printable(error.get("message"))
        except (ValueError, AttributeError, OSError):
            pass
        # The service's own sentence says why and where to act (a trial that
        # ended, a payment, an education review); it is shown when readable.
        text = f"The licensing service declined the request ({code or exc.code})."
        if message:
            text = f"The licensing service declined the request ({code or exc.code}): {message}"
        raise LicenseError(text, status=exc.code, code=code) from exc
    except (OSError, ValueError) as exc:
        raise LicenseError("The licensing service could not be reached.") from exc


def _utc_time(value) -> bool:
    """Whether ``value`` is a real calendar date and time in UTC, written as
    Workbench accepts it (``Z`` or ``+00:00``, no other offset)."""
    if not isinstance(value, str) or len(value) > 64 or not _UTC_TIME.fullmatch(value):
        return False
    try:
        # At most six fractional digits for fromisoformat on every Python.
        _dt.datetime.fromisoformat(re.sub(r"(\.[0-9]{6})[0-9]+", r"\1", value))
    except ValueError:  # a day or hour out of range, such as 2026-02-30
        return False
    return True


def _parse_entitlement(value) -> dict | None:
    """The plan in a license answer or ``entitlement.json``: ``kind`` one of
    the four plans and ``ends_at`` a UTC time, null only for education (the
    rule Workbench applies). None when absent or malformed in any way."""
    if not isinstance(value, dict) or value.get("kind") not in ENTITLEMENT_KINDS:
        return None
    ends = value.get("ends_at")
    if ends is None:
        return {"kind": value["kind"], "ends_at": None} if value["kind"] == "education" else None
    if not _utc_time(ends):
        return None
    return {"kind": value["kind"], "ends_at": ends}


def _license_account(document: str) -> str | None:
    """The ``account_id`` claim of a license document, or None."""
    try:
        account = json.loads(json.loads(document)["payload"]).get("account_id")
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    return account if isinstance(account, str) and _ACCOUNT.fullmatch(account) else None


def _record_entitlement(root: Path, service: str, entitlement: dict | None,
                        account_id: str | None) -> None:
    """Keep the plan the service reported with the license, for the account
    the license names; forget an old one when the service reported none.

    ``entitlement.json`` is one compact JSON object with sorted keys:
    ``account_id`` (the license's ``account_id`` claim, the same id as the
    sign-in's account), ``ends_at``, ``kind``, ``recorded_at`` (Unix seconds)
    and ``service`` (the origin that issued it). Workbench writes the same."""
    path = root / ENTITLEMENT_FILE
    if entitlement is None or account_id is None:
        path.unlink(missing_ok=True)
        return
    record = {**entitlement, "account_id": account_id, "service": _service_url(service),
              "recorded_at": int(time.time())}
    _atomic_bytes(path, json.dumps(record, sort_keys=True, separators=(",", ":")).encode("ascii"))


def saved_entitlement(service: str | None = None, *, account_id: str | None = None) -> dict | None:
    """The plan last recorded on this computer (``kind``, ``ends_at``), only
    when it was issued by ``service`` and for ``account_id`` when they are
    given; None when unknown, unreadable or recorded for another service or
    account. A record without ``account_id`` never matches an account."""
    try:
        path = license_home() / ENTITLEMENT_FILE
        if os.stat(path).st_size > 4096:
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            return None
        entitlement = _parse_entitlement({"kind": record.get("kind"), "ends_at": record.get("ends_at")})
        if entitlement is None:
            return None
        if service is not None and _service_url(record.get("service")) != _service_url(service):
            return None
        if account_id is not None and record.get("account_id") != account_id:
            return None
        return entitlement
    except (OSError, ValueError, TypeError, AttributeError, UnicodeError, LicenseError):
        return None


def _current_license_id(root: Path, version: str, identity: str) -> str | None:
    """The ``license_id`` of this installation's current license: the one
    for ``version`` first, else any other version's (a slot keeps one
    ``license_id`` across renewals and versions). Sent with activate and
    renew for compatibility only: the service accepts it, authorizes nothing
    with it and refuses no mismatch."""
    candidates = [root / f"license-{version}.json"]
    try:
        candidates += sorted(path for path in root.glob("license-*.json") if path != candidates[0])
    except OSError:
        pass
    for path in candidates:
        try:
            claims = json.loads(json.loads(path.read_text(encoding="utf-8"))["payload"])
        except (OSError, ValueError, KeyError, TypeError, UnicodeError):
            continue
        if (isinstance(claims, dict) and claims.get("installation_id") == identity
                and isinstance(claims.get("license_id"), str) and _ID.fullmatch(claims["license_id"])):
            return claims["license_id"]
    return None


def activate(solver: Path, service: str, token: str, *, renew: bool = False,
             background: bool = False, explicit: bool | None = None) -> dict:
    """Ask the service for a license for this installation and solver version,
    verify it with that solver, then install it. Returns :func:`status` with
    the plan the service reported under ``entitlement`` (None when it sent
    none).

    An explicit activation (``background=False``, ``photonhub license``)
    signs this computer in: it clears the SDK's sign-out marker, the legacy
    one and a deactivation. Any other (``background=True``: the renewal, a
    run, and ``photonhub login``, which clears the markers itself under the
    sign-in lock) never touches those, and stops when one says signed out,
    before and after installing, so a sign-out that lands meanwhile always
    wins. ``explicit`` says whether the credential was one other than the
    SDK sign-in's (True: recorded in :data:`EXPLICIT_ACTIVATION` before the
    install, with the old digest kept until it is done) or the sign-in's
    (False: that file's entry goes after the install); None leaves the
    record alone, and a license installed then no longer matches it."""
    info = solver_info(solver)
    identity = installation_id()
    root = _directory()
    if background and _sdk_renewal_blocked(root):
        raise LicenseError("Local authorization was signed out.")
    body = {"installation_id": identity, "solver_version": info["version"]}
    current = _current_license_id(root, info["version"], identity)
    if current is not None:
        body["license_id"] = current
    try:
        result = _request(service, token, "renew" if renew else "activate", body)
    except LicenseError as exc:
        if renew and exc.status == 403 and exc.code == "local_license_inactive":
            raise LicenseError(
                "This computer's installation is no longer active on the service (it was "
                "released). Activate it again with `photonhub license activate`; a local run "
                "does so when the license ends.", status=exc.status, code=exc.code) from exc
        raise
    document = result.get("license") if isinstance(result, dict) else None
    if not isinstance(document, str) or len(document.encode("utf-8")) > MAX_LICENSE:
        raise LicenseError("The licensing service returned an invalid license.")
    entitlement = _parse_entitlement(result.get("entitlement"))
    fd, candidate = tempfile.mkstemp(prefix=".candidate-", dir=root)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(document.encode("utf-8"))
            file.flush()
            os.fsync(file.fileno())
        _verify(solver, Path(candidate), identity)
        if background and _sdk_renewal_blocked(root):
            raise LicenseError("Local authorization was signed out while the license was being installed.")
        destination = _license_path(info["version"])
        stamped = _stamp_before_install(root, destination.name, document.encode("utf-8")) if explicit else None
        os.replace(candidate, destination)
        if explicit is not None:
            _stamp_after_install(root, destination.name, stamped)
        if background and _sdk_renewal_blocked(root):
            # Signed out while this renewal was in flight, after the sign-out
            # removed the licenses. With no other client signed in nobody may
            # use a lease here, so the one just installed goes too; while
            # Workbench holds a sign-in, the lease is its and stays.
            if _present(root / DEACTIVATED) or not workbench_signed_in():
                destination.unlink(missing_ok=True)
            raise LicenseError("Local authorization was signed out while the license was being installed.")
        if not background:
            for name in (SDK_SIGNED_OUT, ALL_SIGNED_OUT, DEACTIVATED):
                (root / name).unlink(missing_ok=True)
        _atomic_bytes(root / "service-url", _service_url(service).encode("ascii"))
        _record_entitlement(root, service, entitlement, _license_account(document))
    finally:
        try:
            os.unlink(candidate)
        except OSError:
            pass
    return {**status(solver), "entitlement": entitlement}


def status(solver: Path) -> dict:
    """This computer's license for ``solver``, verified by that solver. Only
    reads: no folder or installation identity is created."""
    info = solver_info(solver)
    root = license_home()
    if folder_unreadable(root):
        raise _unreadable_error(root)
    identity = _saved_identity(root)
    if identity is None:
        raise LicenseError("This computer has no local solver license yet. Sign in with "
                           "`photonhub login`; it is set up at your first local run.")
    if runs_blocked(root):
        raise LicenseError("Local authorization was signed out; activate again.")
    if not _VERSION.fullmatch(info["version"]):
        raise LicenseError("The local solver version is invalid.")
    path = root / f"license-{info['version']}.json"
    _verify(solver, path, identity)
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
        claims = json.loads(envelope["payload"])
        return {"installation_id": identity, "solver_version": claims["solver_version"],
                "expires_at": claims["expires_at"], "renew_after": claims["renew_after"],
                "account_id": claims.get("account_id")}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LicenseError("The local license could not be read.") from exc


def remove_licenses(*, keep=()) -> None:
    """Delete every cached license on this computer (each solver version)
    but those in ``keep``, and the plan recorded with them unless it belongs
    to the account of a license kept."""
    root = license_home()
    if not root.is_dir():
        return
    kept = {Path(path).name for path in keep}
    for path in list(root.glob("license-*.json")) + [root / "license.json"]:
        if path.name not in kept:
            path.unlink(missing_ok=True)
    if not kept or _plan_account(root) not in _license_accounts(root, kept):
        (root / ENTITLEMENT_FILE).unlink(missing_ok=True)


def _plan_account(root: Path) -> str | None:
    try:
        record = json.loads((root / ENTITLEMENT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    return record.get("account_id") if isinstance(record, dict) else None


def _license_accounts(root: Path, names) -> set:
    """The accounts the licenses ``names`` were issued to."""
    accounts = set()
    for name in names:
        try:
            accounts.add(_license_account((root / name).read_text(encoding="utf-8")))
        except (OSError, UnicodeError):
            continue
    return accounts - {None}


def deactivate(service: str, token: str) -> None:
    """Deactivate this computer for every client: release the service slot,
    mark the computer deactivated and remove its licenses."""
    _request(service, token, "deactivate", {"installation_id": installation_id()})
    _atomic_bytes(_directory() / DEACTIVATED, b"deactivated\n")
    _atomic_bytes(_directory() / ALL_SIGNED_OUT, b"signed-out\n")
    remove_licenses()
    (_directory() / EXPLICIT_ACTIVATION).unlink(missing_ok=True)


def release_installation(service: str, token: str) -> None:
    """Release this computer's service slot, for a sign-out with no other
    client signed in. Unlike :func:`deactivate`, the next explicit sign-in of
    either client may activate again. Only the installation id is read: the
    caller removes the license files, so a folder that cannot be written
    never stops the release."""
    _request(service, token, "deactivate", {"installation_id": installation_id()})


def mark_sdk_signed_out() -> None:
    """Write the SDK's own sign-out marker, and forget explicit activations
    whether or not that write worked: the sign-out ends the SDK's local use
    whatever made the license. A record that cannot be removed is not
    reported: it names only licenses the sign-out removes next, and when the
    folder refuses that removal too, the sign-out reports that instead.
    Workbench keeps running while it holds a sign-in of its own."""
    root = _directory()
    try:
        _atomic_bytes(root / SDK_SIGNED_OUT, b"signed-out\n")
    finally:
        try:
            (root / EXPLICIT_ACTIVATION).unlink(missing_ok=True)
        except OSError:
            pass


def mark_sdk_signed_in() -> None:
    """``photonhub login`` signed this computer in explicitly: clear the SDK's
    marker, the legacy every-client marker and a deactivation. Workbench's
    own marker stays, and so does the record of explicit activations: a
    license login installs no longer matches it, one login did not replace
    stays explicit."""
    root = _directory()
    for name in (SDK_SIGNED_OUT, ALL_SIGNED_OUT, DEACTIVATED):
        (root / name).unlink(missing_ok=True)


def _secure_keyring():
    try:
        import keyring
        backend = keyring.get_keyring()
        if backend.__class__.__module__ not in {
            "keyring.backends.macOS", "keyring.backends.Windows", "keyring.backends.SecretService",
        }:
            return None
        return keyring
    except Exception:  # no usable or unlocked operating-system backend
        return None


def _signed_in_token(service: str, *, refresh: bool = True) -> str | None:
    """The local-solver credential of the SDK sign-in for ``service``, if any.
    With ``refresh=False`` only a saved, usable credential is returned and
    the sign-in is never refreshed."""
    from . import _signin
    try:
        return _signin.local_solver_token(service, refresh=refresh)
    except _signin.SignInError:
        return None


def credential(service: str) -> str:
    return credential_with_source(service)[0]


def credential_with_source(service: str) -> tuple[str, bool]:
    """The credential for ``photonhub license``, and whether it is the SDK
    sign-in's: PHOTONHUB_LOCAL_SOLVER_TOKEN, the sign-in, the legacy
    remembered entry, or a hidden prompt, in that order."""
    token = os.environ.get("PHOTONHUB_LOCAL_SOLVER_TOKEN")
    if token:
        return token, False
    token = _signed_in_token(service)
    if token:
        return token, True
    store = _secure_keyring()
    if store:
        try:
            token = store.get_password("PhotonHub local solver", _service_url(service))
            if token:
                return token, False
        except Exception:  # a locked OS keyring requires interactive renewal
            pass
    return getpass.getpass("Local solver credential: "), False


def remember_credential(service: str, token: str) -> None:
    store = _secure_keyring()
    if store is None:
        raise LicenseError("OS credential storage is unavailable. Install photonhub[license] and unlock the system keyring, or renew manually.")
    try:
        store.set_password("PhotonHub local solver", _service_url(service), token)
    except Exception as exc:
        raise LicenseError("The operating system could not securely store the local solver credential.") from exc


def forget_credential(service: str) -> None:
    store = _secure_keyring()
    if store:
        try:
            store.delete_password("PhotonHub local solver", _service_url(service))
        except Exception:
            pass


def _activate_signed_in(solver: Path, service: str, token: str, *, renew: bool) -> dict:
    """An automatic activation or renewal with the SDK sign-in's credential,
    minting a fresh credential once when the service no longer accepts it."""
    from . import _signin
    try:
        return activate(solver, service, token, renew=renew, background=True)
    except LicenseError as exc:
        if exc.status != 401:
            raise
        fresh = _signin.remint_local_credential(service, token)
        if not fresh:
            raise
        return activate(solver, service, fresh, renew=renew, background=True)


def _try_lock(fd: int) -> bool:
    """Take an exclusive lock on ``fd`` without waiting."""
    try:
        import fcntl
    except ImportError:  # Windows
        import msvcrt
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _claim_renewal_attempt(root: Path) -> bool:
    """Record an automatic renewal attempt for every process on this
    computer. False when another process made one within the interval or is
    deciding now, so many short scripts make one attempt, not one each."""
    try:
        fd = os.open(root / RENEWAL_STAMP, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError:
        return True  # nowhere to record it: the per-process limit still holds
    try:
        if not _try_lock(fd):
            return False
        try:
            last = float(os.read(fd, 64).decode("ascii").strip() or 0)
        except (OSError, ValueError, UnicodeError):
            last = 0.0
        now = time.time()
        if 0 <= now - last < _RENEWAL_INTERVAL_S:
            return False
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        os.write(fd, f"{int(now)}\n".encode("ascii"))
        return True
    except OSError:
        return True
    finally:
        os.close(fd)  # closing releases the lock


def _note_refused(service: str, token: str) -> None:
    from . import _signin
    try:
        _signin.mark_local_credential_refused(service, token)
    except (_signin.SignInError, OSError):
        pass


def maybe_renew_in_background(solver: Path) -> None:
    """Best-effort renewal never blocks or prevents an authorized local run.

    The renewal thread never refreshes the SDK sign-in. A refresh rotates the
    refresh token, and a process that exits while the thread waits for the
    answer would leave the next one presenting a token the service already
    rotated, which the service takes for theft and answers by ending the
    whole sign-in. The thread uses the saved local-solver credential only; a
    run's own thread keeps the sign-in and that credential fresh
    (:func:`prepare_for_run`)."""
    global _next_renew_attempt
    if in_workbench():
        return
    root = license_home()
    if _sdk_renewal_blocked(root) or not _is_file(root / "service-url"):
        return
    if time.monotonic() < _next_renew_attempt or not _renew_lock.acquire(blocking=False):
        return
    _next_renew_attempt = time.monotonic() + _RENEWAL_INTERVAL_S
    def run():
        try:
            version = solver_info(solver)["version"]
            claims = json.loads(json.loads(_license_path(version).read_text())["payload"])
            if time.time() < claims["renew_after"]:
                return
            if not _claim_renewal_attempt(root):
                return
            service = service_url()
            token = _signed_in_token(service, refresh=False)
            if token:
                try:
                    activate(solver, service, token, renew=True, background=True)
                except LicenseError as exc:
                    if exc.status == 401:
                        _note_refused(service, token)  # the next run mints a new one
                return
            store = _secure_keyring()
            if not store:
                return
            token = store.get_password("PhotonHub local solver", service)
            if token:
                # A remembered credential is not the sign-in's: the renewed
                # license stays explicit (a new file, so a new stamp).
                activate(solver, service, token, renew=True, background=True, explicit=True)
        except Exception:
            pass  # The cached license remains usable during an outage.
        finally:
            _renew_lock.release()
    try:
        threading.Thread(target=run, daemon=True, name="photonhub-license-renewal").start()
    except Exception:
        _renew_lock.release()


def prepare_for_run(solver: Path) -> None:
    """Before a local run: when the SDK is signed in and this solver version
    has no usable license (a new solver, one past its expiry, or one for
    another installation), activate now and wait. Otherwise keep the sign-in
    fresh on this thread when that is due, and start a background renewal
    when the license is due for one.

    Raises :class:`LicenseError` when that activation fails, or the license
    folder cannot be read, so the run stops with the reason instead of the
    solver's bare refusal. Does nothing inside Workbench, which keeps the
    license with its own sign-in."""
    if in_workbench():
        return
    from . import _signin
    root = license_home()
    if folder_unreadable(root):
        try:
            solver_info(solver)
        except LicenseError:
            return  # a solver that needs no license runs anyway
        raise _unreadable_error(root)
    service = _signin.signed_in_service()
    if service is None or _sdk_renewal_blocked(root):
        maybe_renew_in_background(solver)
        return
    try:
        version = solver_info(solver)["version"]
    except LicenseError:
        return  # an unlicensed solver, or one the run itself will report
    claims = _usable_claims(root / f"license-{version}.json", version, _saved_identity(root))
    if claims is not None:
        _signin.prepare_local_run(service, renewal_due=time.time() >= claims["renew_after"])
        maybe_renew_in_background(solver)
        return
    try:
        token = _signin.local_solver_token(service)
        if not token:
            raise LicenseError("The PhotonHub sign-in on this computer has no local solver access.")
        _activate_signed_in(solver, service, token, renew=False)
    except _signin.SignInError as exc:  # an ended sign-in, or no connection
        raise LicenseError(str(exc)) from exc


def next_step_after_refusal(reason) -> str | None:
    """What to do after the solver refused a run with ``reason``, when the
    SDK can name it; None otherwise.

    A solver that needs a license and was handed none refuses a run with
    ``local license denied: local license is required``. With no SDK sign-in
    saved, signing in is the step that gets this computer one: the next run
    then activates it (:func:`prepare_for_run`).

    None for every other reason, the solver's other license refusals
    included (an expired license, a clock or a signature it does not accept):
    signing in may not be the remedy there, and the solver's own words are
    the ones to act on. None also inside Workbench (which keeps the license
    with its own sign-in), when the caller named the license through the
    environment, and when a sign-in is saved. Never raises, because it is
    asked while an error is being reported."""
    if reason != _NO_LICENSE_REFUSAL:
        return None
    try:
        if in_workbench() or any(name in os.environ for name in _CALLER_LICENSE_ENV):
            return None
        from . import _signin
        if _signin.signed_in_service() is not None:
            return None
    except Exception:
        return None
    return ("The local solver needs a license, and you are not signed in on this computer. "
            "Run `photonhub login` in a terminal, then run this again.")


def service_url() -> str:
    try:
        return _service_url((_directory() / "service-url").read_text(encoding="ascii"))
    except FileNotFoundError as exc:
        raise LicenseError("Pass --service with the PhotonHub licensing service HTTPS origin.") from exc


def solver_environment(solver: Path | None = None) -> dict[str, str]:
    """Find already provisioned state; do not create an identity during ordinary runs."""
    root = license_home()
    try:
        if not _is_file(root / "installation-id") or runs_blocked(root):
            return {}
        identity = (root / "installation-id").read_text(encoding="ascii")
        if solver is None:
            return {}
        version = solver_info(solver)["version"]
        license_file = root / f"license-{version}.json"
        if _ID.fullmatch(identity) and license_file.is_file():
            return {"PHOTONHUB_LOCAL_LICENSE_FILE": str(license_file),
                    "PHOTONHUB_LOCAL_LICENSE_INSTALLATION_ID": identity}
    except (OSError, UnicodeError, LicenseError):
        pass
    return {}
