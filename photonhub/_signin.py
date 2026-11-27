"""One browser sign-in for the SDK: ``photonhub login``, ``logout`` and ``whoami``.

``photonhub login`` asks the service for a short code. The account holder
approves that code in a browser on any device, and the SDK receives a sign-in
of its own (a refresh token). From that sign-in it mints a cloud key for
``ph.cloud`` and a local-solver credential, and, when a local solver is
installed, activates this computer's offline license for it. Without a local
solver nothing is activated, so signing in for the cloud alone starts no
local trial; the license is set up at the first local run.

The refresh token and both credentials are kept in the operating-system
keyring when the ``photonhub[license]`` extra finds a usable one, and
otherwise in ``session.json`` in the user configuration directory, readable by
its owner only and replaced atomically. ``session.json`` always holds the
part that is not secret (account, entitlements, expiry dates), so
``photonhub whoami`` never unlocks a keyring. When the sign-in is kept in
``session.json`` and the account has local solver access, the command also
sends the saved local-solver credential, unrefreshed, to ask whether a newer
solver is available (``_upgrade.solver_note``).

The service rotates the refresh token on every refresh, each refresh extends
the sign-in, and a rotated token presented again ends the whole sign-in (the
service reads it as a stolen token). So a refresh happens only under a lock
file shared by every process, after reading the store again, and never on a
daemon thread such as the background license renewal, which the interpreter
may stop mid-request. A credential is minted again through a refresh when it
expires or the service stops accepting it, and the sign-in is refreshed ahead
of time while it is used, so a sign-in in regular use does not run out.

Environment variables keep priority: ``PHOTONHUB_API_KEY`` and
``PHOTONHUB_URL`` for the cloud, ``PHOTONHUB_LOCAL_SOLVER_TOKEN`` for
licensing, so CI and clusters keep using scoped keys.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as _dt
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform as _platform
import re
import signal
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import webbrowser
from typing import Callable, Optional

from . import local_license
from ._folders import make_folders

CLIENT_NAME = "PhotonHub SDK"
#: The fixed name of both credentials an SDK sign-in mints.
KEY_NAME = "PhotonHub SDK"
KEYRING_SERVICE = "PhotonHub sign-in"
#: ``access_token`` is the last one a refresh brought: logout can still sign
#: out with it, expired or ended by a grace, when no refresh is possible.
_SECRET_NAMES = ("refresh_token", "cloud_key", "local_credential", "access_token")
_MAX_RESPONSE = 256 * 1024
_TIMEOUT_S = 15.0
#: Refresh a sign-in in use once less than this is left of it.
_REFRESH_AHEAD_S = 60 * 86400
#: A credential this close to its expiry counts as expired.
_EXPIRY_MARGIN_S = 300
#: A sign-in whose saved account lacks an access is refreshed at most this
#: often to see a grant made since; a refresh before a local run that the
#: run does not need is tried at most this often too.
_RECHECK_INTERVAL_S = 3600
#: How long a refresh waits for its answer, on every path. The service may
#: start from zero instances (a cold start of up to about 17 s), and a
#: refresh that gives up after the service rotated loses the new token.
_REFRESH_TIMEOUT_S = 30.0
#: The pause before presenting a refresh token a second time after an attempt
#: that may have reached the service, so a slow original commits first.
_DELIVERED_PAUSE_S = 5.0
#: After an attempt that may have reached the service, requests that never
#: reach it (no connection, no name lookup) are repeated while the time since
#: the first send plus the next wait stays under this.
_UNSENT_WINDOW_S = 90.0
#: A second presentation of a token starts, and ends, before this long after
#: its first send: the service's 120 s grace counts from its rotation, which
#: is never earlier than that send.
_SECOND_PRESENTATION_S = 100.0
#: A retry is never sent sooner than this after the original, so an original
#: still waiting out a cold start commits first.
_RETRY_AFTER_ORIGINAL_S = 20.0
#: How long to wait for another process holding the sign-in lock: longer than
#: a refresh with its retries during an outage, plus minting a credential.
_LOCK_WAIT_S = 180.0
#: How long each of logout's steps after the refresh waits for the service.
_LOGOUT_STEP_TIMEOUT_S = 10.0
_TRANSIENT_POLL_FAILURES = 3
_DEVICE_CODE = re.compile(r"[A-Za-z0-9_-]{43,128}\Z")
_KEY_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_CODE = re.compile(r"[a-z0-9_]{1,64}\Z")
# Text-mode browsers would take over the terminal that shows the code.
_CONSOLE_BROWSERS = frozenset({"www-browser", "links", "links2", "elinks", "lynx", "w3m"})
# What a service answers when device sign-in is switched off or not built.
_DEVICE_OFF_CODES = frozenset({
    "device_sign_in_disabled", "device_sign_in_unavailable", "feature_disabled", "not_found"})
_PLAN_NAMES = {"education": "education", "paid": "paid", "trial": "trial",
               "closed_test": "closed test"}

# Indirections the tests replace: the waits (between polls and before a
# refresh retry) and the clocks.
_sleep = time.sleep
_pause = time.sleep
_clock = time.monotonic
_now = time.time
_thread_lock = threading.RLock()


class SignInError(RuntimeError):
    """A sign-in step failed; the message says what to do next."""


class SignInEnded(SignInError):
    """The service no longer accepts this sign-in."""


class SignInCancelled(SignInError):
    """The user stopped ``photonhub login`` before the code was approved."""


class KeyringUnavailable(SignInError):
    """The system keyring that holds the sign-in is locked or unavailable."""


class RefreshUnconfirmed(SignInError):
    """A refresh may have reached the service, but no answer arrived. The
    saved sign-in is kept; the message says how it can still be finished."""


class ServiceError(SignInError):
    """The service refused a request, or could not be reached."""

    def __init__(self, message: str, *, status: Optional[int] = None,
                 code: Optional[str] = None, detail: Optional[dict] = None,
                 retry_after: Optional[int] = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.detail = detail
        self.retry_after = retry_after


@dataclasses.dataclass
class SignIn:
    """The saved sign-in. ``secrets`` holds the refresh token and the two
    credentials when they were read."""

    service: str
    account: dict
    entitlements: dict
    refresh_expires_at: str
    signed_in_at: int
    storage: str = "file"
    cloud_key: Optional[dict] = None
    local_credential: Optional[dict] = None
    secrets: dict = dataclasses.field(default_factory=dict, repr=False)

    @property
    def email(self) -> str:
        return self.account.get("email", "")


@dataclasses.dataclass
class _Grant:
    access_token: str = dataclasses.field(repr=False)
    refresh_token: str = dataclasses.field(repr=False)
    refresh_expires_at: str
    account: dict
    entitlements: dict


@dataclasses.dataclass
class _Device:
    device_code: str = dataclasses.field(repr=False)
    user_code: str
    uri: str
    uri_complete: str
    expires_in: int
    interval: int


# --- where things live -------------------------------------------------------

def config_home() -> Path:
    """The user configuration directory of the SDK (``PHOTONHUB_CONFIG_HOME``
    overrides it)."""
    override = os.environ.get("PHOTONHUB_CONFIG_HOME")
    if override:
        return Path(override).expanduser().absolute()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "PhotonHub SDK"
    if sys.platform == "win32":
        base = os.environ.get("APPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Roaming") / "PhotonHub SDK"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".config"
    return base / "photonhub"


def session_path() -> Path:
    return config_home() / "session.json"


def _attempts_path() -> Path:
    return config_home() / "attempts.json"


def _store_exists() -> bool:
    """Whether a sign-in is saved, without creating or locking anything."""
    try:
        return session_path().is_file()
    except (OSError, ValueError):
        return False


def default_service() -> str:
    from .cloud.config import PRODUCTION_URL
    return PRODUCTION_URL


def service_origin(url) -> str:
    """``url`` as a bare origin: HTTPS, or plain HTTP on this computer's
    loopback interface for a development server."""
    problem = SignInError("The PhotonHub service must be an HTTPS origin, such as https://example.com.")
    if (not isinstance(url, str) or not url or len(url) > 2048
            or not all(" " < c <= "~" for c in url)):
        raise problem
    try:
        parsed = urllib.parse.urlsplit(url)
        parsed.port  # reject malformed port numbers
    except ValueError as exc:
        raise problem from exc
    host = parsed.hostname
    secure = parsed.scheme == "https" or (
        parsed.scheme == "http" and bool(host) and local_license._loopback(host))
    if (not secure or not host or parsed.username or parsed.password
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise problem
    return local_license.origin(parsed)


def same_origin(first, second) -> bool:
    try:
        return service_origin(first) == service_origin(second)
    except SignInError:
        return False


# --- the store ---------------------------------------------------------------

def _keyring():
    return local_license._secure_keyring()


def _keyring_user(service: str, name: str) -> str:
    return f"{service} {name}"


def _damaged() -> SignInError:
    return SignInError("The saved PhotonHub sign-in is damaged. Run `photonhub login` to sign in again.")


def _printable(value, limit: int) -> Optional[str]:
    if isinstance(value, str) and value and len(value) <= limit and all(" " <= c <= "~" for c in value):
        return value
    return None


def _stored(record: Optional[dict]) -> Optional[dict]:
    """A credential record as ``session.json`` keeps it: the refused flag
    lives in ``attempts.json`` instead, so marking a credential refused
    never rewrites ``session.json`` (Workbench reads its age)."""
    return None if record is None else {k: v for k, v in record.items() if k != "refused"}


def _document(state: SignIn) -> dict:
    document = {
        "version": 1, "service": state.service, "storage": state.storage,
        "account": state.account, "entitlements": state.entitlements,
        "refresh_expires_at": state.refresh_expires_at, "signed_in_at": state.signed_in_at,
        "cloud_key": _stored(state.cloud_key), "local_credential": _stored(state.local_credential),
    }
    if state.storage == "file":
        document["secrets"] = {name: state.secrets[name] for name in _SECRET_NAMES
                               if state.secrets.get(name)}
    return document


def _credential_record(value, id_field: str) -> Optional[dict]:
    if value is None:
        return None
    if (not isinstance(value, dict) or not _KEY_ID.fullmatch(str(value.get(id_field)))
            or not _printable(value.get("expires_at"), 64)
            or not isinstance(value.get("refused", False), bool)):
        raise ValueError
    record = {id_field: value[id_field], "expires_at": value["expires_at"]}
    if value.get("refused"):
        record["refused"] = True
    return record


def _parse_document(document) -> SignIn:
    try:
        if not isinstance(document, dict) or document.get("version") != 1:
            raise ValueError
        account = document["account"]
        entitlements = document["entitlements"]
        if (not isinstance(account, dict) or not _printable(account.get("account_id"), 128)
                or not _printable(account.get("email"), 254)
                or not isinstance(account.get("education_verified"), bool)):
            raise ValueError
        if (not isinstance(entitlements, dict)
                or any(not isinstance(entitlements.get(name), bool)
                       for name in ("workbench", "local_cpu", "cloud_gpu"))):
            raise ValueError
        storage = document["storage"]
        if storage not in ("file", "keyring"):
            raise ValueError
        cloud_key = _credential_record(document.get("cloud_key"), "id")
        credential = _credential_record(document.get("local_credential"), "key_id")
        secrets = document.get("secrets", {}) if storage == "file" else {}
        if (not isinstance(secrets, dict)
                or any(name not in _SECRET_NAMES or not isinstance(value, str)
                       for name, value in secrets.items())):
            raise ValueError
        signed_in_at = document["signed_in_at"]
        if isinstance(signed_in_at, bool) or not isinstance(signed_in_at, int):
            raise ValueError
        refresh_expires_at = document["refresh_expires_at"]
        if not _printable(refresh_expires_at, 64):
            raise ValueError
        return SignIn(
            service=service_origin(document["service"]),
            account={"account_id": account["account_id"], "email": account["email"],
                     "education_verified": account["education_verified"]},
            entitlements={name: entitlements[name] for name in ("workbench", "local_cpu", "cloud_gpu")},
            refresh_expires_at=refresh_expires_at, signed_in_at=signed_in_at, storage=storage,
            cloud_key=cloud_key, local_credential=credential, secrets=dict(secrets))
    except (KeyError, TypeError, ValueError, SignInError) as exc:
        raise _damaged() from exc


def load(*, secrets: bool = True) -> Optional[SignIn]:
    """The saved sign-in, or None when there is none. With ``secrets=False``
    nothing secret is read, so no keyring is unlocked. Raises
    :class:`KeyringUnavailable` when the keyring holding the secrets cannot
    be read now, and :class:`SignInError` for a damaged store."""
    try:
        raw = session_path().read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise SignInError(f"The saved PhotonHub sign-in could not be read ({exc}).") from exc
    try:
        document = json.loads(raw)
    except ValueError as exc:
        raise _damaged() from exc
    state = _parse_document(document)
    refused = _attempt_value("refused_local_credential")
    if state.local_credential and refused == state.local_credential["key_id"]:
        state.local_credential["refused"] = True
    if secrets and state.storage == "keyring":
        store = _keyring()
        if store is None:
            raise KeyringUnavailable(
                "The saved PhotonHub sign-in is in the system keyring, which is not available "
                "now. Unlock it, or run `photonhub login` to sign in again.")
        for name in _SECRET_NAMES:
            try:
                value = store.get_password(KEYRING_SERVICE, _keyring_user(state.service, name))
            except Exception as exc:  # a locked or failing keyring backend
                raise KeyringUnavailable(
                    "The system keyring could not be read. Unlock it, or run "
                    "`photonhub login` to sign in again.") from exc
            if value:
                state.secrets[name] = value
    if secrets and not state.secrets.get("refresh_token"):
        raise SignInError("The saved PhotonHub sign-in is incomplete. Run `photonhub login` to sign in again.")
    return state


def _write_private(path: Path, document: dict) -> None:
    # A missing ~/.config is made with no group or other write as well.
    make_folders(path.parent, 0o700)
    fd, temporary = tempfile.mkstemp(prefix=".session-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(document, file, separators=(",", ":"), sort_keys=True)
            file.flush()
            os.fsync(file.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def _forget_keyring(state: SignIn) -> None:
    store = _keyring()
    if store is None:
        return
    for name in _SECRET_NAMES:
        try:
            store.delete_password(KEYRING_SERVICE, _keyring_user(state.service, name))
        except Exception:
            pass  # already absent, or a backend that cannot delete


def _save(state: SignIn) -> None:
    """Write the secrets first, then ``session.json`` that points at them."""
    if state.storage == "keyring":
        store = _keyring()
        try:
            if store is None:
                raise RuntimeError("no keyring")
            for name in _SECRET_NAMES:
                user = _keyring_user(state.service, name)
                if state.secrets.get(name):
                    store.set_password(KEYRING_SERVICE, user, state.secrets[name])
                else:
                    with contextlib.suppress(Exception):
                        store.delete_password(KEYRING_SERVICE, user)
        except Exception:
            _forget_keyring(state)
            state.storage = "file"  # fall back to the owner-only file
    _write_private(session_path(), _document(state))


def _remove(state: Optional[SignIn]) -> None:
    if state is not None and state.storage == "keyring":
        _forget_keyring(state)
    session_path().unlink(missing_ok=True)
    _attempts_path().unlink(missing_ok=True)


def _attempts() -> dict:
    """``attempts.json``: when each optional refresh was last tried, and the
    local credential a background renewal found refused. Small state kept
    apart from ``session.json``, whose age Workbench reads."""
    try:
        document = json.loads(_attempts_path().read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return {}
    return document if isinstance(document, dict) else {}


def _attempt_value(name: str):
    return _attempts().get(name)


def _set_attempt_value(name: str, value) -> None:
    """Record ``name`` in ``attempts.json``. The caller holds the lock."""
    document = _attempts()
    document[name] = value
    with contextlib.suppress(OSError):
        _write_private(_attempts_path(), document)


def _attempt_due(name: str, interval: float) -> bool:
    """Whether at least ``interval`` seconds passed since the attempt
    ``name`` was last recorded by any process. The caller holds the lock."""
    value = _attempt_value(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return True
    return not 0 <= _now() - value < interval


def _note_attempt(name: str) -> None:
    _set_attempt_value(name, int(_now()))


_held = threading.local()


def _lock_busy() -> SignInError:
    return SignInError(
        f"Another PhotonHub process has held the sign-in lock for {int(_LOCK_WAIT_S)} seconds. "
        "If one is stopped (in a debugger or with Ctrl-Z), resume or end it; otherwise try again.")


def _open_lock_file() -> int:
    home = config_home()
    path = home / "session.lock"
    try:
        make_folders(home, 0o700)
        return os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as first:
        try:
            # A read-only lock file, folder or file system (EACCES, EROFS):
            # a lock file that exists can still be locked for reading.
            return os.open(path, os.O_RDONLY)
        except OSError as exc:
            raise SignInError(f"The PhotonHub sign-in folder {home} is not writable "
                              f"({first.strerror or first}).") from exc


def _lock_file(fd: int) -> None:
    """Wait up to ``_LOCK_WAIT_S`` for the lock other processes share."""
    deadline = time.monotonic() + _LOCK_WAIT_S
    try:
        import fcntl
    except ImportError:  # Windows
        import msvcrt
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise _lock_busy() from None
                time.sleep(0.1)
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise _lock_busy() from None
            time.sleep(0.05)
        except OSError as exc:
            raise SignInError(f"The PhotonHub sign-in lock could not be taken ({exc}).") from exc


@contextlib.contextmanager
def _locked():
    """Hold the sign-in lock: one refresh at a time across processes. A
    thread that already holds it may enter again. Waits at most
    ``_LOCK_WAIT_S`` and then raises :class:`SignInError`."""
    if not _thread_lock.acquire(timeout=_LOCK_WAIT_S):
        raise _lock_busy()
    try:
        if getattr(_held, "depth", 0):
            _held.depth += 1
            try:
                yield
            finally:
                _held.depth -= 1
            return
        fd = _open_lock_file()
        try:
            _lock_file(fd)
            _held.depth = 1
            try:
                yield
            finally:
                _held.depth = 0
        finally:
            os.close(fd)  # closing the descriptor releases the lock
    finally:
        _thread_lock.release()


# --- the service -------------------------------------------------------------

def _service_error(status: int, raw: bytes, headers) -> ServiceError:
    code = message = detail = None
    try:
        body = json.loads(raw) if raw else None
    except ValueError:
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, str):
            code = error  # the device token route answers {"error": <name>}
        elif isinstance(error, dict):
            code = error.get("code")
            message = _printable(error.get("message"), 300)
            detail = error.get("detail") if isinstance(error.get("detail"), dict) else None
    if not (isinstance(code, str) and _CODE.fullmatch(code)):
        code = None
    retry_after = None
    try:
        value = headers.get("Retry-After") if headers is not None else None
        retry_after = max(1, min(int(value), 3600)) if value else None
    except (TypeError, ValueError):
        retry_after = None
    if message is None:
        if status == 401:
            message = "The PhotonHub sign-in is no longer active."
        elif status == 429:
            message = "Too many requests to the PhotonHub service; wait a minute and try again."
        elif status >= 500:
            message = "The PhotonHub service is temporarily unavailable; try again later."
        else:
            message = f"The PhotonHub service refused the request ({code or f'HTTP {status}'})."
    return ServiceError(message, status=status, code=code, detail=detail, retry_after=retry_after)


def _call(service: str, method: str, path: str, body: Optional[dict] = None, *,
          bearer: Optional[str] = None, ok=(200,), timeout: float = _TIMEOUT_S) -> Optional[dict]:
    """One request to the service. Returns the JSON object, or None for an
    empty body; raises :class:`ServiceError` otherwise."""
    from . import __version__
    headers = {"Accept": "application/json", "Cache-Control": "no-store",
               "User-Agent": f"photonhub-sdk/{__version__}",
               "X-PhotonHub-Client-Version": __version__,
               "X-PhotonHub-Platform": client_platform()}
    data = None
    if body is not None:
        data = json.dumps(body, separators=(",", ":")).encode()
        headers["Content-Type"] = "application/json"
    if bearer is not None:
        headers["Authorization"] = "Bearer " + _token(bearer, "credential")
    request = urllib.request.Request(service + path, data=data, headers=headers, method=method)
    try:
        with local_license._opener().open(request, timeout=timeout) as response:
            status = response.status
            raw = response.read(_MAX_RESPONSE + 1)
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read(_MAX_RESPONSE + 1)
        except (OSError, http.client.HTTPException):
            raw = b""
        finally:
            exc.close()
        raise _service_error(exc.code, raw[:_MAX_RESPONSE], exc.headers) from None
    except urllib.error.URLError as exc:
        # urllib wraps only a failure to connect or to send the request: it
        # never reached the service.
        raise ServiceError(f"Could not reach the PhotonHub service at {service}.",
                           code="unreachable") from exc
    except (OSError, http.client.HTTPException, ValueError) as exc:
        # A timeout or a lost connection while waiting for the answer: the
        # request may have reached the service.
        raise ServiceError(f"Could not reach the PhotonHub service at {service}.",
                           code="network") from exc
    if len(raw) > _MAX_RESPONSE:
        raise ServiceError("The PhotonHub service returned an oversized response.", code="protocol")
    if status not in ok:
        raise ServiceError(f"The PhotonHub service answered {method} {path} unexpectedly "
                           f"(HTTP {status}).", status=status, code="protocol")
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise ServiceError("The PhotonHub service returned invalid JSON.", code="protocol") from exc
    if not isinstance(value, dict):
        raise ServiceError("The PhotonHub service returned an unexpected response.", code="protocol")
    return value


def _protocol(what: str) -> ServiceError:
    return ServiceError(f"The PhotonHub service returned an invalid {what}.", code="protocol")


def _token(value, label: str) -> str:
    if (not isinstance(value, str) or not value or len(value) > 8192
            or not all(" " < c <= "~" for c in value)):
        raise _protocol(label)
    return value


def _timestamp(value, label: str) -> str:
    if not _printable(value, 64):
        raise _protocol(label)
    try:
        _dt.datetime.fromisoformat(value)
    except ValueError as exc:
        raise _protocol(label) from exc
    return value


def _parse_grant(value) -> _Grant:
    if not isinstance(value, dict) or value.get("token_type") != "Bearer":
        raise _protocol("sign-in response")
    account = value.get("account")
    entitlements = value.get("entitlements")
    if (not isinstance(account, dict) or not isinstance(entitlements, dict)
            or not _printable(account.get("account_id"), 128)
            or not _printable(account.get("email"), 254)
            or not isinstance(account.get("education_verified"), bool)
            or any(not isinstance(entitlements.get(name), bool)
                   for name in ("workbench", "local_cpu", "cloud_gpu"))):
        raise _protocol("account in the sign-in response")
    return _Grant(
        access_token=_token(value.get("access_token"), "access token"),
        refresh_token=_token(value.get("refresh_token"), "refresh token"),
        refresh_expires_at=_timestamp(value.get("refresh_expires_at"), "sign-in expiry"),
        account={"account_id": account["account_id"], "email": account["email"],
                 "education_verified": account["education_verified"]},
        entitlements={name: entitlements[name] for name in ("workbench", "local_cpu", "cloud_gpu")})


def _epoch(moment: str) -> float:
    try:
        value = _dt.datetime.fromisoformat(moment)
    except (TypeError, ValueError):
        return 0.0
    if value.tzinfo is None:
        value = value.replace(tzinfo=_dt.timezone.utc)
    return value.timestamp()


def _expired(moment: str, margin: float = _EXPIRY_MARGIN_S) -> bool:
    return _epoch(moment) - margin <= _now()


def display_time(moment) -> str:
    """An ISO timestamp or Unix seconds as ``YYYY-MM-DD HH:MM UTC``; a value
    that cannot be shown so is printed as it is, never raised."""
    try:
        seconds = moment if isinstance(moment, (int, float)) else _epoch(moment)
        return _dt.datetime.fromtimestamp(seconds, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except (OverflowError, OSError, ValueError):
        return str(moment)


def plan_text(entitlement: Optional[dict]) -> str:
    """The local CPU plan the service reported, for one line of output; the
    plan is unknown for anything that is not a valid plan (never an error)."""
    unknown = "plan unknown until the next license renewal"
    try:
        plan = local_license._parse_entitlement(entitlement)
        if plan is None:
            return unknown
        name = _PLAN_NAMES[plan["kind"]]
        if plan["kind"] == "education":
            return name
        day = _dt.datetime.fromisoformat(plan["ends_at"]).strftime("%Y-%m-%d")
        return f"{name} until {day}"
    except Exception:  # a plan is shown, never enforced: no error from it
        return unknown


# --- refresh and minting -----------------------------------------------------

def _record_usable(record: Optional[dict]) -> bool:
    """Whether a saved credential's non-secret part says it can be used."""
    return bool(record) and not record.get("refused") and not _expired(record["expires_at"])


def _usable(record: Optional[dict], secret: Optional[str]) -> bool:
    return bool(secret) and _record_usable(record)


_FINISHING = ("Finishing the sign-in renewal (up to about a minute). Press Ctrl-C again to stop; "
              "the sign-in may then need `photonhub login`.")
_LABELS = (("cloud_key", "cloud key"), ("local_credential", "local solver credential"))


@dataclasses.dataclass(frozen=True)
class _Stake:
    """What rides on one refresh, decided for the whole saved sign-in and
    never for one caller: the saved credentials that still work without it,
    and those the caller needs it to mint. A token whose outcome stayed
    unknown past ``_SECOND_PRESENTATION_S`` is presented again only when
    nothing saved works (a revocation then costs nothing usable); otherwise
    it is set aside, what works keeps working, and a caller that needed a
    new credential is told to run ``photonhub login``."""

    working: tuple = ()
    wanted: tuple = ()


def _stake(state: SignIn, *, cloud: bool = False, local: bool = False, refused=()) -> _Stake:
    """The stake of a refresh that mints the cloud key and/or the local
    solver credential; ``refused`` holds secrets the service just refused
    (HTTP 401), whatever their saved expiry says."""
    working = tuple(label for attribute, label in _LABELS
                    if _usable(getattr(state, attribute), state.secrets.get(attribute))
                    and state.secrets.get(attribute) not in refused)
    wanted = tuple(label for (attribute, label), wants in zip(_LABELS, (cloud, local))
                   if wants and label not in working)
    return _Stake(working, wanted)


def _after(stake: _Stake) -> str:
    """What is left once the token can no longer be presented safely."""
    if not stake.working:
        return "run `photonhub login` to sign in again"
    one = len(stake.working) == 1
    saved = "the saved " + " and ".join(stake.working) + (" keeps" if one else " keep")
    if stake.wanted:
        return f"run `photonhub login` to get a new {' and '.join(stake.wanted)}; {saved} working meanwhile"
    return f"{saved} working, and `photonhub login` is needed before {'it expires' if one else 'they expire'}"


def _unknown_message(elapsed: float, stake: _Stake) -> str:
    """The outcome of a presentation is unknown: how long the next use has to
    finish it (the service's grace), counted from the first send."""
    left = int(_SECOND_PRESENTATION_S - elapsed)
    if not stake.working:
        # The next use presents it again whatever its age: nothing else works.
        then = "the next use tries once more and may need `photonhub login`"
        if left <= 0:
            return f"The PhotonHub service did not confirm the sign-in renewal: {then}."
        return ("The PhotonHub service did not confirm the sign-in renewal. Use the SDK again within "
                f"{left} seconds to finish it; after that, {then}.")
    if left <= 0:
        return f"The PhotonHub service did not confirm the sign-in renewal in time: {_after(stake)}."
    return ("The PhotonHub service did not confirm the sign-in renewal. Use the SDK again within "
            f"{left} seconds to finish it; after that, {_after(stake)}.")


def _two_attempts(stake: _Stake) -> str:
    return ("The PhotonHub service did not confirm the sign-in renewal after two attempts, and a "
            f"third would end the sign-in: {_after(stake)}.")


def _set_aside(stake: _Stake) -> str:
    return ("The last PhotonHub sign-in renewal was not confirmed in time, and presenting its token "
            f"now would end the sign-in: {_after(stake)}.")


def _spent(stake: _Stake) -> str:
    """A token already presented twice, or set aside (the record cannot tell
    which, and neither may be presented again)."""
    return ("The last PhotonHub sign-in renewal was not confirmed, and presenting its token again "
            f"would end the sign-in: {_after(stake)}.")


_LOGOUT_UNANSWERED = "The PhotonHub service did not answer the sign-in renewal after three attempts."
_NOT_CONFIRMED = "The PhotonHub service did not confirm the sign-in renewal."


def _token_digest(token: str) -> str:
    """A digest that names a refresh token in ``attempts.json``; never the token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]


def _presentations(digest: str) -> tuple[int, Optional[float]]:
    """How often the refresh token named by ``digest`` was presented with no
    answer received, and when first: ``(0, None)`` when it never was. The
    caller holds the lock."""
    record = _attempt_value("refresh")
    if (not isinstance(record, dict) or record.get("digest") != digest
            or record.get("presented") not in (1, 2)
            or isinstance(record.get("first_at"), bool)
            or not isinstance(record.get("first_at"), (int, float))):
        return 0, None
    return record["presented"], float(record["first_at"])


def _note_presentations(digest: Optional[str], count: int, first_at: Optional[float], *,
                        mode: str, strict: bool = False) -> None:
    """Record, before a refresh is sent, that its token is presented ``count``
    times (0 forgets the record). In ``required`` mode a strict write that
    fails stops the refresh: the folder cannot keep the record or the token
    the answer would bring (it fsyncs, so it also finds a full disk)."""
    if mode == "off":
        return
    document = _attempts()
    if count <= 0 or digest is None:
        document.pop("refresh", None)
    else:
        document["refresh"] = {"digest": digest, "presented": min(count, 2),
                               "first_at": int(first_at if first_at is not None else _now())}
    try:
        _write_private(_attempts_path(), document)
    except OSError as exc:
        if strict and mode == "required":
            raise SignInError(
                f"The PhotonHub sign-in folder {config_home()} cannot be written "
                f"({exc.strerror or exc}), so the sign-in cannot be renewed. Free space there or make "
                "it writable, or set PHOTONHUB_API_KEY.") from exc


def _pending(state: SignIn) -> bool:
    """Whether the saved refresh token was presented once with no answer
    received: the next use should present it again soon, within the
    service's grace."""
    return _presentations(_token_digest(state.secrets.get("refresh_token", "")))[0] == 1


class _Interrupts:
    """How Ctrl-C acts during one refresh, or one logout, on the main thread.
    The first press prints ``first_press`` and keeps waiting: for a refresh,
    for the answer in flight, a pause or the one retry. A second press while
    waiting stops it (KeyboardInterrupt, which :func:`_rotate` reports). A
    wait begun with ``stop_at=1`` (a pause during logout, which stops once
    the request in flight is answered) is stopped by the first press too.
    Presses while nothing is waited for (a record or an answer being saved)
    are held, and count when the next wait begins. Any press is raised once
    the refresh is over. Nothing changes off the main thread, or where
    SIGINT is ignored."""

    def __init__(self, first_press: str = _FINISHING, *, held: Optional[tuple] = None):
        self.first_press = first_press
        #: While set, ``(first, again)``: nothing may be stopped now (logout's
        #: local writes), so every press is held and says so; the stop comes
        #: once those writes are done.
        self.held = held
        self.waiting = False
        self.stop_at = 2
        self.presses = 0
        self._previous = None
        self._installed = False

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            try:
                if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:
                    self._previous = signal.signal(signal.SIGINT, self._handle)
                    self._installed = True
            except (ValueError, OSError, TypeError):
                pass
        return self

    def _handle(self, signum, frame):
        self.presses += 1
        if self.held is not None:
            print(self.held[0] if self.presses == 1 else self.held[1], file=sys.stderr, flush=True)
            return
        if self.waiting and self.presses >= self.stop_at:
            raise KeyboardInterrupt
        if self.presses == 1:
            print(self.first_press, file=sys.stderr, flush=True)

    def begin_wait(self, stop_at: int = 2) -> None:
        """Start a wait that ``stop_at`` presses stop. Presses held while
        nothing was waited for (a record or a save being written) stop it at
        once: two presses always stop, never three."""
        self.stop_at = stop_at
        self.waiting = True
        if self.presses >= stop_at:
            self.waiting = False
            raise KeyboardInterrupt

    def __exit__(self, *exc):
        if self._installed:
            signal.signal(signal.SIGINT, self._previous if self._previous is not None
                          else signal.default_int_handler)
        return False


def _token_untouched(exc: ServiceError) -> bool:
    """Whether a refresh refusal says the service never touched the token: a
    503 whose error carries ``"detail": {"token_unchanged": true}`` exactly
    (beta identity switched off, or its rate-limit store or credential
    provider failed first). Any other 503 may follow a committed rotation."""
    return (exc.status == 503 and isinstance(exc.detail, dict)
            and exc.detail.get("token_unchanged") is True)


def _rotate(service: str, refresh_token: str, *, record: str = "required",
            policy: Optional[_Interrupts] = None, stake: Optional[_Stake] = None,
            mode: str = "normal") -> _Grant:
    """One refresh: the service rotates ``refresh_token`` and answers with the
    next pair.

    The service's grace accepts the immediately previous token once more
    within 120 s of its rotation while nothing has used the new pair, and a
    third presentation ends the sign-in. So, waiting ``_REFRESH_TIMEOUT_S``
    for each answer:

    - after a timeout, a connection lost while waiting, or a 502, 503 or 504
      (each may have reached the service), the token is presented exactly once
      more, never sooner than ``_RETRY_AFTER_ORIGINAL_S`` after the original
      and at least ``_DELIVERED_PAUSE_S`` after that failure;
    - a second presentation starts only while less than
      ``_SECOND_PRESENTATION_S`` have passed since the first send, by the wall
      clock or the monotonic one, whichever is larger (a sleeping laptop stops
      the monotonic clock; a wall clock set back before the first send counts
      as late), and each of its socket steps gives up by then; later, the
      token is set aside as spent while any saved credential still works
      (``stake.working``), and presented anyway when none does (a revocation
      then costs nothing usable);
    - a request that never reached the service (no connection or name
      lookup), a 503 that says the token was untouched, and a 429 are not
      presentations: on a first attempt the refresh stops and the token stays
      usable; after an attempt that may have reached the service, the first
      two are repeated while the next attempt, with its wait and pause,
      starts within ``_UNSENT_WINDOW_S`` of the first send, and a 429 is
      waited out once when its Retry-After fits in the bound and Ctrl-C was
      not pressed;
    - a 400, 401 or 403 is a definite answer: the sign-in has ended;
    - each presentation is recorded under the lock before it is sent
      (``attempts.json``, by digest), so another process can finish an
      unknown outcome within the bound and none presents a token a third
      time;
    - Ctrl-C: see :class:`_Interrupts`; a second press stops, in ``normal``
      mode with a message. In ``logout`` mode the first press stops once
      the request in flight is answered: nothing more is sent or waited for.
      Presses held while a presentation was recorded stop before it is sent,
      and the record is written back, since nothing was sent.

    ``record`` is ``required`` (the record must be written, else nothing is
    sent), ``best-effort`` (logout) or ``off``. ``mode`` is ``normal``,
    ``logout`` (a spent token may be presented a third time: that either
    ends the sign-in, which logout wants, or renews it so the sign-out can
    go on) or ``single`` (one attempt, no retry: ending a replaced or an
    unfinished sign-in). Outside ``normal`` mode an unconfirmed renewal says
    only that: the caller says what it means for a sign-out."""
    body = {"refresh_token": refresh_token}
    digest = _token_digest(refresh_token)
    stake = stake if stake is not None else _Stake()
    presented, first_at = _presentations(digest) if record != "off" else (0, None)
    cap = 3 if mode == "logout" else 1 if mode == "single" else 2
    stop_at = 1 if mode == "logout" else 2  # presses that stop before anything more is sent
    policy = policy if policy is not None else _Interrupts()
    first_clock: Optional[float] = None  # monotonic time of this process's first send
    last_send_clock: Optional[float] = None  # the last send that may have arrived
    last_failure_clock: Optional[float] = None  # and when it failed
    backoff = 1.0
    waited_429 = False

    def elapsed() -> float:
        mono = _clock() - first_clock if first_clock is not None else 0.0
        wall = _now() - first_at if first_at else 0.0
        if wall < 0:
            # A wall clock set back before the first send: its age is
            # unknown, so it counts as late, never as fresh.
            return max(mono, _SECOND_PRESENTATION_S)
        return max(wall, mono)

    def pause_before_retry() -> float:
        """The pause before presenting again: at least 20 s after the original
        was sent and, when this process saw the failure, 5 s after it (another
        process's first send counts by its record alone). A request that
        never arrived adds none (both pauses are over before it is sent)."""
        since_send = (_clock() - last_send_clock if last_send_clock is not None
                      else max(0.0, _now() - first_at) if first_at else 0.0)
        wait = _RETRY_AFTER_ORIGINAL_S - since_send
        if last_failure_clock is not None:
            wait = max(wait, _DELIVERED_PAUSE_S - (_clock() - last_failure_clock))
        return max(0.0, wait)

    def unconfirmed(message: str) -> str:
        """What an unconfirmed renewal says: in ``normal`` mode what is left
        and what to do; otherwise only the fact, for a sign-out to explain."""
        return message if mode == "normal" else _NOT_CONFIRMED

    def stopped(count: int) -> None:
        """A second Ctrl-C ended the renewal: say what that means. Logout and
        the end of a replaced sign-in say their own line instead."""
        if mode != "normal":
            return
        if count >= 2:
            message = f"Stopped before the sign-in renewal was confirmed: {_after(stake)}."
        elif count == 1:
            message = "Stopped. " + _unknown_message(elapsed(), stake)
        else:
            return
        print(message, file=sys.stderr, flush=True)

    def wait_for(seconds: float, sleeper) -> None:
        try:
            policy.begin_wait(stop_at)
            sleeper(seconds)
        except KeyboardInterrupt:
            stopped(presented)
            raise
        finally:
            policy.waiting = False

    if presented >= cap:
        raise RefreshUnconfirmed(unconfirmed(_spent(stake)))
    while True:
        late = presented >= 1 and elapsed() >= _SECOND_PRESENTATION_S
        if presented == 1 and mode != "single":
            if late and stake.working and mode == "normal":
                _note_presentations(digest, 2, first_at, mode=record)  # set aside as spent
                raise RefreshUnconfirmed(_set_aside(stake))
            if not late:
                wait = pause_before_retry()
                if wait > 0:
                    wait_for(wait, _pause)
                late = elapsed() >= _SECOND_PRESENTATION_S
                if late and stake.working and mode == "normal":
                    _note_presentations(digest, 2, first_at, mode=record)
                    raise RefreshUnconfirmed(_set_aside(stake))
        if policy.presses >= stop_at:  # presses held: nothing more is sent
            stopped(presented)
            raise KeyboardInterrupt
        timeout = _REFRESH_TIMEOUT_S
        if presented == 1 and mode == "normal" and not late:
            timeout = min(timeout, max(1.0, _SECOND_PRESENTATION_S - elapsed()))
        sent_at, sent_clock = _now(), _clock()
        if presented == 0:
            first_at, first_clock = sent_at, sent_clock
        _note_presentations(digest, presented + 1, first_at, mode=record, strict=True)
        try:
            if policy.presses >= stop_at:
                raise KeyboardInterrupt
            policy.begin_wait()
        except KeyboardInterrupt:
            # Presses held while the presentation was recorded: it is not
            # sent, so the record goes back to what was sent.
            policy.waiting = False
            if presented == 0:
                first_at = first_clock = None
            _note_presentations(digest, presented, first_at, mode=record)
            stopped(presented)
            raise
        try:
            value = _call(service, "POST", "/v1/auth/refresh", body, timeout=timeout)
        except KeyboardInterrupt:
            policy.waiting = False
            stopped(presented + 1)  # a second Ctrl-C: the request may have arrived
            raise
        except ServiceError as exc:
            policy.waiting = False
            if exc.code == "unreachable" or exc.status == 429 or _token_untouched(exc):
                # It never reached the service, or was turned away before the
                # token was touched: not a presentation.
                if presented == 0:
                    first_at = first_clock = None
                _note_presentations(digest, presented, first_at, mode=record)
                if presented == 0 or mode != "normal":
                    raise
                if exc.status == 429:
                    pause = exc.retry_after or 0
                    if (policy.presses or waited_429 or not pause
                            or elapsed() + pause >= _SECOND_PRESENTATION_S):
                        raise RefreshUnconfirmed(_unknown_message(elapsed(), stake)) from exc
                    waited_429 = True
                    wait_for(pause, _sleep)
                    continue
                # No pause follows (see pause_before_retry): the next attempt
                # starts after the backoff alone, and must start in the window.
                if policy.presses or elapsed() + backoff >= _UNSENT_WINDOW_S:
                    raise RefreshUnconfirmed(_unknown_message(elapsed(), stake)) from exc
                wait_for(backoff, _sleep)
                backoff = min(backoff * 2, 15.0)
                continue
            if exc.code == "network" or exc.status in (502, 503, 504):
                presented += 1
                last_send_clock, last_failure_clock = sent_clock, _clock()
                if presented >= cap:
                    message = (_LOGOUT_UNANSWERED if mode == "logout" else unconfirmed(
                        _two_attempts(stake) if presented >= 2 else _unknown_message(elapsed(), stake)))
                    raise RefreshUnconfirmed(message) from exc
                continue
            if exc.status in (400, 401, 403):
                # A definite answer: nothing is left unknown to finish later.
                _note_presentations(None, 0, None, mode=record)
                raise SignInEnded("Your PhotonHub sign-in has ended. Run `photonhub login` to sign in again.") from exc
            raise
        policy.waiting = False
        return _parse_grant(value)


def _refresh_locked(state: SignIn, *, stake: Optional[_Stake] = None) -> tuple[SignIn, str]:
    """Rotate the refresh token, save the new one at once, and return an
    access token. The caller holds :func:`_locked` and loaded ``state``
    under it, so the token sent is the latest one. Nothing is sent when the
    sign-in folder cannot keep the presentation record (a full disk or a
    read-only folder): a rotated token that cannot be saved would be
    presented again later and end the sign-in.

    ``stake`` (by default, the saved credentials that work) tells
    :func:`_rotate` whether a late token may be presented. A Ctrl-C during
    it is raised afterwards, also when the refresh ends in an error. Logout
    renews through :func:`_rotate` itself: its pair goes into the record of
    the unfinished sign-out, never into the store."""
    policy = _Interrupts()
    token = state.secrets.get("refresh_token", "")
    stake = stake if stake is not None else _stake(state)
    try:
        with policy:
            grant = _rotate(state.service, token, record="required", policy=policy, stake=stake)
            state.account = grant.account
            state.entitlements = grant.entitlements
            state.refresh_expires_at = grant.refresh_expires_at
            state.secrets["refresh_token"] = grant.refresh_token
            state.secrets["access_token"] = grant.access_token
            try:
                _save(state)
                _note_presentations(None, 0, None, mode="best-effort")
            except OSError as exc:
                # The record still names the old token: the next use within
                # the grace presents it once more, before anything used the
                # pair that could not be saved.
                raise SignInError(
                    f"The renewed PhotonHub sign-in could not be saved in {config_home()} "
                    f"({exc.strerror or exc}). Free space there and use the SDK again soon to "
                    "finish the renewal; after that, run `photonhub login`.") from exc
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        if policy.presses:
            if isinstance(exc, SignInError):
                print(str(exc), file=sys.stderr, flush=True)
            raise KeyboardInterrupt from exc
        raise
    if policy.presses:
        raise KeyboardInterrupt
    return state, grant.access_token


def _mint_cloud_key(state: SignIn, access: str) -> None:
    value = _call(state.service, "POST", "/v1/keys", {"name": KEY_NAME}, bearer=access, ok=(200, 201))
    if (not isinstance(value, dict) or value.get("name") != KEY_NAME
            or not _KEY_ID.fullmatch(str(value.get("id")))):
        raise _protocol("cloud key")
    secret = _token(value.get("api_key"), "cloud key")
    # A key minted by a sign-in lasts as long as the sign-in did when it was minted.
    state.cloud_key = {"id": value["id"], "expires_at": state.refresh_expires_at}
    state.secrets["cloud_key"] = secret


def _mint_local_credential(state: SignIn, access: str) -> None:
    value = _call(state.service, "POST", "/v1/local-licenses/credentials", {"name": KEY_NAME},
                  bearer=access, ok=(200, 201))
    if (not isinstance(value, dict) or value.get("name") != KEY_NAME
            or not _KEY_ID.fullmatch(str(value.get("key_id")))):
        raise _protocol("local solver credential")
    secret = _token(value.get("token"), "local solver credential")
    state.local_credential = {"key_id": value["key_id"],
                              "expires_at": _timestamp(value.get("expires_at"), "credential expiry")}
    state.secrets["local_credential"] = secret


def _mint_locked(state: SignIn, access: str, *, cloud: bool = True,
                 local: bool = True) -> list[tuple[str, SignInError]]:
    """Mint what the account's entitlements allow; save; return the failures.
    A credential the account may no longer hold is dropped."""
    problems: list[tuple[str, SignInError]] = []
    for wanted, entitlement, attribute, secret, mint in (
            (cloud, "cloud_gpu", "cloud_key", "cloud_key", _mint_cloud_key),
            (local, "local_cpu", "local_credential", "local_credential", _mint_local_credential)):
        if not wanted:
            continue
        if not state.entitlements.get(entitlement):
            setattr(state, attribute, None)
            state.secrets.pop(secret, None)
            continue
        try:
            mint(state, access)
        except ServiceError as exc:
            problems.append((attribute, exc))
    _save(state)
    return problems


def _revoke(service: str, access: str, path: str, *,
            timeout: float = _TIMEOUT_S) -> Optional[SignInError]:
    """Revoke one credential; the failure, or None when it is revoked (or
    already gone)."""
    try:
        _call(service, "DELETE", path, bearer=access, ok=(200, 204), timeout=timeout)
    except ServiceError as exc:
        if exc.status == 404:
            return None
        return exc
    return None


def _warn_unrevoked(label: str, record: dict, problem: SignInError) -> None:
    from ._compat import caller_stacklevel
    warnings.warn(
        f"The PhotonHub service did not revoke the replaced {label} ({problem}). It stays "
        f"valid until {display_time(record['expires_at'])} or until `photonhub logout`.",
        UserWarning, stacklevel=caller_stacklevel())


def _remint_locked(state: SignIn, *, cloud: bool, local: bool, refused=()):
    """Refresh, mint new credentials, and revoke the ones they replace.
    ``refused`` holds secrets the service just refused (HTTP 401): they do
    not count as working when deciding whether a late token may be
    presented, which is decided for the whole saved sign-in."""
    old_cloud, old_local = state.cloud_key, state.local_credential
    state, access = _refresh_locked(state, stake=_stake(state, cloud=cloud, local=local, refused=refused))
    problems = _mint_locked(state, access, cloud=cloud, local=local)
    for wanted, label, old, new, field, path in (
            (cloud, "cloud key", old_cloud, state.cloud_key, "id", "/v1/keys/"),
            (local, "local solver credential", old_local, state.local_credential, "key_id",
             "/v1/local-licenses/credentials/")):
        if wanted and old and (not new or new[field] != old[field]):
            problem = _revoke(state.service, access, path + old[field])
            if problem is not None:
                _warn_unrevoked(label, old, problem)
    return state, problems


_warned: set = set()


def _warn_unconfirmed(problem: SignInError) -> None:
    """Say once per process what an unconfirmed or ended sign-in means."""
    text = str(problem)
    if text in _warned:
        return
    _warned.add(text)
    from ._compat import caller_stacklevel
    warnings.warn(text, UserWarning, stacklevel=caller_stacklevel())


def _keep_fresh_locked(state: SignIn, *, cloud: bool = False, local: bool = False) -> SignIn:
    """Refresh a sign-in in use before it runs out, or at once when its last
    refresh had no answer (so the service's grace can still finish it),
    minting again the credential the caller needs. A refresh that cannot
    reach the service leaves the current credentials in use. Skipped on a
    daemon thread, which the interpreter may stop mid-request: a rotation
    lost that way would end the sign-in."""
    due = _epoch(state.refresh_expires_at) - _now() < _REFRESH_AHEAD_S or _pending(state)
    if not due or threading.current_thread().daemon:
        return state
    try:
        state, _ = _remint_locked(state, cloud=cloud, local=local)
    except SignInEnded:
        raise
    except RefreshUnconfirmed as problem:
        _warn_unconfirmed(problem)  # saved credentials stay in use; the warning says what to do
    except SignInError:
        pass
    return state


def _recheck_access_locked(state: SignIn, entitlement: str) -> SignIn:
    """The saved account says it lacks ``entitlement`` (``cloud_gpu`` or
    ``local_cpu``): refresh once an hour at most to see a grant made since
    the last refresh, and mint the credential it allows."""
    if (state.entitlements.get(entitlement)
            or not _attempt_due(f"access_{entitlement}", _RECHECK_INTERVAL_S)):
        return state
    _note_attempt(f"access_{entitlement}")
    try:
        state, _ = _remint_locked(state, cloud=entitlement == "cloud_gpu",
                                  local=entitlement == "local_cpu")
    except SignInEnded:
        raise
    except SignInError:
        pass
    return state


def signed_in_service() -> Optional[str]:
    """The service of the SDK sign-in on this computer, read without any
    secret; None when the SDK is not signed in."""
    try:
        state = load(secrets=False)
    except SignInError:
        return None
    return state.service if state else None


def _first_problem(problems, fallback: str) -> SignInError:
    return problems[0][1] if problems else SignInError(fallback)


def _no_access(state: SignIn, what: str) -> SignInError:
    return SignInError(
        f"The account signed in on this computer ({state.email}) has no {what} access. "
        "If it was granted recently, sign in again with `photonhub login`.")


def cloud_credentials(expected_service: Optional[str] = None) -> Optional[tuple[str, str]]:
    """``(service, api_key)`` of the SDK sign-in, minting a key when the saved
    one is missing or expired; None when the SDK is not signed in.

    With ``expected_service`` (an explicit or ``PHOTONHUB_URL`` origin) the
    sign-in must be for that service: its key is never sent anywhere else."""
    if not _store_exists():
        return None  # nothing to lock, and nothing is created
    with _locked():
        state = load()
        if state is None:
            return None
        if expected_service is not None and not same_origin(state.service, expected_service):
            raise SignInError(
                f"The PhotonHub sign-in on this computer is for {state.service}, not "
                f"{expected_service}. Set PHOTONHUB_API_KEY for that service, or run "
                f"`photonhub login --service {expected_service}`.")
        state = _recheck_access_locked(state, "cloud_gpu")
        if not state.entitlements.get("cloud_gpu"):
            raise _no_access(state, "cloud GPU")
        if _usable(state.cloud_key, state.secrets.get("cloud_key")):
            state = _keep_fresh_locked(state, cloud=True)
        else:
            # The remint's refresh also extends the sign-in: one refresh, so an
            # outage holds the lock for one refresh, not two.
            state, problems = _remint_locked(state, cloud=True, local=False)
            if not _usable(state.cloud_key, state.secrets.get("cloud_key")):
                raise _first_problem(problems, "The PhotonHub sign-in could not provide a cloud key.")
        return state.service, state.secrets["cloud_key"]


def remint_cloud_key(service: str, failed_key: str) -> Optional[str]:
    """A new cloud key after the service refused ``failed_key`` (HTTP 401);
    None when the sign-in for ``service`` cannot provide one.

    ``failed_key`` must be the key the refused request carried. When another
    request or process already replaced it, the saved replacement is
    returned and nothing is minted or revoked; only the saved key that was
    refused, or one that has expired, is replaced and revoked."""
    if not _store_exists():
        return None
    with _locked():
        state = load()
        if (state is None or not same_origin(state.service, service)
                or not state.entitlements.get("cloud_gpu")):
            return None
        current = state.secrets.get("cloud_key")
        if current and current != failed_key and _usable(state.cloud_key, current):
            return current  # another process minted one already
        state, problems = _remint_locked(state, cloud=True, local=False, refused=(failed_key,))
        key = state.secrets.get("cloud_key")
        if not key or key == failed_key:
            if problems:
                raise problems[0][1]
            return None
        return key


def local_solver_token(service: str, *, refresh: bool = True) -> Optional[str]:
    """The local-solver credential of the SDK sign-in for ``service``, minted
    again when missing or expired; None when there is no such sign-in or the
    account has no local CPU access.

    With ``refresh=False`` (the background renewal) the sign-in is never
    refreshed: only a saved credential that can still be used is returned,
    else None, and the next run mints a new one on its own thread."""
    if not _store_exists():
        return None
    with _locked():
        state = load()
        if state is None or not same_origin(state.service, service):
            return None
        if not refresh:
            secret = state.secrets.get("local_credential")
            if state.entitlements.get("local_cpu") and _usable(state.local_credential, secret):
                return secret
            return None
        state = _recheck_access_locked(state, "local_cpu")
        if not state.entitlements.get("local_cpu"):
            return None
        if _usable(state.local_credential, state.secrets.get("local_credential")):
            state = _keep_fresh_locked(state, local=True)
        else:
            state, problems = _remint_locked(state, cloud=False, local=True)
            if not _usable(state.local_credential, state.secrets.get("local_credential")):
                raise _first_problem(problems, "The PhotonHub sign-in could not provide a local solver credential.")
        return state.secrets["local_credential"]


def remint_local_credential(service: str, failed_token: str) -> Optional[str]:
    """A new local-solver credential after the service refused
    ``failed_token`` (HTTP 401); None when the sign-in cannot provide one."""
    if not _store_exists():
        return None
    with _locked():
        state = load()
        if (state is None or not same_origin(state.service, service)
                or not state.entitlements.get("local_cpu")):
            return None
        current = state.secrets.get("local_credential")
        if current and current != failed_token and _usable(state.local_credential, current):
            return current
        state, problems = _remint_locked(state, cloud=False, local=True, refused=(failed_token,))
        token = state.secrets.get("local_credential")
        if not token or token == failed_token:
            if problems:
                raise problems[0][1]
            return None
        return token


def mark_local_credential_refused(service: str, token: str) -> None:
    """The service refused ``token`` (HTTP 401) during a background renewal.
    Mark the saved credential so the next run mints a new one on its own
    thread; nothing is refreshed here, and ``session.json`` is not
    rewritten (the mark goes to ``attempts.json``)."""
    if not _store_exists():
        return
    with _locked():
        state = load()
        if (state is None or not same_origin(state.service, service) or not state.local_credential
                or state.secrets.get("local_credential") != token):
            return
        _set_attempt_value("refused_local_credential", state.local_credential["key_id"])


def prepare_local_run(service: str, *, renewal_due: bool) -> None:
    """Keep the sign-in fresh for local runs, on the run's own thread: refresh
    it once less than 60 days are left of it, and mint a new local-solver
    credential when the license is due for renewal and the saved credential
    has expired or was refused. A run with a usable license does not need
    either, so they are tried at most once an hour by any process here, are
    skipped on a daemon thread (refresh-ahead never runs there), and never
    stop the run. A refresh still waits its full timeout: one that gave up
    early could lose the rotated token. A refresh whose last attempt had no
    answer is finished at once, whatever the hourly limit, so the service's
    grace can still save it; a Ctrl-C during it is raised after it is done."""
    try:
        state = load(secrets=False)
    except SignInError:
        return
    if state is None or not same_origin(state.service, service):
        return
    family_due = _epoch(state.refresh_expires_at) - _now() < _REFRESH_AHEAD_S
    credential_due = (renewal_due and state.entitlements.get("local_cpu")
                      and not _record_usable(state.local_credential))
    maybe_pending = isinstance(_attempt_value("refresh"), dict)
    if not (family_due or credential_due or maybe_pending) or threading.current_thread().daemon:
        return
    try:
        with _locked():
            if not maybe_pending and not _attempt_due("local_run", _RECHECK_INTERVAL_S):
                return
            state = load()
            if state is None or not same_origin(state.service, service):
                return
            if not _pending(state):
                if not (family_due or credential_due) or not _attempt_due("local_run", _RECHECK_INTERVAL_S):
                    return
                _note_attempt("local_run")
            if (renewal_due and state.entitlements.get("local_cpu")
                    and not _usable(state.local_credential, state.secrets.get("local_credential"))):
                # One refresh that also extends it; the license still works,
                # but a late token is presented only when no saved credential does.
                _remint_locked(state, cloud=False, local=True)
            else:
                _keep_fresh_locked(state, local=True)
    except (RefreshUnconfirmed, SignInEnded) as problem:
        _warn_unconfirmed(problem)  # once; the run goes ahead with the license it has
    except SignInError:
        pass  # the run goes ahead with the license it has


# --- an unfinished sign-out --------------------------------------------------
#
# A logout ends the sign-in on this computer before it asks the service for
# anything: it removes this computer's license, keeps the two tokens that can
# still finish the sign-out there, in a record of their own that nothing
# reads as a sign-in, then removes the saved sign-in and its credentials. ``ph.cloud``,
# local runs and the license renewal then see no sign-in, and nothing renews
# or mints from the record. The record goes once the service confirms the
# sign-out; ``photonhub logout`` finishes it later, ``photonhub logout
# --local`` forgets it, and ``photonhub login`` tries once to finish it, then
# forgets it. Several records are kept side by side (at most
# ``_PENDING_LIMIT``), so none is ever replaced without a word.

_PENDING_NAMES = ("refresh_token", "access_token")
_PENDING_LIMIT = 5
_RECORD_ID = re.compile(r"[0-9a-f]{16}\Z")


@dataclasses.dataclass
class _PendingSignOut:
    service: str
    email: str
    refresh_expires_at: str
    storage: str = "file"
    secrets: dict = dataclasses.field(default_factory=dict, repr=False)
    id: str = dataclasses.field(default_factory=lambda: os.urandom(8).hex())
    #: The logout meant to free this computer's installation and had not
    #: confirmed it yet (a kill may have stopped it): finishing says so.
    slot_held: bool = False


def _pending_path() -> Path:
    return config_home() / "signout-pending.json"


def _why(exc: BaseException) -> str:
    """An OS error's own words, else the message."""
    return str(getattr(exc, "strerror", None) or exc)


def _pending_users(record: _PendingSignOut) -> list:
    return [f"{record.service} sign-out {record.id} {name}" for name in _PENDING_NAMES]


class _PendingUnreadable(SignInError):
    """The record list exists but cannot be read now (permissions, I/O)."""


def _pending_damaged() -> SignInError:
    return SignInError("The record of an unfinished PhotonHub sign-out is damaged.")


def _delete_entries(users) -> list:
    """Delete keyring entries; returns those still there (a locked or
    missing keyring keeps them all)."""
    store = _keyring()
    if store is None:
        return list(users)
    left = []
    for user in users:
        try:
            store.delete_password(KEYRING_SERVICE, user)
            continue
        except Exception:
            pass
        try:
            if not store.get_password(KEYRING_SERVICE, user):
                continue  # it was not there
        except Exception:
            pass
        left.append(user)
    return left


def _read_pending() -> list:
    """The unfinished sign-outs, oldest first, without unlocking a keyring.
    Raises :class:`SignInError` when the record cannot be read or is damaged."""
    try:
        raw = _pending_path().read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise _PendingUnreadable(f"The record of an unfinished PhotonHub sign-out could not be read ({exc}).") from exc
    except UnicodeError as exc:
        raise _pending_damaged() from exc
    try:
        document = json.loads(raw)
        if (not isinstance(document, dict) or document.get("version") != 1
                or not isinstance(document.get("sign_outs"), list)):
            raise ValueError
        records = []
        for item in document["sign_outs"]:
            storage = item["storage"]
            email = _printable(item.get("email"), 254)
            expires = _printable(item.get("refresh_expires_at"), 64)
            values = item.get("secrets", {}) if storage == "file" else {}
            slot_held = item.get("slot_held", False)
            if (storage not in ("file", "keyring") or not email or not expires
                    or not _RECORD_ID.fullmatch(str(item.get("id"))) or not isinstance(values, dict)
                    or not isinstance(slot_held, bool)
                    or any(name not in _PENDING_NAMES or not isinstance(value, str)
                           for name, value in values.items())):
                raise ValueError
            records.append(_PendingSignOut(service_origin(item["service"]), email, expires, storage,
                                           dict(values), item["id"], slot_held))
    except (KeyError, TypeError, ValueError, SignInError) as exc:
        raise _pending_damaged() from exc
    return records


def _load_pending(*, secrets: bool = True) -> list:
    """The unfinished sign-outs, with their tokens unless ``secrets=False``.
    Raises :class:`KeyringUnavailable` when a keyring holding tokens cannot
    be read now. A record whose refresh token is gone can finish nothing:
    the caller drops it and says so."""
    records = _read_pending()
    if not secrets:
        return records
    for record in records:
        if record.storage != "keyring":
            continue
        store = _keyring()
        if store is None:
            raise KeyringUnavailable("The unfinished PhotonHub sign-out is kept in the system keyring, "
                                     "which is not available now.")
        for name, user in zip(_PENDING_NAMES, _pending_users(record)):
            try:
                value = store.get_password(KEYRING_SERVICE, user)
            except Exception as exc:  # a locked or failing keyring backend
                raise KeyringUnavailable("The system keyring holding the unfinished PhotonHub sign-out "
                                         "could not be read.") from exc
            if value:
                record.secrets[name] = value
    return records


def _write_pending(records) -> None:
    """Rewrite the record list (tokens of keyring records stay there);
    raises OSError when the folder refuses."""
    if not records:
        _pending_path().unlink(missing_ok=True)
        return
    items = []
    for record in records:
        item = {"id": record.id, "service": record.service, "email": record.email,
                "refresh_expires_at": record.refresh_expires_at, "storage": record.storage}
        if record.slot_held:
            item["slot_held"] = True
        if record.storage == "file":
            item["secrets"] = {name: record.secrets[name] for name in _PENDING_NAMES
                               if record.secrets.get(name)}
        items.append(item)
    _write_private(_pending_path(), {"version": 1, "sign_outs": items})


def _keep_pending_secrets(record: _PendingSignOut) -> None:
    """Put a record's tokens in the system keyring when its sign-in was kept
    there; on any keyring failure, in the owner-only file instead."""
    if record.storage != "keyring":
        return
    store = _keyring()
    try:
        if store is None:
            raise RuntimeError("no keyring")
        for name, user in zip(_PENDING_NAMES, _pending_users(record)):
            if record.secrets.get(name):
                store.set_password(KEYRING_SERVICE, user, record.secrets[name])
            else:
                with contextlib.suppress(Exception):
                    store.delete_password(KEYRING_SERVICE, user)
    except Exception:
        _delete_entries(_pending_users(record))
        record.storage = "file"


def _add_pending(record: _PendingSignOut) -> tuple[list, bool]:
    """Keep ``record`` beside the earlier ones. Returns the records dropped
    to stay within ``_PENDING_LIMIT`` and whether a damaged record list was
    replaced. Raises OSError when the folder refuses, keeping nothing, and
    when the earlier records cannot be read now: they are never overwritten
    then, since they may be readable later."""
    try:
        records, damaged = _read_pending(), False
    except _PendingUnreadable as exc:
        raise OSError(str(exc)) from exc
    except SignInError:
        records, damaged = [], True
    _keep_pending_secrets(record)
    records.append(record)
    dropped = records[:-_PENDING_LIMIT]
    try:
        _write_pending(records[-_PENDING_LIMIT:])
    except OSError:
        if record.storage == "keyring":
            _delete_entries(_pending_users(record))
        raise
    for old in dropped:
        _delete_entries(_pending_users(old))
    return dropped, damaged


def _update_pending(record: _PendingSignOut) -> None:
    """``record`` changed (a renewal brought new tokens, or the installation
    was freed): keep it, best effort. The caller holds the lock."""
    with contextlib.suppress(OSError, SignInError):
        _keep_pending_secrets(record)
        _write_pending([record if old.id == record.id else old for old in _read_pending()])


def _forget_pending(record: _PendingSignOut) -> list:
    """Remove ``record`` and its keyring entries. Returns the keyring
    entries that could not be removed (the record is then kept, so a retry
    can remove them); raises OSError when the folder refuses."""
    left = _delete_entries(_pending_users(record)) if record.storage == "keyring" else []
    if not left:
        _write_pending([old for old in _read_pending() if old.id != record.id])
    return left


def _pending_text(record: _PendingSignOut) -> str:
    return (f"the sign-in for {record.email} stays valid on {record.service} until "
            f"{display_time(record.refresh_expires_at)}")


def _sign_out_pending(record: _PendingSignOut, *, keep: bool) -> tuple[str, Optional[SignInError]]:
    """Finish an unfinished sign-out on the service, one request per step and
    no waiting: the saved access token first, which signs out without
    renewing anything, then a single renewal. Returns ``("signed_out" |
    "ended" | "unconfirmed" | "unfinishable", problem)``; ``unfinishable``
    means the refresh token is gone (a keyring entry deleted), so nothing
    can say whether the sign-in ended. With ``keep`` a renewed pair replaces
    the record's tokens (the caller holds the lock)."""
    access = record.secrets.get("access_token")
    if access:
        try:
            _call(record.service, "DELETE", "/v1/auth/session", bearer=access, ok=(200, 204),
                  timeout=_LOGOUT_STEP_TIMEOUT_S)
            return "signed_out", None
        except ServiceError as exc:
            if exc.status not in (401, 403):
                return "unconfirmed", exc  # unreachable or failing: nothing more now
            # A saved access token may have been purged: a refusal proves nothing.
    if not record.secrets.get("refresh_token"):
        return "unfinishable", None
    try:
        grant = _rotate(record.service, record.secrets.get("refresh_token", ""), record="off", mode="single")
    except SignInEnded:
        return "ended", None
    except SignInError as exc:
        return "unconfirmed", exc
    if keep:
        record.secrets.update(refresh_token=grant.refresh_token, access_token=grant.access_token)
        record.refresh_expires_at = grant.refresh_expires_at
        _update_pending(record)
    try:
        _call(record.service, "DELETE", "/v1/auth/session", bearer=grant.access_token, ok=(200, 204),
              timeout=_LOGOUT_STEP_TIMEOUT_S)
    except ServiceError as exc:
        if exc.status == 401:
            return "ended", None  # a fresh access token refused: the sign-in has ended
        return "unconfirmed", exc
    return "signed_out", None


def _discard_pending(records, problems: list) -> None:
    """Forget the records login tried, by id: a record written since stays,
    and so does one whose keyring entries could not be removed (the next
    login or logout tries it again)."""
    tried = {record.id for record in records}
    try:
        with _locked():
            kept = []
            for old in _read_pending():
                if old.id not in tried or (old.storage == "keyring" and _delete_entries(_pending_users(old))):
                    kept.append(old)
            _write_pending(kept)
    except (OSError, SignInError) as exc:
        problems.append(f"Could not remove the record of an earlier unfinished sign-out ({exc}).")


def _unfinishable(record: _PendingSignOut) -> str:
    return (f"The unfinished sign-out of {record.email} on {record.service} can no longer be finished from "
            f"this computer: its refresh token is missing (a keyring entry was deleted). Its record is removed; "
            f"{_pending_text(record)}, unless the account password is reset, which ends every sign-in of "
            "the account.")


def _pending_lines(*, signed_in: bool = False) -> list:
    """What ``photonhub whoami`` says about unfinished sign-outs. While a
    newer sign-in is saved, ``logout`` and ``--local`` would end that one
    too, so neither is suggested: the next logout retries them anyway."""
    try:
        records = _read_pending()
    except _PendingUnreadable as exc:
        if signed_in:
            return [f"{exc} It is kept: make it readable, and the next `photonhub logout` tries it again."]
        return [f"{exc} Make it readable, then run `photonhub logout` to finish it or `photonhub logout "
                "--local` to forget it."]
    except SignInError as exc:
        if signed_in:
            return [f"{exc} The next `photonhub logout` replaces it."]
        return [f"{exc} Run `photonhub logout --local` to remove it."]
    if signed_in:
        return [_retried_later(record) for record in records]
    return [f"Signed out on this computer ({record.email}); the sign-out on {record.service} is not "
            "confirmed. Run `photonhub logout` when online to finish it, or `photonhub logout --local` "
            "to forget it." for record in records]


def _retried_later(record: _PendingSignOut, why: str = "is not confirmed") -> str:
    return (f"An earlier sign-out of {record.email} on {record.service} {why}; the next `photonhub logout` "
            f"tries it again. That sign-in stays valid there until "
            f"{display_time(record.refresh_expires_at)}, or until the account password is reset.")


# --- photonhub login ---------------------------------------------------------

def _is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text(errors="replace").lower()
    except OSError:
        return False


# The names the service accepts in ``platform`` (its fixed lists); anything
# else is sent as ``unknown``, so an unusual system can still sign in.
_PLATFORM_SYSTEMS = frozenset({"macos", "windows", "linux", "cygwin", "msys", "aix", "sunos5"})
_NUMBERED_SYSTEM = re.compile(r"(?:freebsd|openbsd|netbsd)[0-9]{1,3}\Z")
_PLATFORM_ARCHES = frozenset({
    "x64", "arm64", "x86", "i386", "i486", "i586", "i686", "armv6l", "armv7l", "armv8l",
    "aarch64_be", "ppc", "ppc64", "ppc64le", "s390x", "riscv64", "loongarch64", "mips",
    "mips64", "sparc64"})


def client_platform() -> str:
    """This computer's platform as shown on the approval page:
    ``<system>-<arch>``, plus ``-wsl`` inside WSL, each from the service's
    fixed lists and ``unknown`` otherwise."""
    if sys.platform == "darwin":
        system = "macos"
    elif sys.platform == "win32":
        system = "windows"
    elif sys.platform.startswith("linux"):
        system = "linux"
    else:
        system = re.sub(r"[^a-z0-9]", "", sys.platform.lower())
    if system not in _PLATFORM_SYSTEMS and not _NUMBERED_SYSTEM.fullmatch(system):
        system = "unknown"
    machine = _platform.machine().lower()
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(machine, machine)
    if arch not in _PLATFORM_ARCHES:
        arch = "unknown"
    name = f"{system}-{arch}"
    if system == "linux" and _is_wsl():
        name += "-wsl"
    return name


def _open_browser(url: str) -> bool:
    """Open ``url`` in a graphical browser on this computer, when one exists."""
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False  # the browser would open on the far side
    if sys.platform.startswith("linux") and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        browser = webbrowser.get()
    except webbrowser.Error:
        return False
    if Path(str(getattr(browser, "name", "") or "")).name in _CONSOLE_BROWSERS:
        return False
    try:
        return bool(browser.open(url, new=2))
    except Exception:
        return False


def _browser_url(value, service: str) -> str:
    text = _printable(value, 2048)
    if text is None or " " in text:
        raise _protocol("sign-in page address")
    parsed = urllib.parse.urlsplit(text)
    local = urllib.parse.urlsplit(service).scheme == "http"
    if (parsed.scheme not in (("https", "http") if local else ("https",))
            or not parsed.hostname or parsed.username or parsed.password):
        raise _protocol("sign-in page address")
    return text


def _bounded_int(value, low: int, high: int, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise _protocol(what)
    return value


def _parse_start(value, service: str) -> _Device:
    if not isinstance(value, dict):
        raise _protocol("sign-in code response")
    device_code = value.get("device_code")
    if not isinstance(device_code, str) or not _DEVICE_CODE.fullmatch(device_code):
        raise _protocol("device code")
    user_code = _printable(value.get("user_code"), 32)
    if user_code is None or " " in user_code:
        raise _protocol("sign-in code")
    return _Device(
        device_code=device_code, user_code=user_code,
        uri=_browser_url(value.get("verification_uri"), service),
        uri_complete=_browser_url(value.get("verification_uri_complete"), service),
        expires_in=_bounded_int(value.get("expires_in"), 1, 3600, "code lifetime"),
        interval=_bounded_int(value.get("interval"), 1, 60, "polling interval"))


def _device_sign_in_off(exc: ServiceError) -> bool:
    """Whether the service answered that device sign-in is switched off or
    does not exist there (a service from before it)."""
    return exc.status == 404 or (exc.code or "") in _DEVICE_OFF_CODES


def _device_off_error(service: str) -> SignInError:
    return SignInError(
        f"Sign-in from the SDK is not available on {service} yet. For the cloud, create a key "
        "on the Account page of the account portal and set PHOTONHUB_API_KEY.")


def _poll(service: str, device: _Device) -> _Grant:
    """Poll the token route at the service's interval until the code is
    approved, denied or expires (RFC 8628). ``slow_down`` and a 429 each add
    5 seconds to the interval for good, and a 429's ``Retry-After`` is waited
    in full before the next poll."""
    deadline = _clock() + device.expires_in
    interval = device.interval
    wait = interval
    failures = 0
    while True:
        _sleep(wait)
        if _clock() >= deadline:
            raise SignInError("The sign-in code expired before it was approved. Run `photonhub login` again.")
        wait = interval
        try:
            return _parse_grant(_call(service, "POST", "/v1/auth/device/token",
                                      {"device_code": device.device_code}))
        except ServiceError as exc:
            if exc.code == "authorization_pending":
                failures = 0
            elif exc.code == "slow_down":
                interval += 5
                wait = interval
            elif exc.code == "expired_token":
                raise SignInError("The sign-in code expired or was already used. "
                                  "Run `photonhub login` again.") from None
            elif exc.code == "access_denied":
                raise SignInError("The sign-in was denied in the browser. Nothing was saved.") from None
            elif exc.status == 429:
                interval += 5
                wait = max(interval, exc.retry_after or 0)
            elif _device_sign_in_off(exc):
                raise _device_off_error(service) from None
            elif exc.code in ("network", "unreachable") or (exc.status or 0) >= 500:
                failures += 1
                if failures >= _TRANSIENT_POLL_FAILURES:
                    raise
            else:
                raise


def _end_quietly(previous: SignIn) -> None:
    """Sign out a sign-in this one replaced, best effort: one refresh, no
    retry; failing that, its saved access token, which the service accepts
    for a sign-out even when expired. A Ctrl-C stops it and is raised."""
    access = None
    try:
        access = _rotate(previous.service, previous.secrets.get("refresh_token", ""),
                         record="off", mode="single").access_token
    except SignInError:
        access = previous.secrets.get("access_token")
    if access:
        with contextlib.suppress(SignInError):
            _call(previous.service, "DELETE", "/v1/auth/session", bearer=access, ok=(200, 204))


def _activate_license(state: SignIn) -> tuple[str, str, Optional[dict]]:
    """Activate this computer's local license when a local solver is found
    (the discovery a local run uses); ``(outcome, line, entitlement)`` where
    the outcome is ``active``, ``skipped``, ``deferred`` (no local solver
    yet) or ``failed``. Without a solver nothing is asked of the service, so
    a sign-in for the cloud alone starts no trial."""
    if not state.entitlements.get("local_cpu"):
        return "skipped", "", None
    from .runners import phsolver as runner
    try:
        solver = runner.find_solver()
    except Exception as exc:  # a bad PHOTONHUB_SOLVER explains itself
        return "failed", f"Local solver license: not activated ({exc}).", None
    if solver is None:
        return "deferred", ("Local solver license: none yet, because no local solver was found. "
                            "It is set up at your first local run; signing in alone starts no trial."), None
    token = state.secrets.get("local_credential")
    if not token:
        return "failed", ("Local solver license: not activated, because no local solver "
                          "credential could be created. It is tried again at your first local run."), None
    try:
        # Outside the sign-in lock: login cleared the markers under it, so
        # this activation touches none, and one a logout wrote meanwhile
        # stops it, or removes what it installed.
        result = local_license.activate(solver, state.service, token, background=True)
    except local_license.LicenseNotRequired:
        return "skipped", "Local solver license: not needed by the installed solver.", None
    except (local_license.LicenseError, OSError) as exc:
        return "failed", f"Local solver license: not activated. {exc}", None
    return "active", (f"Local solver license: valid until {display_time(result['expires_at'])} "
                      f"for installation {result['installation_id']}."), result.get("entitlement")


def _local_cpu_line(state: SignIn, entitlement: Optional[dict], *, deferred: bool = False) -> str:
    if not state.entitlements.get("local_cpu"):
        return "Local CPU: not enabled for this account."
    if deferred:
        return "Local CPU: the plan is shown once this computer's license is set up."
    return f"Local CPU: {plan_text(entitlement)}."


def login(service: Optional[str] = None, *, open_browser: bool = True,
          echo: Callable[[str], None] = print) -> dict:
    """Sign this computer in through the browser, mint its credentials and,
    when a local solver is installed, activate its local license. Returns
    ``{"state", "lines", "warnings"}``: the summary to print and what did not
    work."""
    from . import __version__
    service = service_origin(service if service is not None else default_service())
    try:
        started = _call(service, "POST", "/v1/auth/device/start", {
            "client_name": CLIENT_NAME, "client_version": __version__,
            "platform": client_platform()})
    except ServiceError as exc:
        if _device_sign_in_off(exc):
            raise _device_off_error(service) from None
        raise
    device = _parse_start(started, service)
    echo(f"To sign in, open {device.uri} in a browser on any device and enter this code:")
    echo("")
    echo(f"    {device.user_code}")
    echo("")
    if open_browser and _open_browser(device.uri_complete):
        echo("A browser window was opened at that page.")
    else:
        echo(f"Or open this link, which fills in the code: {device.uri_complete}")
    minutes = max(1, round(device.expires_in / 60))
    echo(f"Waiting for you to approve the sign-in (the code expires in {minutes} minutes)...")
    try:
        grant = _poll(service, device)
    except KeyboardInterrupt:
        raise SignInCancelled("Sign-in cancelled before it was approved. Nothing was saved.") from None
    warnings_ = []
    previous = None
    pending: list = []
    with _locked():
        try:
            previous = load()
        except KeyringUnavailable:
            warnings_.append("The previous sign-in could not be read from the system keyring, so "
                             "it was not signed out on the service; it ends on its own.")
        except SignInError:
            pass  # a damaged store is replaced
        try:
            pending = _load_pending()
        except KeyringUnavailable:
            # Kept as they are, for the next login or logout to finish; no
            # `logout` advice, which would end this new sign-in too.
            try:
                warnings_.extend(_retried_later(record, "was not finished: the system keyring holding it "
                                                "is locked or unavailable") for record in _read_pending())
            except SignInError:
                warnings_.append("The system keyring holding earlier unfinished sign-outs is locked or "
                                 "unavailable, so they were not finished on the service; the next "
                                 "`photonhub logout` tries them again.")
        except _PendingUnreadable as exc:
            warnings_.append(f"{exc} It is kept, and the next `photonhub logout` tries it again once it "
                             "is readable.")
        except SignInError as exc:
            try:
                _pending_path().unlink(missing_ok=True)
                warnings_.append(f"{exc} It was removed; the sign-in it was for may stay valid on its "
                                 "service until it expires.")
            except OSError as problem:
                warnings_.append(f"{exc} It could not be removed ({problem.strerror or problem}).")
        state = SignIn(service=service, account=grant.account, entitlements=grant.entitlements,
                       refresh_expires_at=grant.refresh_expires_at, signed_in_at=int(_now()),
                       storage="keyring" if _keyring() is not None else "file",
                       secrets={"refresh_token": grant.refresh_token,
                                "access_token": grant.access_token})
        if previous is not None and previous.service != service and previous.storage == "keyring":
            _forget_keyring(previous)
        _save(state)  # the sign-in itself is usable from here on
        _attempts_path().unlink(missing_ok=True)
        try:
            local_license.mark_sdk_signed_in()
        except OSError as exc:
            warnings_.append(f"Could not clear this computer's local sign-out marker ({exc}).")
        problems = _mint_locked(state, grant.access_token)
    if previous is not None and previous.secrets.get("refresh_token") != grant.refresh_token:
        try:
            _end_quietly(previous)
        except KeyboardInterrupt:
            raise SignInCancelled(
                f"Stopped. You are signed in to {service} as {state.email}; the sign-in this one "
                "replaced was not signed out and ends on its own.") from None
    # One try to finish each earlier sign-out on the service, with no
    # waiting; then its record is forgotten either way.
    tried: list = []
    try:
        for record in pending:
            tried.append(record)
            outcome, problem = _sign_out_pending(record, keep=False)
            if outcome == "unconfirmed":
                warnings_.append(f"An earlier sign-out could not be confirmed ({problem}) and is not kept: "
                                 f"{_pending_text(record)}, unless the account password is reset, which ends "
                                 "every sign-in of the account.")
            elif outcome == "unfinishable":
                warnings_.append(_unfinishable(record))
    except KeyboardInterrupt:
        raise SignInCancelled(
            f"Stopped. You are signed in to {service} as {state.email}; an earlier sign-out was "
            "not finished on the service, and that sign-in ends on its own.") from None
    finally:
        if tried:
            _discard_pending(tried, warnings_)
    for attribute, problem in problems:
        what = "cloud key" if attribute == "cloud_key" else "local solver credential"
        warnings_.append(f"Could not create the {what}: {problem} It is tried again when it is needed.")
    outcome, license_line, entitlement = _activate_license(state)
    if outcome == "failed":
        warnings_.append(license_line)
    where = ("the system keyring" if state.storage == "keyring"
             else f"{session_path()}, readable only by you")
    lines = [
        f"Signed in to {service} as {state.email}.",
        _local_cpu_line(state, entitlement, deferred=outcome == "deferred"),
        "Cloud GPU: " + ("allowed." if state.entitlements["cloud_gpu"] else "not enabled for this account."),
    ]
    if state.account["education_verified"]:
        lines.append("Education status: verified.")
    if outcome != "failed" and license_line:
        lines.append(license_line)
    lines.append(f"The sign-in is saved in {where}. It lasts until "
                 f"{display_time(state.refresh_expires_at)} and extends while you use it.")
    return {"state": state, "lines": lines, "warnings": warnings_}


# --- photonhub logout --------------------------------------------------------

_STOPPING = ("Stopping the sign-out once the request in flight is answered; this computer is "
             "already signed out. Press Ctrl-C again to stop now.")
_STOPPING_SERVICE = ("Stopping the sign-out once the request in flight is answered. Press Ctrl-C again "
                     "to stop now.")
_SIGNING_OUT_HERE = (
    "Signing this computer out first, which takes a moment (the system keyring may ask for permission); "
    "the sign-out stops once that is done.",
    "Still signing this computer out; the sign-out stops once that is done.")
_SLOT_HELD = ("It stays counted against the account until you sign in again and run "
              "`photonhub license deactivate`.")
_SLOT_MAYBE_HELD = ("If it was not freed, it stays counted against the account until you sign in again "
                    "and run `photonhub license deactivate`.")
_EARLIER_SLOT = ("The earlier logout did not confirm that the service freed this computer's local "
                 f"solver installation. {_SLOT_MAYBE_HELD}")
_KEYRING_LEFT = ("Unlock the system keyring and run `photonhub logout --local` again to remove "
                 "them.")


def logout(*, local: bool = False, echo: Callable[[str], None] = print) -> bool:
    """End the SDK sign-in, on this computer first and then on the service.
    Returns whether every step worked; each line printed says what happened.

    Under the sign-in lock, before anything is sent, with Ctrl-C, SIGTERM
    and SIGHUP held for those few writes: mark the SDK signed out, remove
    this computer's license (unless Workbench is signed in), keep the two
    tokens that can finish the sign-out in a record nothing reads as a
    sign-in, and remove the saved sign-in with its keyring entries. The
    license goes before the keyring calls, so even a stop nothing can hold
    off leaves the whole saved sign-in or no usable license; a logout stopped
    or killed after those writes leaves at most the record. Then, from
    memory: free this computer's installation with the local solver
    credential, renew to revoke both credentials (a renewed pair goes into
    the record, never back into the store) and sign out; the record goes once
    the service confirms. A later ``logout`` finishes a record left behind,
    and ``local=True`` (``photonhub logout --local``) ends the sign-in here
    and forgets the records without contacting the service. With no saved
    sign-in, both remove a license no sign-in holds any more (one an
    explicit activation made with another credential stays).

    When the keyring holding the secrets cannot be read, nothing is changed.
    A saved sign-in that cannot be read is removed with the license. What
    the folder refused to write or remove is reported."""
    with _locked():
        if local:
            return _logout_here(echo)
        try:
            state = load()
        except KeyringUnavailable:
            return _logout_without_keyring(echo)
        except SignInError as exc:
            # Nothing can be sent for it; local use ends all the same, the
            # license included, and earlier records are finished.
            echo(f"{exc} Removing it.")
            with contextlib.suppress(OSError):
                local_license.mark_sdk_signed_out()
            _end_local_license(echo, leftover=False)
            readable = None
            with contextlib.suppress(SignInError):
                readable = load(secrets=False)
            _remove_reporting(readable, echo, ended=False)
            if readable is not None:
                echo(f"Nothing could be sent to the service: {_pending_text(readable)}, unless the "
                     "account password is reset, which ends every sign-in of the account.")
            _finish_pending_locked(echo, after_logout=True)
            return False
        if state is None:
            # A license no sign-in holds any more goes too.
            license_ok = _end_local_license(echo, leftover=True)
            return _finish_pending_locked(echo) and license_ok
        return _logout_locked(state, echo)


def _end_local_license(echo, *, leftover: bool) -> bool:
    """Remove this computer's licenses once no client holds a sign-in here.
    Workbench's license stays while it is signed in. With no saved SDK
    sign-in (``leftover``), a license file an explicit activation installed
    with a credential other than the sign-in's, unchanged since, stays too
    (``activated.explicit`` holds its SHA-256); any other is a sign-in's that
    outlived it (a sign-out that stopped, a saved sign-in deleted by hand)
    and goes. Says what it kept or removed, naming the folders it looked in;
    False when the folder refused."""
    try:
        files = local_license.license_files()
        if not files:
            return True
        if local_license.workbench_signed_in():
            if leftover:
                echo("Kept this computer's local solver license: Workbench is still signed in, and signing "
                     "out of Workbench removes it.")
            return True
        kept = local_license.explicit_licenses() if leftover else []
        if kept is None:
            echo("Kept this computer's local solver license: whether `photonhub license activate` made it "
                 f"cannot be checked, because {local_license.license_home()} cannot be read in full.")
            return True
        gone = [path for path in files if path not in kept]
        if gone:
            local_license.remove_licenses(keep=kept)
    except (OSError, local_license.LicenseError) as exc:
        echo(f"Could not remove this computer's local solver license files ({_why(exc)}).")
        return False
    if gone and leftover:
        names = ", ".join(path.name for path in gone)
        it = "it" if len(gone) == 1 else "them"
        # The kept explicit license shares this installation: deactivating
        # would remove it too, so that advice is given only when none stays.
        slot = ("This computer's installation stays in use by the license kept below." if kept else
                "If its installation was not freed, it stays counted against the account until you sign "
                "in again and run `photonhub license deactivate`.")
        echo(f"Removed {names} in {local_license.license_home()}: no sign-in is saved in {config_home()}, "
             f"so none holds {it} (a sign-out stopped before removing {it}, or the saved sign-in was "
             f"deleted). {slot}")
    elif gone:
        echo(f"Removed this computer's local solver license; its installation was not freed on the "
             f"service. {_SLOT_HELD}")
    if kept:
        names = ", ".join(path.name for path in kept)
        it = "it" if len(kept) == 1 else "them"
        echo(f"Kept {names} in {local_license.license_home()}: `photonhub license activate` made {it} with a "
             f"credential other than a sign-in (such as PHOTONHUB_LOCAL_SOLVER_TOKEN), so no sign-in holds "
             f"{it}. To remove {it}, delete {it}, or run `photonhub license deactivate`, which also frees the "
             "installation and marks this computer deactivated for Workbench too.")
    return True


def _logout_without_keyring(echo) -> bool:
    try:
        state = load(secrets=False)
    except SignInError:
        state = None
    echo("Could not sign out: the system keyring that holds this sign-in is locked or unavailable.")
    if state is not None:
        echo(f"The sign-in for {state.email} stays active on {state.service} until "
             f"{display_time(state.refresh_expires_at)}.")
    echo("Nothing was changed on this computer. Unlock the system keyring and run `photonhub logout` "
         "again. If it cannot be unlocked, run `photonhub logout --local` first: it removes this "
         "computer's local solver license and stops local runs, but keeps the saved sign-in in "
         f"{session_path()}, which `ph.cloud` uses again once the keyring unlocks. Only then delete "
         "that file, which ends its use here and leaves its secrets in the keyring.")
    return False


def _remove_reporting(state: Optional[SignIn], echo, *, ended: bool) -> bool:
    """Remove a damaged saved sign-in; say plainly when the folder refused."""
    try:
        _remove(state)
    except OSError as exc:
        what = ("It no longer works: the sign-in ended on the service." if ended else
                "It still holds the sign-in: run `photonhub logout` again once the folder is writable.")
        echo(f"Could not remove the saved sign-in at {session_path()} ({exc.strerror or exc}). {what}")
        return False
    echo("Removed the saved sign-in from this computer.")
    return True


def _store_users(state: SignIn) -> list:
    return [_keyring_user(state.service, name) for name in _SECRET_NAMES]


def _remove_store(state: Optional[SignIn], *, keep_when_left: bool = False) -> list:
    """Remove the saved sign-in: its keyring entries, then ``session.json``.
    Returns the keyring entries left; with ``keep_when_left`` the file stays
    then, so a retry can remove them. Raises OSError when the folder
    refuses. ``attempts.json`` is left to the caller."""
    left = (_delete_entries(_store_users(state))
            if state is not None and state.storage == "keyring" else [])
    if not (left and keep_when_left):
        session_path().unlink(missing_ok=True)
    return left


def _logout_here(echo) -> bool:
    """``photonhub logout --local``: end the sign-in on this computer and
    forget the unfinished sign-outs, contacting no service."""
    ok = True
    stored = _store_exists()
    try:
        state = load(secrets=False)
    except SignInError:
        state = None  # damaged: removed all the same
    unreadable = None
    try:
        records, damaged = _read_pending(), False
    except _PendingUnreadable as exc:
        # Its keyring entries cannot be named now: kept, never orphaned.
        records, damaged, unreadable = [], False, exc
    except SignInError:
        records, damaged = [], True
    if unreadable is not None:
        ok = False
        echo(f"{unreadable} It is kept: make it readable and run `photonhub logout --local` again.")
    if not stored:
        ok = _end_local_license(echo, leftover=True) and ok  # one no sign-in holds any more
        if not records and not damaged:
            if unreadable is None:
                echo("Not signed in.")
            return ok
    if stored:
        try:
            local_license.mark_sdk_signed_out()
        except OSError as exc:
            ok = False
            echo(f"Could not write the SDK's sign-out marker in the local license folder "
                 f"({exc.strerror or exc}).")
        try:
            if local_license.has_installation() and not local_license.workbench_signed_in():
                local_license.remove_licenses()
                echo(f"Removed this computer's local solver license; its installation was not freed "
                     f"on the service. {_SLOT_HELD}")
        except (OSError, local_license.LicenseError) as exc:
            ok = False
            echo(f"Could not remove this computer's local solver license files ({exc}).")
        try:
            left = _remove_store(state, keep_when_left=True)
        except OSError as exc:
            ok = False
            echo(f"Could not remove the saved sign-in at {session_path()} ({exc.strerror or exc}). "
                 "It still holds the sign-in: run `photonhub logout --local` again once the folder is "
                 "writable.")
        else:
            if left:
                ok = False
                echo(f"Could not remove {len(left)} secrets of this sign-in from the system keyring, which "
                     f"is locked or unavailable, so the saved sign-in is kept, and `ph.cloud` uses it again "
                     f"once the keyring unlocks. {_KEYRING_LEFT} To end its use here and leave them in the "
                     f"keyring instead, delete {session_path()}.")
            else:
                with contextlib.suppress(OSError):
                    _attempts_path().unlink(missing_ok=True)
                echo("Removed the saved sign-in from this computer.")
                if state is not None:
                    echo(f"Nothing was sent to the service: the sign-in for {state.email} stays valid on "
                         f"{state.service} until {display_time(state.refresh_expires_at)}.")
    if damaged:
        try:
            _pending_path().unlink(missing_ok=True)
            echo("Removed a damaged record of an unfinished sign-out.")
        except OSError as exc:
            ok = False
            echo(f"Could not remove the record at {_pending_path()} ({exc.strerror or exc}).")
    for record in records:
        try:
            left = _forget_pending(record)
        except (OSError, SignInError) as exc:
            ok = False
            echo(f"Could not remove the record of the unfinished sign-out at {_pending_path()} "
                 f"({_why(exc)}).")
            continue
        if left:
            ok = False
            echo(f"Could not remove the unfinished sign-out of {record.email} from the system keyring "
                 f"({len(left)} secrets left). {_KEYRING_LEFT}")
        else:
            echo(f"Forgot the unfinished sign-out: {_pending_text(record)}.")
            if record.slot_held:
                echo(_EARLIER_SLOT)
    return ok


def _finish_one(record: _PendingSignOut, echo) -> bool:
    """Finish one unfinished sign-out on the service; forget it once the
    service signed it out or answered that it has ended."""
    outcome, problem = _sign_out_pending(record, keep=True)
    if outcome == "unfinishable":
        echo(_unfinishable(record))
        if record.slot_held:
            echo(_EARLIER_SLOT)
        with contextlib.suppress(OSError, SignInError):
            _forget_pending(record)
        return False
    if outcome == "unconfirmed":
        echo(f"Could not sign out on the service ({problem}). This computer is already signed out; "
             f"{_pending_text(record)}.")
        echo("Run `photonhub logout` again when the service is reachable, or `photonhub logout --local` "
             "to forget it.")
        return False
    echo(f"Signed out of {record.service} ({record.email})." if outcome == "signed_out"
         else f"The sign-in for {record.email} had already ended on the service.")
    if record.slot_held:
        echo(_EARLIER_SLOT)
    try:
        left = _forget_pending(record)
    except (OSError, SignInError) as exc:
        echo(f"Could not remove the record of the finished sign-out at {_pending_path()} "
             f"({_why(exc)}); it is no longer needed.")
        return False
    if left:
        echo(f"Could not remove the finished sign-out's tokens from the system keyring "
             f"({len(left)} left). {_KEYRING_LEFT}")
        return False
    return True


def _finish_pending_locked(echo, *, skip: str = "", after_logout: bool = False,
                           own_ended: bool = False) -> bool:
    """Finish every unfinished sign-out (but ``skip``, a record id) on the
    service, one try each with no waiting. ``after_logout``: called at the
    end of a logout, which never says "Not signed in". ``own_ended``: that
    logout's own sign-in has ended on the service, which a stop then says."""
    try:
        records = [record for record in _load_pending() if record.id != skip]
    except KeyringUnavailable as exc:
        echo(f"Could not finish the sign-out on the service: {exc} Unlock it and run `photonhub logout` "
             "again, or run `photonhub logout --local` to forget it.")
        return False
    except _PendingUnreadable as exc:
        echo(f"{exc} It is kept: make it readable and run `photonhub logout` again, or run "
             "`photonhub logout --local` to remove it.")
        return False
    except SignInError as exc:
        echo(f"{exc} Removing it.")
        try:
            _pending_path().unlink(missing_ok=True)
        except OSError as problem:
            echo(f"Could not remove it at {_pending_path()} ({problem.strerror or problem}).")
        return False
    if not records:
        if not after_logout:
            echo("Not signed in.")
        return True
    ok = True
    for record in records:
        try:
            ok = _finish_one(record, echo) and ok
        except KeyboardInterrupt:
            raise SignInCancelled(
                ("Stopped. This computer is signed out and its sign-in has ended on the service; "
                 if own_ended else "Stopped. This computer stays signed out; ")
                + "the earlier sign-outs not yet finished are kept for the next `photonhub logout`.") from None
    return ok


@dataclasses.dataclass
class _Logout:
    """One logout: what it kept and what it found."""
    record: Optional[_PendingSignOut] = None  # what finishing the sign-out needs, when kept
    record_error: Optional[OSError] = None  # why it could not be kept
    store_error: Optional[OSError] = None  # why the saved sign-in could not be removed
    release: bool = False  # this computer's installation is to be freed
    freed: bool = False
    slot_said: bool = False
    reason: str = "no credential was left to ask with"
    ended: bool = False
    signed_out_here: bool = False  # the marker, the license and the saved sign-in all went
    ok: bool = True


@contextlib.contextmanager
def _deferred_kills():
    """Hold SIGTERM and SIGHUP (a kill, a closed terminal, a dropped SSH
    session) during the few writes that end the sign-in here, then deliver
    them: those writes finish together. Ctrl-C is held by the caller's
    :class:`_Interrupts`. Only the main thread receives signals."""
    caught: list = []
    previous: dict = {}
    if threading.current_thread() is threading.main_thread():
        for name in ("SIGTERM", "SIGHUP"):
            number = getattr(signal, name, None)
            if number is None:
                continue
            try:
                if signal.getsignal(number) is not signal.SIG_IGN:
                    previous[number] = signal.signal(number, lambda signum, frame: caught.append(signum))
            except (ValueError, OSError, TypeError):
                pass
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler if handler is not None else signal.SIG_DFL)
        for number in caught:
            signal.raise_signal(number)


def _end_here(state: SignIn, echo) -> _Logout:
    """End the sign-in on this computer before anything is sent, in this
    order: the marker, this computer's license, the record of what finishing
    the sign-out needs (tokens only), then the saved sign-in with its keyring
    entries. Says what was done; what a failure means is said once the
    service answered."""
    here = _Logout()
    try:
        if local_license.has_installation():
            if local_license.workbench_signed_in():
                echo("Kept this computer's local solver license: Workbench is still signed in, and signing "
                     "out of Workbench removes it.")
            else:
                here.release = True
    except (OSError, local_license.LicenseError) as exc:
        here.ok = False
        echo(f"Could not update this computer's local solver license ({exc}).")
    tokens = (("refresh_token", state.secrets.get("refresh_token")),
              ("access_token", state.secrets.get("access_token")))
    record = _PendingSignOut(state.service, state.email, state.refresh_expires_at, state.storage,
                             {name: value for name, value in tokens if value}, slot_held=here.release)
    notes: list = []
    dropped, damaged, left, license_removed = [], False, [], False
    with _deferred_kills():
        # The license goes right after the marker, before the slower keyring
        # calls: a stop that cannot be held (SIGKILL, power loss, a Windows
        # console close) then leaves either the whole saved sign-in, which
        # the next logout ends, or no usable license.
        try:
            local_license.mark_sdk_signed_out()
        except OSError as exc:
            notes.append(f"Could not write the SDK's sign-out marker in the local license folder "
                         f"({exc.strerror or exc}).")
        if here.release:
            try:
                local_license.remove_licenses()
                license_removed = True
            except OSError as exc:
                notes.append(f"Could not remove this computer's local solver license files "
                             f"({exc.strerror or exc}).")
        try:
            dropped, damaged = _add_pending(record)
            here.record = record
        except OSError as exc:
            here.record_error = exc
        try:
            left = _remove_store(state)
        except OSError as exc:
            here.store_error = exc
    if here.store_error is None:
        echo("Removed the saved sign-in from this computer.")
    else:
        echo(f"Could not remove the saved sign-in at {session_path()} "
             f"({here.store_error.strerror or here.store_error}).")
    if license_removed:
        echo("Removed this computer's local solver license.")
    if here.record_error is not None:
        echo(f"Could not keep what finishing the sign-out needs "
             f"({here.record_error.strerror or here.record_error}).")
    elif state.storage == "keyring" and record.storage == "file":
        echo(f"The system keyring refused the two tokens kept for finishing the sign-out, so they are "
             f"in {_pending_path()}, readable only by you.")
    for note in notes:
        echo(note)
    if left:
        echo(f"Could not remove {len(left)} secrets of the ended sign-in from the system keyring (entries "
             f"under \"{KEYRING_SERVICE}\"); nothing reads them any more, and they stop working once the "
             "service confirms the sign-out.")
    if damaged:
        echo("A damaged record of an earlier unfinished sign-out was replaced; that sign-in may stay "
             "valid on its service until it expires.")
    for old in dropped:
        echo(f"Dropped the oldest unfinished sign-out to keep at most {_PENDING_LIMIT}: {_pending_text(old)}.")
    # Only when the marker, the license and the saved sign-in all went may a
    # press say this computer is already signed out.
    here.signed_out_here = here.ok and not notes and here.store_error is None
    # A store the folder refused is tried again after the service steps,
    # which decide whether that failure stands.
    here.ok = here.ok and not notes and not left and here.record_error is None
    return here


def _logout_locked(state: SignIn, echo) -> bool:
    policy = _Interrupts(first_press=_STOPPING, held=_SIGNING_OUT_HERE)
    stopped = False
    with policy:
        here = _end_here(state, echo)
        policy.held = None
        if not here.signed_out_here:
            policy.first_press = _STOPPING_SERVICE
        if not policy.presses:
            try:
                _logout_on_service(state, here, policy, echo)
            except KeyboardInterrupt:
                stopped = True
        stopped = stopped or policy.presses > 0  # a press during the last request too
    if here.release and not here.slot_said:
        if here.freed:
            echo("Freed this computer's local solver installation on the service.")
        else:
            echo(f"The sign-out stopped before the service confirmed that this computer's local solver "
                 f"installation was freed. {_SLOT_MAYBE_HELD}")
            here.ok = False
    if here.store_error is not None:
        # The folder refused: try once more, now that the service answered.
        try:
            _remove_store(state)
            here.store_error = None
            echo("Removed the saved sign-in from this computer.")
        except OSError:
            here.ok = False
            echo("The saved sign-in no longer works: the sign-in ended on the service." if here.ended else
                 "It still holds the sign-in: run `photonhub logout` again once the folder is writable.")
    if here.ended and here.record is not None:
        try:
            _forget_pending(here.record)
        except (OSError, SignInError) as exc:
            here.ok = False
            echo(f"Could not remove the record of the finished sign-out at {_pending_path()} "
                 f"({_why(exc)}); it is no longer needed.")
    elif not here.ended:
        here.ok = False
        if here.record is not None and here.store_error is None:
            echo("Signed out on this computer. Run `photonhub logout` again when the service is reachable "
                 "to finish the sign-out there, or `photonhub logout --local` to forget it.")
        elif here.store_error is None:
            unkept = _PendingSignOut(state.service, state.email, state.refresh_expires_at)
            echo(f"Signed out on this computer, but nothing is left to finish the sign-out with: "
                 f"{_pending_text(unkept)}.")
    with contextlib.suppress(OSError):
        _attempts_path().unlink(missing_ok=True)
    if stopped:
        raise SignInCancelled("Stopped. The sign-in has ended on the service; the lines above say what "
                              "was done." if here.ended else "Stopped before every step of the sign-out "
                              "was finished; the lines above say what was done.")
    if here.ended:
        # Earlier unfinished sign-outs, now that the service answers.
        here.ok = _finish_pending_locked(echo, skip=here.record.id if here.record else "",
                                         after_logout=True, own_ended=True) and here.ok
    return here.ok


def _logout_on_service(state: SignIn, here: _Logout, policy: _Interrupts, echo) -> None:
    """The steps on the service, from memory: free the installation, renew to
    revoke both credentials, sign out. A first Ctrl-C stops once the request
    in flight is answered, a second at once."""

    def ask(request):
        policy.begin_wait()
        try:
            return request()
        finally:
            policy.waiting = False

    def go_on() -> None:
        if policy.presses:
            raise KeyboardInterrupt

    def free(token: str) -> None:
        try:
            ask(lambda: local_license.release_installation(state.service, token))
        except (OSError, local_license.LicenseError) as exc:
            here.reason = str(exc)
            return
        here.freed = True
        if here.record is not None:
            here.record.slot_held = False
            _update_pending(here.record)

    if here.release and state.secrets.get("local_credential"):
        free(state.secrets["local_credential"])
        go_on()
    access = None
    try:
        # A token set aside as spent may be presented a third time here: that
        # either ends the sign-in, which logout wants, or renews it so the
        # sign-out can go on. The renewed pair goes into the record only.
        grant = _rotate(state.service, state.secrets.get("refresh_token", ""), record="best-effort",
                        policy=policy, mode="logout")
        access = grant.access_token
        if here.record is not None:
            here.record.secrets.update(refresh_token=grant.refresh_token, access_token=access)
            here.record.refresh_expires_at = grant.refresh_expires_at
            _update_pending(here.record)
    except SignInEnded:
        here.ended = True
    except ServiceError as exc:
        here.ok = False
        if exc.code in ("network", "unreachable"):
            echo(f"Could not reach the PhotonHub service to renew the sign-in: {exc}")
        else:
            echo(f"The PhotonHub service did not renew the sign-in: {exc}")
    except SignInError as exc:
        here.ok = False
        echo(f"Could not renew the sign-in to end it: {exc}")
    go_on()
    # The last access token a refresh brought: the service accepts it for a
    # sign-out even when it expired or a grace ended it.
    saved_access = None if (access or here.ended) else state.secrets.get("access_token")
    if here.release:
        if not here.freed and access:
            free(access)
        here.slot_said = True
        if here.freed:
            echo("Freed this computer's local solver installation on the service.")
        else:
            here.ok = False
            echo(f"Could not free this computer's local solver installation on the service "
                 f"({here.reason}). {_SLOT_HELD}")
        go_on()
    revoked = {"local_credential": False, "cloud_key": False}
    errors: dict = {}
    signed_out = False
    if access:  # a fresh one: revoke each credential first
        for attribute, path in (
                ("local_credential", state.local_credential
                 and f"/v1/local-licenses/credentials/{state.local_credential['key_id']}"),
                ("cloud_key", state.cloud_key and f"/v1/keys/{state.cloud_key['id']}")):
            if not path:
                continue
            problem = ask(lambda path=path: _revoke(state.service, access, path,
                                                    timeout=_LOGOUT_STEP_TIMEOUT_S))
            if problem is None:
                revoked[attribute] = True
            else:
                errors[attribute] = problem
            go_on()
    if access or saved_access:
        try:
            ask(lambda: _call(state.service, "DELETE", "/v1/auth/session", bearer=access or saved_access,
                              ok=(200, 204), timeout=_LOGOUT_STEP_TIMEOUT_S))
            signed_out = here.ended = True
        except ServiceError as exc:
            if exc.status == 401 and access:
                here.ended = True  # a fresh access token refused: the sign-in has ended
            else:
                # A saved token may have been purged: a refusal proves nothing.
                errors["session"] = exc
    for attribute, label in (("local_credential", "local solver credential"), ("cloud_key", "cloud key")):
        if getattr(state, attribute) is None:
            continue
        problem = errors.get(attribute)
        if revoked[attribute]:
            echo(f"Revoked the {label}.")
        elif here.ended and problem is not None:
            echo(f"The service did not revoke the {label} ({problem}); it ended with the sign-in.")
        elif here.ended:
            echo(f"The {label} ended with the sign-in.")  # both are bound to it
        else:
            here.ok = False
            echo(f"Could not revoke the {label} ({problem or 'the service could not be asked'}).")
    if signed_out:
        echo(f"Signed out of {state.service} ({state.email}).")
    elif here.ended:
        echo("The sign-in had already ended on the service.")
    else:
        here.ok = False
        reason = errors.get("session") or "no request reached it"
        expires = here.record.refresh_expires_at if here.record is not None else state.refresh_expires_at
        echo(f"Could not sign out on the service ({reason}). The sign-in stays valid there "
             f"until {display_time(expires)}.")


# --- photonhub whoami --------------------------------------------------------

def _license_line() -> str:
    from .runners import phsolver as runner
    try:
        solver = runner.find_solver()
    except Exception as exc:
        return f"Local solver license: unknown ({exc})."
    if solver is None:
        return "Local solver license: no local solver is installed."
    try:
        result = local_license.status(solver)
    except local_license.LicenseNotRequired:
        return "Local solver license: not needed by the installed solver."
    except local_license.LicenseError as exc:
        return f"Local solver license: none usable. {exc}"
    return (f"Local solver license: valid until {display_time(result['expires_at'])} "
            f"for installation {result['installation_id']}.")


def whoami(*, echo: Callable[[str], None] = print) -> bool:
    """Print the saved sign-in and this computer's license, offline, without
    starting a run or creating anything. Returns whether the SDK is signed
    in."""
    state = load(secrets=False)
    pending = _pending_lines(signed_in=state is not None)
    if state is None:
        for line in pending or ["Not signed in. Run `photonhub login` to sign in."]:
            echo(line)
        return False
    echo(f"Signed in to {state.service} as {state.email} (account {state.account['account_id']}).")
    echo(f"Sign-in valid until {display_time(state.refresh_expires_at)}; it extends while you use it.")
    echo(_local_cpu_line(state, local_license.saved_entitlement(
        state.service, account_id=state.account["account_id"])))
    echo("Cloud GPU: " + ("allowed." if state.entitlements["cloud_gpu"] else "not enabled for this account."))
    if state.account["education_verified"]:
        echo("Education status: verified.")
    if state.cloud_key:
        echo(f"Cloud key: saved, valid until {display_time(state.cloud_key['expires_at'])}.")
    echo(_license_line())
    echo("Saved in: " + ("the system keyring." if state.storage == "keyring" else f"{session_path()}."))
    for line in pending:
        echo(line)  # earlier sign-outs, still unconfirmed on the service
    return True
