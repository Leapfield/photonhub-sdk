"""Configuration for the cloud client (``ph.cloud``).

``configure(api_key=..., url=...)`` sets the active config; values fall back to
``$PHOTONHUB_API_KEY`` / ``$PHOTONHUB_URL``, mirroring ``find_solver``'s
explicit→environment precedence, and then to the sign-in saved by
``photonhub login``, whose service and key are used together. Environment
variables always win, so CI keeps its scoped key. A key from the sign-in is
minted again through a refresh when it expires or the service answers 401.
A missing required value is an error, not a silent default. ``CloudError``
is raised for config/transport/auth/result-transfer problems, distinct from
``SolverRunError``, which is reserved for a simulation actually failing, so
the two are never confused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import math
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from .._env import env
from ..bundle import (
    DEFAULT_MAX_COMPRESSED_BYTES,
    DEFAULT_MAX_EXPANDED_BYTES,
    DEFAULT_MAX_MEMBERS,
)

#: Conventional local dev-server endpoint. Never applied implicitly:
#: ``configure()`` requires an explicit ``url=`` / ``$PHOTONHUB_URL``, so a
#: half-configured client (key but no URL) fails with an actionable message
#: instead of dialing localhost and dying with a raw connection error.
DEFAULT_URL = "http://localhost:8000"

#: The PhotonHub service origin: the default of ``photonhub login`` and
#: ``photonhub license``, and the API address shown with a key created on the
#: Account page. ``configure()`` still never applies it to a bare API key.
PRODUCTION_URL = "https://photonhub-beta-staging.web.app"


class CloudError(RuntimeError):
    """A cloud client/transport/auth/result-transfer error, NOT a simulation
    failure (that is ``SolverRunError``). Accepted jobs expose ``job_id`` for
    safe resume without a duplicate paid submission."""

    def __init__(self, message: str, *, status_code: Optional[int] = None,
                 body=None, job_id: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        # Once a submission is accepted, transport/result failures remain
        # recoverable: callers can resume this exact server-side job instead
        # of risking a duplicate paid submission.
        self.job_id = job_id


#: The poll cap when ``poll_backoff_max_s`` is left at None (and the interval
#: is not longer).
DEFAULT_POLL_BACKOFF_MAX_S = 5.0


@dataclass
class CloudConfig:
    url: str
    #: Kept out of the generated repr: a bare ``get_config()`` in a notebook
    #: cell would otherwise write the live key into committed output.
    api_key: str = field(repr=False)
    cache_dir: Path
    #: A wait polls the job every ``poll_interval_s``, growing x1.5 per poll
    #: up to ``poll_backoff_max_s``, so a finished job is noticed within about
    #: that cap. Left at None the cap is 5 s, or the interval when that is
    #: longer, so a longer interval alone needs no cap of its own.
    poll_interval_s: float = 2.0
    poll_backoff_max_s: float | None = None
    request_timeout_s: float = 30.0
    allow_insecure_http: bool = False
    max_bundle_download_bytes: int = DEFAULT_MAX_COMPRESSED_BYTES
    max_bundle_extract_bytes: int = DEFAULT_MAX_EXPANDED_BYTES
    max_bundle_members: int = DEFAULT_MAX_MEMBERS

    def __post_init__(self) -> None:
        if (not isinstance(self.api_key, str) or not self.api_key
                or any(ch.isspace() for ch in self.api_key)):
            raise CloudError("api_key must be a non-empty token without whitespace")
        self.url = _validate_url(self.url, self.allow_insecure_http)
        self.cache_dir = Path(self.cache_dir)
        self.poll_interval_s = _finite_seconds(
            self.poll_interval_s, "poll_interval_s", allow_zero=True)
        if self.poll_backoff_max_s is None:
            self.poll_backoff_max_s = max(DEFAULT_POLL_BACKOFF_MAX_S,
                                          self.poll_interval_s)
        self.poll_backoff_max_s = _finite_seconds(
            self.poll_backoff_max_s, "poll_backoff_max_s", allow_zero=True)
        self.request_timeout_s = _finite_seconds(
            self.request_timeout_s, "request_timeout_s", allow_zero=False)
        if self.poll_backoff_max_s < self.poll_interval_s:
            raise ValueError(
                "poll_backoff_max_s must be >= poll_interval_s")
        self.max_bundle_download_bytes = _positive_int(
            self.max_bundle_download_bytes, "max_bundle_download_bytes")
        self.max_bundle_extract_bytes = _positive_int(
            self.max_bundle_extract_bytes, "max_bundle_extract_bytes")
        self.max_bundle_members = _positive_int(
            self.max_bundle_members, "max_bundle_members")


_CONFIG: Optional[CloudConfig] = None
_NOTEBOOK_WORKER_MODE = False
_PRIVATE_DELIVERY_MODE = False


def set_private_delivery_mode() -> None:
    """Require explicit configuration after the desktop launch pipe is used."""
    global _PRIVATE_DELIVERY_MODE
    _PRIVATE_DELIVERY_MODE = True


def set_notebook_worker_mode() -> None:
    """Give keyless Workbench cells a useful cloud setup error."""
    global _NOTEBOOK_WORKER_MODE
    _NOTEBOOK_WORKER_MODE = True
    reset()


def _finite_seconds(value, label: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite " +
                         ("non-negative" if allow_zero else "positive") +
                         " number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite " +
                         ("non-negative" if allow_zero else "positive") +
                         " number") from exc
    if not math.isfinite(number) or (number < 0 if allow_zero else number <= 0):
        raise ValueError(f"{label} must be a finite " +
                         ("non-negative" if allow_zero else "positive") +
                         " number")
    return number


def _validate_url(url, allow_insecure_http) -> str:
    """Check a service URL and return it with any trailing slash removed."""
    if not isinstance(url, str) or not url:
        raise ValueError("url must be a non-empty http(s) URL")
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        # Accessing .port performs urllib's numeric/range validation.
        parsed.port
    except ValueError as exc:
        raise ValueError("url has an invalid host or port") from exc
    if (parsed.scheme not in ("http", "https") or not parsed.netloc
            or hostname is None or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment
            or any(ch.isspace() for ch in url)):
        raise ValueError(
            "url must be an http(s) service URL without credentials, "
            "query, fragment, or whitespace")
    if not isinstance(allow_insecure_http, bool):
        raise ValueError("allow_insecure_http must be a boolean")
    if (parsed.scheme == "http" and not allow_insecure_http
            and not _is_loopback_host(hostname)):
        raise ValueError(
            "non-loopback cloud URLs require HTTPS; pass "
            "allow_insecure_http=True only for an explicitly trusted "
            "development network")
    return url.rstrip("/")


def _is_loopback_host(hostname: str) -> bool:
    host = hostname.lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _positive_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _default_cache_dir() -> Path:
    val = env("CACHE_DIR")
    if val:
        return Path(val)
    return Path.home() / ".cache" / "photonhub" / "jobs"


def configure(api_key: Optional[str] = None, url: Optional[str] = None, *,
              cache_dir=None, poll_interval_s: float = 2.0,
              poll_backoff_max_s: float | None = None,
              request_timeout_s: float = 30.0,
              allow_insecure_http: bool = False,
              max_bundle_download_bytes: int = DEFAULT_MAX_COMPRESSED_BYTES,
              max_bundle_extract_bytes: int = DEFAULT_MAX_EXPANDED_BYTES,
              max_bundle_members: int = DEFAULT_MAX_MEMBERS) -> CloudConfig:
    """Set the active cloud configuration. Returns it for inspection.

    With no ``api_key`` and no ``$PHOTONHUB_API_KEY``, the sign-in saved by
    ``photonhub login`` supplies both the key and the service URL. Its key is
    never sent to another service: a different ``url`` or
    ``$PHOTONHUB_URL`` is an error."""
    global _CONFIG
    key = api_key
    signin_service = None
    if key is None and not (_NOTEBOOK_WORKER_MODE or _PRIVATE_DELIVERY_MODE):
        key = env("API_KEY")
        if not key:
            found = _signin_credentials(url if url is not None else env("URL"))
            if found is not None:
                signin_service, key = found
    if not key:
        if _NOTEBOOK_WORKER_MODE:
            raise CloudError(
                "Workbench notebook cells have no cloud key. Use the Run dialog "
                "for Workbench cloud runs, or configure photonhub.cloud with a "
                "key supplied explicitly in this cell.")
        if _PRIVATE_DELIVERY_MODE:
            raise CloudError("Workbench cloud configuration was not delivered; sign in again")
        raise CloudError(
            "no API key: run `photonhub login`, or pass api_key= or set "
            "$PHOTONHUB_API_KEY with a key from the Account page")
    base = url
    if base is None and signin_service is not None:
        base = signin_service
    if base is None:
        # An explicitly passed (even invalid) url= falls through to
        # CloudConfig's ValueError; only a genuinely *absent* URL raises here.
        base = None if (_NOTEBOOK_WORKER_MODE or _PRIVATE_DELIVERY_MODE) else env("URL")
        if not base:
            instruction = "pass url=" if (_NOTEBOOK_WORKER_MODE or _PRIVATE_DELIVERY_MODE) else "pass url= or set $PHOTONHUB_URL"
            raise CloudError(
                f"no service URL: {instruction}. During the "
                "beta the endpoint is issued by the operator together with "
                "your API key (see https://leapfield.ai/docs/guides/cloud/). For a "
                "local development "
                f"server, pass url={DEFAULT_URL!r} explicitly.")
        try:
            _validate_url(base, allow_insecure_http)
        except ValueError as exc:
            raise CloudError(
                f"$PHOTONHUB_URL is not a usable service URL ({base!r}): {exc}. "
                "Expected a bare https:// origin, e.g. "
                "'https://api.example.com'.") from exc
    cache = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    _CONFIG = CloudConfig(
        url=base, api_key=key, cache_dir=cache,
        poll_interval_s=poll_interval_s, poll_backoff_max_s=poll_backoff_max_s,
        request_timeout_s=request_timeout_s,
        allow_insecure_http=allow_insecure_http,
        max_bundle_download_bytes=max_bundle_download_bytes,
        max_bundle_extract_bytes=max_bundle_extract_bytes,
        max_bundle_members=max_bundle_members,
    )
    if signin_service is not None:
        # The transport mints a new key through the sign-in after a 401.
        _CONFIG._signin_service = signin_service
    return _CONFIG


def _signin_credentials(expected_url: Optional[str]):
    """``(service, key)`` from the saved sign-in, or None without one. With
    no saved sign-in nothing is created or locked, so a read-only home still
    gets the "no API key" error."""
    from .. import _signin

    try:
        return _signin.cloud_credentials(expected_service=expected_url or None)
    except _signin.SignInError as exc:
        raise CloudError(str(exc)) from exc
    except OSError as exc:
        raise CloudError(f"The saved PhotonHub sign-in could not be used ({exc}).") from exc


def _signed_in() -> bool:
    from .. import _signin

    return _signin._store_exists()


def get_config() -> CloudConfig:
    """The active config, building one on first use from the environment or,
    without ``$PHOTONHUB_API_KEY``, from the ``photonhub login`` sign-in."""
    if _CONFIG is not None:
        return _CONFIG
    if _NOTEBOOK_WORKER_MODE:
        raise CloudError(
            "Workbench notebook cells have no cloud key. Use the Run dialog "
            "for Workbench cloud runs, or configure photonhub.cloud with a "
            "key supplied explicitly in this cell.")
    if _PRIVATE_DELIVERY_MODE:
        raise CloudError("Workbench cloud configuration was not delivered; sign in again")
    if env("API_KEY") or _signed_in():
        return configure()
    raise CloudError(
        "photonhub.cloud is not configured; run `photonhub login`, call "
        "ph.cloud.configure(api_key=..., url=...) or set "
        "$PHOTONHUB_API_KEY + $PHOTONHUB_URL")


def reset() -> None:
    """Clear the active config (mainly for tests)."""
    global _CONFIG, _PRIVATE_DELIVERY_MODE
    _CONFIG = None
    _PRIVATE_DELIVERY_MODE = False
