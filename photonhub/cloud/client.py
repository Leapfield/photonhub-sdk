"""Minimal HTTP client over ``urllib`` (stdlib transport; certifi only as a
CA-bundle fallback for root-less interpreters).

Bearer-authenticated JSON requests with capped-backoff retry on 5xx/network
errors (idempotent GETs). 4xx errors raise immediately as ``CloudError`` carrying
the parsed ``detail`` in ``body`` and the service's reason, bounded to one
line, in the message. ``urllib`` transparently follows the 302 that the result
endpoint returns in prod (to a signed object-store URL).
"""

from __future__ import annotations

import html
import json
import io
import http.client
from pathlib import Path
import re
import ssl
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from . import _spend_lock
from ._ids import validate_job_id
from .config import CloudConfig, CloudError

_RETRIES = 3
_DOWNLOAD_CHUNK = 1024 * 1024
_MAX_ERROR_BODY_BYTES = 1024 * 1024
_MAX_JSON_BODY_BYTES = 16 * 1024 * 1024


class _NoHttpsDowngrade(urllib.request.HTTPRedirectHandler):
    """Allow signed-result redirects without permitting HTTPS downgrade."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        source_scheme = urllib.parse.urlsplit(req.full_url).scheme.lower()
        target_scheme = urllib.parse.urlsplit(newurl).scheme.lower()
        if target_scheme not in ("http", "https") or (
                source_scheme == "https" and target_scheme != "https"):
            raise urllib.error.HTTPError(
                newurl, code, "unsafe redirect target", headers, fp)
        return super().redirect_request(
            req, fp, code, msg, headers, newurl)


def _https_context() -> ssl.SSLContext:
    """Default-verification TLS context, falling back to certifi's CA bundle
    only when the interpreter's default context trusts no CAs at all (e.g. a
    python.org macOS build whose "Install Certificates" step never ran, where
    every HTTPS request would fail with CERTIFICATE_VERIFY_FAILED).
    Verification is never relaxed: without certifi a CA-less context still
    fails loudly."""
    ctx = ssl.create_default_context()
    if ctx.cert_store_stats().get("x509_ca", 0) == 0:
        try:
            import certifi
        except ImportError:
            return ctx
        ctx.load_verify_locations(cafile=certifi.where())
    return ctx


_HTTPS_OPENER = urllib.request.build_opener(
    urllib.request.HTTPSHandler(context=_https_context()), _NoHttpsDowngrade())


def _parse_detail(body: str) -> Any:
    try:
        obj = json.loads(body)
        return obj.get("detail", obj) if isinstance(obj, dict) else obj
    except Exception:
        return body


#: Characters of the service's reason kept in a ``CloudError`` message. The
#: whole reason stays in ``CloudError.body``.
_REASON_CHARS = 300
#: Characters of a reason, after whitespace is collapsed, that the redaction
#: patterns see. An error body may be up to 1 MiB and only its start can
#: reach the message, so a fixed window bounds the formatting time, which
#: runs while a batch holds its spend lock.
_REASON_WINDOW = 4096

# What a refusal could echo that must not reach a message, a log or a
# notebook output: an API key, a bearer token, a signed token (a quote, an
# identity token), the query string of a signed URL, also JSON-escaped as
# ``https:\/\/``, and a bare signature parameter. Every pattern is linear in
# its input. A URL scheme starts only where a run of scheme characters
# starts, so a run such as ``a.a.a...`` is scanned once, not once from each
# character, and a URL's path ends at the next ``://``, so ``a://a://...``
# is too. Not covered: a key glued to a preceding word character, a
# fragment before the query (its signature parameter is still caught), and
# a schemeless signed URL beyond its signature parameter.
_SECRET_PATTERNS = (
    (re.compile(r"\bph_(?:live|test)_[A-Za-z0-9_\-]+"), "<redacted key>"),
    # A credential after "Bearer", not a word: "expected Bearer
    # authentication" is a reason the service sends and must stay readable.
    (re.compile(r"(?i)\bbearer\s+(?=[^\s]*\d)[A-Za-z0-9._~+/=\-]{16,}"),
     "Bearer <redacted>"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{6,}(?:\.[A-Za-z0-9_\-]+)*"),
     "<redacted token>"),
    (re.compile(r"((?<![A-Za-z0-9+.\-])[A-Za-z0-9+.\-]+:(?://|\\/\\/)"
                r"(?:[^\s?#\"'<>:]|:(?!//|\\/\\/))*+)\?[^\s\"'<>]*"),
     r"\1?<redacted>"),
    (re.compile(r"(?i)\b((?:x-goog-|x-amz-)?signature)=[^\s&\"'<>]+"),
     r"\1=<redacted>"),
)
_HTML_TAG = re.compile(r"<[^<>]{1,200}>")
_HTML_DOCUMENT = re.compile(r"(?is)^\s*(?:<!doctype|<html|<head|<body)")
# Style and script content is not text. An unclosed block runs to the end,
# so each character is scanned once.
_HTML_RAW_TEXT = re.compile(
    r"(?is)<(style|script)\b[^<>]{0,500}>.*?(?:</\1\s*>|\Z)")
# An object store's XML error: <Error><Code>...</Code><Message>...</Message>.
_XML_DOCUMENT = re.compile(r"^\s*(?:<\?xml\b|<Error>)")
_XML_FIELDS = (re.compile(r"<Code>([^<]*)</Code>"),
               re.compile(r"<Message>([^<]*)</Message>"))
# A terminal control sequence (CSI): colours, cursor moves, screen clears.
_ANSI_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
# Control and format characters (bidirectional overrides, zero-width
# characters) that could restyle a terminal or reorder the visible text.
_INVISIBLE = frozenset(("Cc", "Cf"))


def _strip_invisible(text: str) -> str:
    """``text`` without terminal control sequences and ``_INVISIBLE``
    characters, for the secret patterns to run on.

    The patterns run on ``text`` first, to find each secret that starts
    right after such a character or sequence: there it becomes a space, so
    the secret does not join the word before it, where no pattern anchored
    at a word start would find it (``x<ZWSP>ph_live_...`` would read
    ``xph_live_...``). Anywhere else, inside a secret too, it is removed,
    and the patterns that run afterwards see the secret whole."""
    text = _ANSI_CSI.sub("\x1b", text)   # one control character each
    seams = set()
    for pattern, _ in _SECRET_PATTERNS:
        for match in pattern.finditer(text):
            start = match.start()
            if start and unicodedata.category(text[start - 1]) in _INVISIBLE:
                seams.add(start - 1)
    kept = []
    for index, ch in enumerate(text):
        if unicodedata.category(ch) not in _INVISIBLE:
            kept.append(ch)
        elif index in seams:
            kept.append(" ")
    return "".join(kept)


def _micros_usd(value) -> Optional[str]:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return f"${value / 1_000_000:.6f}"


def _int_field(detail: dict, key: str) -> Optional[int]:
    value = detail.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _structured_reason(detail: dict) -> str:
    """A sentence for a structured refusal the service is known to send, else
    its message, else its error code and scalar fields. The nested shape
    ``{"error": {"code": ..., "message": ...}}`` reads as the flat one."""
    code = detail.get("error")
    if isinstance(code, dict):
        detail = {key: value for key, value in code.items() if key != "code"}
        code = detail["error"] = code.get("code")
    if code == "managed_gpu_concurrency_limit":
        active = _int_field(detail, "active_jobs")
        limit = _int_field(detail, "limit")
        if limit is not None and active is not None:
            if limit == 1:
                return ("one managed GPU job per account can be active "
                        f"({active} of 1); wait for it to finish")
            return (f"{limit} managed GPU jobs per account can be active "
                    f"({active} of {limit}); wait for one to finish")
        return ("the account already has the most managed GPU jobs it can "
                "run at once; wait for one to finish")
    if code == "insufficient_funds":
        available = _micros_usd(detail.get("available_micros"))
        required = _micros_usd(detail.get("required_micros"))
        amounts = (f" ({available} available, {required} required)"
                   if available and required else "")
        return f"the account balance does not cover this job{amounts}"
    if code == "quote_already_used":
        job_id = detail.get("job_id")
        used_by = f" by job {job_id}" if isinstance(job_id, str) and job_id else ""
        return (f"this quote was already used{used_by}; request a new quote "
                "before submitting again")
    if code == "managed_gpu_admission_quiesced":
        return ("the service is not admitting new managed GPU jobs at the "
                "moment; try again later")
    if code == "managed_gpu_resource_limit_exceeded":
        resource = (str(detail.get("resource") or "resource use")
                    .removesuffix("_bytes").replace("_", " "))
        estimated = _int_field(detail, "estimated_bytes")
        limit = _int_field(detail, "limit_bytes")
        sizes = (f" ({estimated / 1e9:.3g} GB estimated, limit "
                 f"{limit / 1e9:.3g} GB)"
                 if estimated is not None and limit is not None else "")
        return (f"the simulation's estimated {resource} is above the managed "
                f"GPU limit{sizes}")
    for key in ("message", "reason", "detail"):
        if isinstance(detail.get(key), str) and detail[key].strip():
            return detail[key]
    fields = ", ".join(
        f"{key}={value}" for key, value in detail.items()
        if key != "error" and (value is None or isinstance(
            value, (str, int, float, bool))))
    if isinstance(code, str) and code:
        return f"{code} ({fields})" if fields else code
    return json.dumps(detail, separators=(",", ":"), default=str)


def _validation_reason(items: list) -> str:
    """FastAPI's request-validation ``detail``: a list of ``{loc, msg}``."""
    parts = []
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("msg"), str):
            loc = item.get("loc")
            where = (".".join(str(p) for p in loc if p != "body")
                     if isinstance(loc, (list, tuple)) else "")
            parts.append(f"{where}: {item['msg']}" if where else item["msg"])
        else:
            parts.append(json.dumps(item, separators=(",", ":"), default=str))
    return "; ".join(parts)


def _markup_text(text: str) -> str:
    """The readable part of an error page: an object store's XML error as
    ``Code: Message``, an HTML page as its text without style and script.
    Any other text is returned as it is."""
    if _XML_DOCUMENT.match(text):
        code, message = (
            (found.group(1).strip() if (found := field.search(text)) else "")
            for field in _XML_FIELDS)
        if code or message:
            return html.unescape(
                f"{code}: {message}" if code and message else code or message)
        return html.unescape(_HTML_TAG.sub(" ", text))
    if _HTML_DOCUMENT.match(text):
        return html.unescape(_HTML_TAG.sub(" ", _HTML_RAW_TEXT.sub(" ", text)))
    return text


def service_reason(detail: Any, *, secret: Optional[str] = None) -> str:
    """The service's reason for a refusal as one bounded line for a message.

    ``detail`` is what ``CloudError.body`` holds: a string, a structured
    object or a validation list. A known structured refusal reads as a
    sentence and a nested ``{"error": {"code", "message"}}`` object as its
    message; an XML error as its code and message, and an HTML error page
    as its text without style and script. Whitespace is collapsed and only
    the first ``_REASON_WINDOW`` characters are formatted further. Control
    and format characters (terminal escapes, bidirectional overrides) are
    removed; one right before a secret becomes a space, so the secret stays
    a word of its own. Keys, bearer and signed tokens, signed-URL query
    strings, signature parameters and ``secret`` itself are redacted, and
    the line is cut at ``_REASON_CHARS`` characters. The time taken is
    linear in the size of ``detail``. Empty when there is nothing to say."""
    if detail is None:
        return ""
    if isinstance(detail, dict):
        text = _structured_reason(detail)
    elif isinstance(detail, list):
        text = _validation_reason(detail)
    else:
        text = _markup_text(str(detail))
    if secret:
        text = text.replace(secret, "<redacted key>")
    text = " ".join(text.split())
    if len(text) > _REASON_WINDOW:
        # A token cut at the window's edge is dropped whole when the text
        # before it fills the message anyway, so no pattern below sees half
        # a secret that a redaction further up could bring into view.
        text = text[:_REASON_WINDOW]
        head, space, _ = text.rpartition(" ")
        if space and len(head) >= _REASON_CHARS:
            text = head
    text = " ".join(_strip_invisible(text).split())
    # Again, now that a format character inside a secret no longer hides it.
    if secret:
        text = text.replace(secret, "<redacted key>")
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    if len(text) > _REASON_CHARS:
        text = text[:_REASON_CHARS - 3].rstrip() + "..."
    return text


def _bearer(req) -> Optional[str]:
    """The key ``req`` carries: what its refusal must not show, also once
    another request sharing the config has replaced the configured key."""
    value = req.get_header("Authorization")
    if isinstance(value, str) and value.startswith("Bearer "):
        return value[len("Bearer "):] or None
    return None


def _refusal_message(method: str, path: str, status: int, detail: Any,
                     secret: Optional[str]) -> str:
    try:
        reason = service_reason(detail, secret=secret)
    except Exception:  # a reason that cannot be read must not hide the error
        reason = ""
    head = f"{method} {path} -> HTTP {status}"
    return f"{head}: {reason}" if reason else head


class HttpClient:
    """HTTP transport for the configured PhotonHub cloud service.

    Requests use the API key and request timeout in ``cfg``. GET requests retry
    server and network errors with bounded backoff unless a caller asks for
    one attempt. POST and DELETE requests are attempted once. HTTP errors
    raise ``CloudError`` with parsed details in ``body`` and the service's
    reason, one bounded line with secrets redacted, in the message.
    Result redirects do not forward the bearer token to the redirected URL.

    While ``PHOTONHUB_SPEND_LOCK`` is set in the environment, whatever its
    value, only requests that cannot start billing are sent: every GET and
    DELETE, and the POSTs for a quote, a new API key and a cancellation. Any
    other request raises ``CloudError`` before it is built."""
    def __init__(self, cfg: CloudConfig):
        self.cfg = cfg

    def _open(self, method: str, path: str, *, body: Optional[dict] = None,
              deadline: Optional[float] = None, retry: bool = True):
        # Every request of this client passes here, so this is where the
        # spend lock holds for a caller that skips ph.cloud's entry points.
        _spend_lock.require_request_unlocked(method, path)
        url = self.cfg.url + path
        # compact separators: a large launch profile is a fifth smaller on the wire
        data = json.dumps(body, separators=(",", ":")).encode() if body is not None else None
        headers = {}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        # The result endpoint redirects to a signed object-store URL. A normal
        # Request header is copied by urllib's redirect handler, which would
        # disclose the API bearer token cross-origin. Unredirected headers are
        # sent to the API origin but deliberately omitted from redirected
        # requests. No local variable holds the key, so a traceback that
        # shows its frames' variables never shows it.
        req.add_unredirected_header(
            "Authorization", f"Bearer {self.cfg.api_key}")
        max_attempts = _RETRIES if method == "GET" and retry else 1
        try:
            return self._send(req, method, path, max_attempts, deadline)
        except CloudError as exc:
            # A key from the photonhub login sign-in is minted again once
            # when the service stops accepting it. A 401 is a refusal before
            # any work, so sending the request again cannot duplicate a job.
            # The refused key is the one this request carried: requests
            # sharing this config may have replaced the configured one.
            if exc.status_code != 401 or not self._reauthorize(_bearer(req)):
                raise
        req.add_unredirected_header(
            "Authorization", f"Bearer {self.cfg.api_key}")
        return self._send(req, method, path, max_attempts, deadline)

    def _reauthorize(self, refused: Optional[str]) -> bool:
        """Configure the sign-in key to retry with after the service refused
        ``refused`` (HTTP 401); False when there is none.

        ``refused`` is the key the request carried, not the configured key:
        when requests sharing this config, or other processes sharing the
        sign-in, are refused together, the sign-in mints one replacement
        under its lock and the others find it there, instead of replacing,
        and revoking, a key that works."""
        service = getattr(self.cfg, "_signin_service", None)
        if not service or not refused:
            return False
        from .. import _signin

        try:
            key = _signin.remint_cloud_key(service, refused)
        except _signin.SignInError as exc:
            raise CloudError(str(exc), status_code=401) from exc
        if not key or key == refused:
            return False
        self.cfg.api_key = key
        return True

    def _send(self, req, method: str, path: str, max_attempts: int,
              deadline: Optional[float]):
        url = req.full_url
        last: Optional[Exception] = None
        for attempt in range(max_attempts):
            request_timeout = self.cfg.request_timeout_s
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("HTTP request deadline expired")
                request_timeout = min(request_timeout, remaining)
            try:
                if urllib.parse.urlsplit(url).scheme == "https":
                    return _HTTPS_OPENER.open(req, timeout=request_timeout)
                return urllib.request.urlopen(req, timeout=request_timeout)
            except urllib.error.HTTPError as e:
                try:
                    try:
                        raw_error = e.read(_MAX_ERROR_BODY_BYTES + 1)
                        if len(raw_error) > _MAX_ERROR_BODY_BYTES:
                            detail = (
                                "response error body exceeded the 1 MiB limit")
                        else:
                            detail = _parse_detail(
                                raw_error.decode(errors="replace"))
                    except (OSError, http.client.HTTPException):
                        detail = "response error body could not be read"
                finally:
                    e.close()
                if 500 <= e.code < 600 and attempt < max_attempts - 1:
                    last = e
                    self._retry_sleep(0.5 * (attempt + 1), deadline)
                    continue
                raise CloudError(
                    _refusal_message(method, path, e.code, detail,
                                     _bearer(req) or self.cfg.api_key),
                    status_code=e.code, body=detail)
            except urllib.error.URLError as e:
                last = e
                if attempt < max_attempts - 1:
                    self._retry_sleep(0.5 * (attempt + 1), deadline)
                    continue
                raise CloudError(f"{method} {path} failed: {e.reason}")
        raise CloudError(f"{method} {path} failed after retries: {last}")

    @staticmethod
    def _retry_sleep(delay: float, deadline: Optional[float]) -> None:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("HTTP request deadline expired")
            delay = min(delay, remaining)
        time.sleep(delay)

    @staticmethod
    def _job_path(job_id: object) -> str:
        safe = validate_job_id(job_id)
        return urllib.parse.quote(safe, safe="")

    def get_json(self, path: str, *, deadline: Optional[float] = None,
                 retry: bool = True) -> dict:
        """GET a service-relative path and decode its JSON response.

        Enforce the JSON body-size limit. Response-body or socket-read timeouts
        can propagate as ``TimeoutError``, even without a deadline. An optional
        monotonic ``deadline`` bounds request opening and retry waits; expiry
        also raises ``TimeoutError``. ``retry=False`` makes one attempt only.
        Other transport, body, or decoding failures raise ``CloudError``."""
        try:
            with self._open("GET", path, deadline=deadline,
                            retry=retry) as response:
                raw = self._read_limited(
                    response, path, _MAX_JSON_BODY_BYTES, method="GET")
        except CloudError:
            raise
        except TimeoutError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            raise CloudError(f"GET {path} failed while reading: {exc}") from exc
        return self._decode_json(raw, f"GET {path}")

    def post_json(self, path: str, body: dict) -> dict:
        """POST a JSON body once to a service-relative path and decode the response.

        Enforce the JSON body-size limit. Transport, body, and decoding failures
        raise ``CloudError``. The request is not retried."""
        try:
            with self._open("POST", path, body=body) as response:
                raw = self._read_limited(
                    response, path, _MAX_JSON_BODY_BYTES, method="POST")
        except CloudError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            raise CloudError(f"POST {path} failed while reading: {exc}") from exc
        return self._decode_json(raw, f"POST {path}")

    def delete(self, path: str) -> int:
        """Send one DELETE request to a service-relative path and return its status.

        HTTP errors raise ``CloudError``. The request is not retried."""
        with self._open("DELETE", path) as r:
            return r.status

    @staticmethod
    def _content_length(response, path: str) -> Optional[int]:
        headers = getattr(response, "headers", None)
        raw = headers.get("Content-Length") if headers is not None else None
        if raw is None:
            return None
        try:
            size = int(raw)
        except (TypeError, ValueError) as exc:
            raise CloudError(
                f"GET {path} returned an invalid Content-Length") from exc
        if size < 0:
            raise CloudError(f"GET {path} returned an invalid Content-Length")
        return size

    @staticmethod
    def _download_limit(value: Optional[int], default: int) -> int:
        limit = default if value is None else value
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("max_bytes must be a positive integer")
        return limit

    def _read_limited(self, response, path: str, limit: int, *,
                      method: str = "GET") -> bytes:
        declared = self._content_length(response, path)
        if declared is not None and declared > limit:
            raise CloudError(
                f"{method} {path} exceeds the {limit}-byte response limit")
        output = io.BytesIO()
        total = 0
        while True:
            chunk = response.read(min(_DOWNLOAD_CHUNK, limit - total + 1))
            if not chunk:
                if declared is not None and total != declared:
                    raise CloudError(
                        f"{method} {path} ended after {total} bytes; "
                        f"Content-Length declared {declared}")
                return output.getvalue()
            total += len(chunk)
            if total > limit:
                raise CloudError(
                    f"{method} {path} exceeds the {limit}-byte response limit")
            output.write(chunk)

    @staticmethod
    def _decode_json(raw: bytes, operation: str) -> dict:
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise CloudError(f"{operation} returned invalid JSON") from exc
        if not isinstance(value, dict):
            raise CloudError(f"{operation} returned a non-object JSON response")
        return value

    def get_bytes(self, path: str, *, max_bytes: Optional[int] = None) -> bytes:
        """Read a response with a hard byte ceiling.

        This compatibility helper remains useful for small endpoints and test
        transports. Large result bundles use :meth:`get_to_file` so they are
        never duplicated in memory.
        """
        limit = self._download_limit(
            max_bytes, self.cfg.max_bundle_download_bytes)
        try:
            with self._open("GET", path) as response:
                return self._read_limited(response, path, limit)
        except CloudError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            raise CloudError(f"GET {path} failed while reading: {exc}") from exc

    def get_to_file(self, path: str, dest, *,
                    max_bytes: Optional[int] = None) -> int:
        """Stream one GET response into ``dest`` with a hard byte ceiling.

        Overwrite an existing destination. A rejected, truncated, or failed
        transfer removes ``dest``, even if it existed before the call or the
        request failed before opening it. Use a new temporary destination to
        retain a previous result. The parent directory must exist.
        Returns the number of bytes written.
        """
        limit = self._download_limit(
            max_bytes, self.cfg.max_bundle_download_bytes)
        dest = Path(dest)
        try:
            with self._open("GET", path) as response:
                declared = self._content_length(response, path)
                if declared is not None and declared > limit:
                    raise CloudError(
                        f"GET {path} exceeds the {limit}-byte download limit")
                total = 0
                with dest.open("wb") as output:
                    while True:
                        chunk = response.read(
                            min(_DOWNLOAD_CHUNK, limit - total + 1))
                        if not chunk:
                            if declared is not None and total != declared:
                                raise CloudError(
                                    f"GET {path} ended after {total} bytes; "
                                    f"Content-Length declared {declared}")
                            return total
                        total += len(chunk)
                        if total > limit:
                            raise CloudError(
                                f"GET {path} exceeds the {limit}-byte "
                                "download limit")
                        output.write(chunk)
        except (OSError, http.client.HTTPException) as exc:
            try:
                dest.unlink()
            except FileNotFoundError:
                pass
            raise CloudError(f"GET {path} failed while reading: {exc}") from exc
        except BaseException:
            try:
                dest.unlink()
            except FileNotFoundError:
                pass
            raise

    # --- typed endpoint helpers -------------------------------------------

    def whoami(self) -> dict:
        """Fetch the identity associated with the configured API key.

        Response-body or socket-read timeouts can propagate as ``TimeoutError``.
        Other transport and service errors raise ``CloudError``."""
        return self.get_json("/v1/auth/whoami")

    def account(self) -> dict:
        """Fetch the service account balance and usage response without normalization."""
        return self.get_json("/v1/account")

    def estimate(self, spec: dict, *, device=None, solver=None) -> dict:
        """Request a quote for a solver document and optional device and solver.

        Return the raw service response. This transport method does not compare
        grids, enforce a spend limit, or submit a job."""
        body = {"spec": spec}
        if device is not None:
            body["device"] = device
        if solver is not None:
            body["solver"] = solver
        return self.post_json("/v1/estimate", body)

    def create_api_key(self, name: str = "default") -> dict:
        """Request a new API key with ``name`` and return the service response.

        Treat the returned plaintext token as a secret."""
        return self.post_json("/v1/keys", {"name": name})

    def list_gpus(self, *, deadline: Optional[float] = None,
                  retry: bool = True) -> list:
        """Return the service's GPU list, or an empty list when its key is absent.

        ``deadline`` and ``retry`` are as in :meth:`get_json`."""
        return self.get_json(
            "/v1/gpus", deadline=deadline, retry=retry).get("gpus", [])

    def list_jobs(self) -> list[dict]:
        """Fetch recent job records from the service.

        Raise ``CloudError`` if the response does not contain a list of dicts.
        Ordering and retention depend on the service."""
        payload = self.get_json("/v1/jobs")
        jobs = payload.get("jobs")
        if (not isinstance(jobs, list)
                or any(not isinstance(record, dict) for record in jobs)):
            raise CloudError("GET /v1/jobs returned an invalid 'jobs' list")
        return jobs

    def submit_job(self, spec: dict, *, name=None, device=None,
                   solver=None, quote_id=None) -> dict:
        """Submit a solver document with the supplied optional job metadata.

        Return the service response. This low-level method does not perform
        preflight or enforce a spend limit. Use ``ph.cloud.submit`` for the
        checked submission path. While ``PHOTONHUB_SPEND_LOCK`` is set it
        raises ``CloudError`` and sends nothing."""
        _spend_lock.require_spend_unlocked("HttpClient.submit_job")
        body: dict = {"spec": spec}
        if name is not None:
            body["name"] = name
        if device is not None:
            body["device"] = device
        if solver is not None:
            body["solver"] = solver
        if quote_id is not None:
            body["quote_id"] = quote_id
        return self.post_json("/v1/jobs", body)

    def get_job(self, job_id: str, *, deadline: Optional[float] = None) -> dict:
        """Validate the job identifier and fetch its raw service status.

        An optional monotonic ``deadline`` bounds request time and retry waits."""
        return self.get_json(
            f"/v1/jobs/{self._job_path(job_id)}", deadline=deadline)

    def cancel_job(self, job_id: str) -> dict:
        """Validate the job identifier and request cancellation.

        Return the service response. This method does not poll for completion."""
        return self.post_json(f"/v1/jobs/{self._job_path(job_id)}/cancel", {})

    def download_result(self, job_id: str) -> bytes:
        """Download a job's result bundle into memory under the configured byte limit.

        Validate the job identifier. Oversized or truncated downloads raise
        ``CloudError``."""
        return self.get_bytes(f"/v1/jobs/{self._job_path(job_id)}/result")

    def download_result_to(self, job_id: str, dest, *,
                           max_bytes: Optional[int] = None) -> int:
        """Stream a job's result bundle to ``dest`` and return the bytes written.

        Validate the job identifier and enforce ``max_bytes`` or the configured
        download ceiling. Overwrite an existing destination. Failed transfers
        remove ``dest``, even if it existed before the call or the request failed
        before opening it. Use a new temporary destination to retain a previous
        result. The parent directory must exist."""
        return self.get_to_file(
            f"/v1/jobs/{self._job_path(job_id)}/result", dest,
            max_bytes=max_bytes)
