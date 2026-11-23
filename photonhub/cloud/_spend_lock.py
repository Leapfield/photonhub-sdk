"""The spend lock: ``PHOTONHUB_SPEND_LOCK`` in the environment stops every
call that starts a billed cloud job.

Whoever runs a shell that must not spend (an automation sandbox, a shared
terminal, a scheduled job) sets the variable there. While it is present,
whatever its value, an empty one and ``0`` included, the cloud client starts
no job: the submitting entry points refuse before their first request, and
the transport refuses again, so a caller that reaches
:class:`~photonhub.cloud.HttpClient` directly is held to the same rule.

What costs nothing stays available, so a job that is already running can
always be watched, collected and stopped: every read (account, GPU menu, job
list and status, result download), a quote, a new API key, and cancellation.
A ``DELETE`` is never refused.

The variable is read at each call and never cached. Without it nothing here
changes what the client does.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Optional

from ._ids import _JOB_ID
from .config import CloudError

#: The environment variable. Its presence locks; its value is not read.
SPEND_LOCK = "PHOTONHUB_SPEND_LOCK"

# Requests that cannot start billing: reads, and deletes, which only ever stop
# or remove something.
_UNBILLED_METHODS = frozenset(("GET", "HEAD", "DELETE"))
# The POSTs that cost nothing: a quote, a new API key, a cancellation. Under
# the lock every other request that is not a read or a delete is refused, a
# new endpoint included until it is listed here, so the rule fails closed.
_UNBILLED_POSTS = re.compile(
    rf"/v1/(?:estimate|keys|jobs/{_JOB_ID.pattern}/cancel)")


class SpendLocked(CloudError):
    """A call or request refused under the spend lock: one that starts a
    billed job, or a request the client does not know to be free.

    It is raised before the request is sent: nothing reached the service and
    nothing was charged."""


def spend_locked(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether ``PHOTONHUB_SPEND_LOCK`` is present in ``environ`` (the
    process environment by default), whatever its value."""
    return SPEND_LOCK in (os.environ if environ is None else environ)


def require_spend_unlocked(
        action: str, environ: Optional[Mapping[str, str]] = None) -> None:
    """Raise :class:`SpendLocked` naming ``action`` while the lock is set.

    The message says what is locked and that nothing was sent or charged. It
    holds for a refused request that is not a job, and it does not say how
    to run without the lock: whoever set the variable decides that."""
    if spend_locked(environ):
        raise SpendLocked(
            f"{SPEND_LOCK} is set in this environment, so {action} was "
            "refused: nothing was sent to the service and nothing was "
            "charged. While the variable is set the cloud client starts no "
            "billed job and sends only requests known to cost nothing: "
            "account and job reads, quotes, result downloads, a new API key, "
            "cancel and delete.")


def request_may_bill(method: str, path: str) -> bool:
    """Whether a request to the service could start billing: anything but a
    read, a delete, or one of the POSTs known to cost nothing."""
    verb = method.upper() if isinstance(method, str) else ""
    if verb in _UNBILLED_METHODS:
        return False
    return not (verb == "POST" and isinstance(path, str)
                and _UNBILLED_POSTS.fullmatch(path) is not None)


def require_request_unlocked(method: str, path: str) -> None:
    """The transport's check: refuse a request that could start billing while
    the lock is set. The path is named without its query, cut to 80
    characters."""
    if spend_locked() and request_may_bill(method, path):
        shown = str(path).partition("?")[0][:80]
        require_spend_unlocked(f"the request {method} {shown}")
