"""One call for everything the package solves, and the registry of backends.

``solve(target)`` takes a declared problem or a device recipe. A problem goes
to the backend registered under the name given; a recipe runs its own plan.
Either way the checks of the result are read before it is returned, and a
check outside its tolerance raises with the complete result attached, so a
wrong answer is never returned quietly.

A backend is any object with a ``name``, a ``version``, ``supports(problem)``
and ``solve(problem, device=..., output_dir=...)``. It joins by
:func:`register_backend`, from this package or from a separate distribution
alike; nothing here imports one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import ClassVar, Protocol

from ._errors import CheckFailedError, MultiphysicsError
from .fields import Check

__all__ = ["PlanStep", "backends", "register_backend", "solve"]


@dataclass(frozen=True)
class PlanStep:
    """One step of a recipe's plan: its ``name``, its ``kind`` (``"run"``,
    ``"problem"``, ``"coupling"`` or ``"consumer"``) and a one-line
    ``summary``."""

    name: str
    kind: str
    summary: str


def _record_sha256(record: dict) -> str:
    """The digest of a record: its JSON with sorted keys and no spaces, so
    the key order does not matter and a NaN is refused."""
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Problem:
    """The base of a declared problem: a domain, roles and settings.

    A problem type sets ``format`` and ``format_version`` and writes
    :meth:`to_dict`, its self-describing record. The record is one-way: it
    feeds the hash and is not read back."""

    format: ClassVar[str]
    format_version: ClassVar[int]

    def to_dict(self) -> dict:
        raise NotImplementedError(f"{type(self).__name__} must write its record in to_dict()")

    @property
    def sha256(self) -> str:
        """The digest of :meth:`to_dict`."""
        return _record_sha256(self.to_dict())


class _Recipe:
    """The base of a device recipe: a declared plan over runs, problems,
    couplings and consumers that a user could also call by hand.

    A recipe writes :meth:`plan`, :meth:`to_dict` (a record with
    ``"format": "photonhub-multiphysics-recipe"`` and ``"format_version": 1``)
    and :meth:`_run`, which carries the plan out and returns the result."""

    def plan(self) -> tuple[PlanStep, ...]:
        raise NotImplementedError(f"{type(self).__name__} must list its steps in plan()")

    def to_dict(self) -> dict:
        raise NotImplementedError(f"{type(self).__name__} must write its record in to_dict()")

    @property
    def sha256(self) -> str:
        """The digest of :meth:`to_dict`."""
        return _record_sha256(self.to_dict())

    def _run(self, *, backend: str, device: str | None, output_dir):
        raise NotImplementedError(f"{type(self).__name__} must carry out its plan in _run()")


class _Backend(Protocol):
    """What a backend object offers."""

    name: str
    version: str

    def supports(self, problem) -> bool: ...

    def solve(self, problem, *, device: str | None = None, output_dir=None): ...


_BACKENDS: dict = {}
# the name solve() takes when none is given; for a recipe it means no choice
_DEFAULT_BACKEND = "native"


def register_backend(backend, *, replace: bool = False) -> None:
    """Register ``backend`` under its ``name``. A name that is taken is
    refused unless ``replace`` is true."""
    name = getattr(backend, "name", None)
    if not isinstance(name, str) or not name:
        raise TypeError("a backend needs a name: a non-empty string in its 'name' attribute")
    if not isinstance(getattr(backend, "version", None), str):
        raise TypeError(f"the backend {name!r} needs a version: a string in its 'version' attribute")
    for method in ("supports", "solve"):
        if not callable(getattr(backend, method, None)):
            raise TypeError(f"the backend {name!r} has no {method}() method")
    if name in _BACKENDS and not replace:
        raise ValueError(f"a backend named {name!r} is already registered; pass replace=True to "
                         "replace it")
    _BACKENDS[name] = backend


def backends() -> tuple[str, ...]:
    """The names of the registered backends, sorted."""
    return tuple(sorted(_BACKENDS))


def _core_version() -> str | None:
    """The version of the backend registered as ``"native"``, the native
    finite-volume core's, read when a record is written. Every problem and
    recipe solved on that core names it in its record, so a change to the
    core that can move a result, which bumps the version, moves their
    digests. ``None`` when no native backend is registered."""
    backend = _BACKENDS.get(_DEFAULT_BACKEND)
    return None if backend is None else str(backend.version)


def _failed_checks(result, source: str) -> tuple:
    """The checks of ``result`` that did not pass. A result that carries no
    checks cannot be told from one that passed, so it is refused."""
    checks = getattr(result, "checks", None)
    if checks is None or isinstance(checks, (str, bytes)):
        raise TypeError(f"{source} returned a {type(result).__name__} with no checks; a result "
                        "carries its checks in a 'checks' attribute, an empty tuple when it has none")
    checks = tuple(checks)
    if any(not isinstance(check, Check) for check in checks):
        raise TypeError(f"{source} returned a result whose checks are not Check objects")
    return tuple(check for check in checks if not check.passed)


def solve(target, *, backend: str = "native", device: str | None = None, output_dir=None):
    """Solve a declared problem or run a device recipe, and return its result.

    A problem goes to the backend registered as ``backend``; an unknown name,
    or a backend that does not support the problem, is refused before
    anything runs. A recipe runs its own plan with ``device`` and
    ``output_dir`` and picks no backend: a ``backend`` other than the
    default is refused for it, before anything runs. Every check of the
    result is then read: one outside its tolerance raises
    :class:`CheckFailedError` with the result attached."""
    if isinstance(target, _Recipe):
        source = f"the recipe {type(target).__name__}"
        if backend != _DEFAULT_BACKEND:
            steps = ", ".join(f"{step.name} ({step.kind})" for step in target.plan())
            raise MultiphysicsError(
                "multiphysics-no-backend",
                f"backend={backend!r} was given for {source}, which picks no backend: it runs its own "
                f"plan, {steps}, on the local solver, on the device that device= names",
                "Leave backend unset when solving a recipe; device= says where its runs go, and a "
                "backend is chosen for a declared problem only.")
        result = target._run(backend=backend, device=device, output_dir=output_dir)
    elif isinstance(target, _Problem):
        kind = type(target).__name__
        registered = list(backends())
        chosen = _BACKENDS.get(backend)
        if chosen is None:
            raise MultiphysicsError(
                "multiphysics-no-backend",
                f"no backend named {backend!r} is registered, so the problem {kind} cannot be solved; "
                f"registered backends: {registered}")
        if not chosen.supports(target):
            raise MultiphysicsError(
                "multiphysics-no-backend",
                f"the backend {backend!r} does not support the problem {kind}; registered backends: "
                f"{registered}")
        source = f"the backend {backend!r}"
        result = chosen.solve(target, device=device, output_dir=output_dir)
    else:
        raise TypeError(f"solve takes a problem or a recipe, got {type(target).__name__}")
    failed = _failed_checks(result, source)
    if failed:
        raise CheckFailedError(result, failed)
    return result
