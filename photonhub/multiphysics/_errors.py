"""The coded errors of ``photonhub.multiphysics``.

Every refusal of the package is a :class:`MultiphysicsError` with a stable id
from :data:`CODES`. The ids use the pattern of the SDK's registry
(``photonhub.error_codes``) and are disjoint from it, so they can join that
registry unchanged. Until then they live here.

An argument that is simply malformed (two exclusive arguments given, an
unknown option) raises a plain ``ValueError`` instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..error_codes import ErrorCode

if TYPE_CHECKING:
    from .fields import Check

__all__ = ["CODES", "CheckFailedError", "MultiphysicsError"]

_CATEGORY = "multiphysics"

# (id, title, the default fix). The message of each raise names the objects.
_ENTRIES = (
    ("multiphysics-missing-property", "Missing material property",
     "Give the region a material that carries the property, with materials={region: material}."),
    ("multiphysics-unknown-structure", "Unknown structure name",
     "Use one of the region names the message lists."),
    ("multiphysics-no-backend", "No backend for the problem",
     "Choose a registered backend that supports the problem, or register one."),
    ("multiphysics-carrier-model-band", "Outside the carrier model's band",
     "Use a wavelength inside the model's band, or a model fitted at the wavelength."),
    ("multiphysics-complex-input", "Complex input to a real-only consumer",
     "Use the consumer the message names, which takes a complex change."),
    ("multiphysics-check-failed", "A check is outside its tolerance",
     "Read the failed checks on the attached result before using any of its numbers."),
    ("multiphysics-grid-mismatch", "Grids do not agree",
     "Put both on one grid first, for a field with Field.with_grid."),
    ("multiphysics-missing-monitor", "No field monitor over the region",
     "Record Ex, Ey and Ez over the region at the wavelength with a volume monitor."),
    ("multiphysics-unsupported-input", "Unsupported input",
     "Use the supported alternative the message names."),
    ("multiphysics-file-format", "Unknown file format",
     "Load a file this package wrote, with a version of the package that knows its format."),
    ("multiphysics-no-heat-sink", "A heat problem without a sink",
     "Add a HeatSink: a structure held at a temperature, or a side of the window."),
)

#: The package's error codes by id: category ``"multiphysics"``, severity
#: ``"error"``.
CODES: dict[str, ErrorCode] = {
    id_: ErrorCode(id_, "error", _CATEGORY, title, fix) for id_, title, fix in _ENTRIES
}


class MultiphysicsError(ValueError):
    """A refusal of the multiphysics package, with a stable ``id``.

    ``message`` says what is wrong and names the objects involved; ``fix``
    says what to do, and defaults to the code's own. ``str()`` reads
    ``"<message> [<id>] <fix>"``."""

    id: str
    message: str
    fix: str

    def __init__(self, id: str, message: str, fix: str | None = None):
        code = CODES[id]
        self.id = id
        self.message = message
        self.fix = fix or code.fix
        super().__init__(message)

    def __str__(self) -> str:
        return f"{self.message} [{self.id}] {self.fix}"

    def __reduce__(self):
        return (type(self), (self.id, self.message, self.fix))

    def to_issue(self) -> dict:
        """The error as an issue, in the shape ``photonhub.error_codes.issue``
        gives: id, severity, path, monitor, message and fix."""
        return {"id": self.id, "severity": CODES[self.id].severity, "path": None,
                "monitor": None, "message": self.message, "fix": self.fix}


class CheckFailedError(MultiphysicsError):
    """A check of a result is outside its tolerance.

    ``result`` is the complete result, checks included, so nothing is lost;
    ``failed`` holds the checks that did not pass."""

    result: object
    failed: tuple[Check, ...]

    def __init__(self, result, failed):
        failed = tuple(failed)
        parts = []
        for check in failed:
            part = f"{check.name}: value {check.value:.6g}, tolerance {check.tolerance:.6g}"
            if check.detail:
                part += f" ({check.detail})"
            parts.append(part)
        count = "1 check is" if len(failed) == 1 else f"{len(failed)} checks are"
        super().__init__("multiphysics-check-failed",
                         f"{count} outside tolerance: " + "; ".join(parts))
        self.result = result
        self.failed = failed

    def __reduce__(self):
        return (type(self), (self.result, self.failed))
