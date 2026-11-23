"""The backend object that ``photonhub.multiphysics`` registers as
``"native"``: it hands a problem the core module and runs on the host."""

from __future__ import annotations

from .._errors import MultiphysicsError
from . import core

__all__ = ["BACKEND", "NativeBackend"]


class NativeBackend:
    """The native backend: ``supports`` a problem that defines
    ``_native_solve``, and ``solve`` calls it with the core module, the
    backend's name and its version. It runs on the host CPU and writes
    nothing, so ``output_dir`` is not read."""

    name = "native"

    @property
    def version(self) -> str:
        """The core's version, :data:`core.CORE_VERSION`, read at each call:
        the version a problem's record names."""
        return core.CORE_VERSION

    def supports(self, problem) -> bool:
        return callable(getattr(problem, "_native_solve", None))

    def solve(self, problem, *, device: str | None = None, output_dir=None):
        if device not in (None, "cpu"):
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the native backend solves on the host CPU; device={device!r} names another device",
                "Leave device unset, or pass device='cpu'.")
        return problem._native_solve(core, backend=self.name, version=self.version)

    def __repr__(self) -> str:
        return f"NativeBackend(name={self.name!r}, version={self.version!r})"


#: The one instance the package registers.
BACKEND = NativeBackend()
