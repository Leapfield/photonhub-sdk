"""The result of a phase shifter: its phase against power, its power for a
pi shift, its time constant, the temperatures, the checks, and the device
model a circuit uses.

The class is not exported: its name waits for the name scan. A user reaches
it as the result of ``mp.solve(PhaseShifter(...))``, and loads a saved one
with ``type(result).load(path)``.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .._errors import MultiphysicsError
from .._field_io import (
    checks_from_document,
    checks_to_document,
    field_from_document,
    field_to_document,
    provenance_from_document,
    provenance_to_document,
    read_json,
    require_format,
    write_json,
)
from ..fields import Check, Field, Provenance
from ..models import DeviceModel

if TYPE_CHECKING:
    import xarray

_RESULT_FORMAT = "photonhub-phase-shifter-result"
_RESULT_VERSION = 1
# two powers this close are one power (milliwatts)
_SAME_MW = 1e-9


def _over_power(values, powers) -> xarray.DataArray:
    """``values`` over the heater's power, as a labelled array."""
    import xarray as xr

    return xr.DataArray(np.asarray(values, dtype=np.float64), dims=("power_mw",),
                        coords={"power_mw": ("power_mw", np.asarray(powers, dtype=np.float64), {"units": "mW"})},
                        name="phase_rad", attrs={"units": "rad"})


@dataclass(frozen=True, eq=False)
class PhaseShifterResult:
    """What a phase shifter gives.

    ``power_mw`` is the heater's sweep; ``phase_rad`` the phase of the
    port's mode over the heater's length at each power, an array over
    ``power_mw``; ``power_for_pi_mw`` the power of a pi shift, pi over the
    slope of the phase's line through the origin; ``time_constant_us`` the
    time at which the guide's warming after a step of the heater's power
    crosses ``1 - 1/e`` of its rise, a response of many poles whose slowest
    is longer (see :class:`~photonhub.multiphysics.PhaseShifter`); ``temperature``
    the temperature field at each power. ``checks`` holds every stage's
    checks, one per name at its worst value; ``provenance`` the digest of
    the inputs, the backend and the settings."""

    power_mw: tuple[float, ...]
    phase_rad: xarray.DataArray
    power_for_pi_mw: float
    time_constant_us: float
    temperature: tuple[Field, ...]
    checks: tuple[Check, ...]
    provenance: Provenance
    _recipe: dict | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        powers = tuple(float(p) for p in self.power_mw)
        temperatures = tuple(self.temperature)
        if not powers or len(temperatures) != len(powers):
            raise ValueError(f"a phase-shifter result holds one temperature per power: {len(powers)} powers, "
                             f"{len(temperatures)} temperatures")
        if any(not isinstance(t, Field) for t in temperatures):
            raise TypeError("the temperatures must be Field objects")
        values = np.asarray(getattr(self.phase_rad, "values", self.phase_rad), dtype=np.float64)
        if values.shape != (len(powers),) or not np.all(np.isfinite(values)):
            raise ValueError("phase_rad must hold one finite phase per power")
        for name in ("power_for_pi_mw", "time_constant_us"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        checks = tuple(self.checks)
        if any(not isinstance(check, Check) for check in checks):
            raise TypeError("checks must hold Check objects")
        if not isinstance(self.provenance, Provenance):
            raise TypeError("provenance must be a Provenance")
        object.__setattr__(self, "power_mw", powers)
        object.__setattr__(self, "phase_rad", _over_power(values, powers))
        object.__setattr__(self, "temperature", temperatures)
        object.__setattr__(self, "checks", checks)

    def plot_temperature(self, power_mw: float | None = None, ax=None):
        """Draw the temperature at ``power_mw`` (one of the sweep's powers;
        the largest by default) on ``ax`` (a new figure without one), and
        return the axes."""
        if power_mw is None:
            index = int(np.argmax(self.power_mw))
        else:
            matches = [i for i, p in enumerate(self.power_mw) if abs(p - float(power_mw)) <= _SAME_MW * max(1.0, p)]
            if not matches:
                raise ValueError(f"power_mw={power_mw!r} is not a power of the sweep; the powers are "
                                 f"{list(self.power_mw)} mW")
            index = matches[0]
        ax = self.temperature[index].plot(ax=ax)
        ax.set_title(f"temperature at {self.power_mw[index]:g} mW")
        return ax

    def _document(self) -> dict:
        return {
            "format": _RESULT_FORMAT, "format_version": _RESULT_VERSION, "recipe": self._recipe,
            "power_mw": list(self.power_mw), "phase_rad": np.asarray(self.phase_rad.values).tolist(),
            "power_for_pi_mw": self.power_for_pi_mw, "time_constant_us": self.time_constant_us,
            "temperature": [field_to_document(t) for t in self.temperature],
            "checks": checks_to_document(self.checks),
            "provenance": provenance_to_document(self.provenance),
        }

    def save(self, path) -> Path:
        """Write the result to ``path`` as one JSON document (suffix
        ``.json``); two saves are byte-equal."""
        path = Path(path)
        if path.suffix.lower() != ".json":
            raise ValueError(f"cannot save a phase-shifter result to {path.name!r}: the result is one JSON "
                             "document, so the file needs the suffix .json")
        return write_json(path, self._document())

    @classmethod
    def load(cls, path) -> PhaseShifterResult:
        """The result :meth:`save` wrote to ``path``."""
        path = Path(path)
        document = read_json(path)
        require_format(document, _RESULT_FORMAT, (_RESULT_VERSION,), source=path.name)
        try:
            result = cls(power_mw=tuple(document["power_mw"]), phase_rad=document["phase_rad"],
                         power_for_pi_mw=document["power_for_pi_mw"],
                         time_constant_us=document["time_constant_us"],
                         temperature=tuple(field_from_document(t) for t in document["temperature"]),
                         checks=checks_from_document(document["checks"]),
                         provenance=provenance_from_document(document["provenance"]))
            recipe = document["recipe"]
        except MultiphysicsError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            what = f"no {exc}" if isinstance(exc, KeyError) else str(exc)
            raise MultiphysicsError(
                "multiphysics-file-format",
                f"{path.name} says it is {_RESULT_FORMAT!r} version {_RESULT_VERSION} but does not hold such a "
                f"result: {what}") from exc
        object.__setattr__(result, "_recipe", recipe)
        return result

    def to_model(self) -> DeviceModel:
        """The device model a circuit uses: the simulation's optical ports
        and the heater as an electrical terminal, the phase against power,
        the time constant, the range of the sweep, the digests and the
        checks."""
        recipe = self._recipe
        if recipe is None:
            raise ValueError("this result does not hold its recipe's record, so its ports are not known; a "
                             "result from mp.solve or from load holds it")
        import json

        text = json.dumps(self._document(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        ports = [(name, "optical") for name in recipe["optical_ports"]]
        ports.append((recipe["heater"]["structure"], "electrical"))
        return DeviceModel(
            kind="phase_shifter",
            ports=tuple(ports),
            tables={"phase_rad": self.phase_rad},
            circuit={"time_constant_s": self.time_constant_us * 1e-6},
            validity={"power_mw": [min(self.power_mw), max(self.power_mw)], "wlen_um": recipe["wlen_um"],
                      "length_um": recipe["length_um"], "port": recipe["port"],
                      "sink_temperature_k": recipe["sinks"][0]["temperature_k"]},
            provenance={"result_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "simulation_sha256": recipe["simulation_sha256"],
                        "recipe_sha256": recipe["recipe_sha256"],
                        "inputs_sha256": self.provenance.inputs_sha256,
                        "process_sha256": None,
                        "photonhub_version": self.provenance.photonhub_version},
            checks=self.checks)
