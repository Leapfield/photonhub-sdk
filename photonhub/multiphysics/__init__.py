"""Multiphysics on top of the optical simulation.

The package is a view of a ``ph.Simulation``, not a second simulation
object: geometry, materials, ports and structure names come from the
simulation the user already has. It is imported on its own::

    import photonhub as ph
    from photonhub import multiphysics as mp

and ``import photonhub`` does not load it.

The layers, each importing only the ones below it:

- fields: :class:`SampleGrid`, :class:`Field` with its :class:`Check` and
  :class:`Provenance`, and the material property types;
- the domain: :class:`CrossSection`, a cross-section with named regions,
  masks and properties;
- solving: :func:`solve`, with :func:`register_backend` and :func:`backends`,
  and the native finite-volume core registered as ``"native"``;
- heat: :class:`HeatProblem` with the roles :class:`Heater` and
  :class:`HeatSink`;
- the junction: :class:`JunctionProblem` with its :class:`Doping`, the
  reverse-biased p-n junction of a cross-section;
- couplings and consumers: :func:`thermo_optic`, :func:`carrier_plasma`,
  :func:`absorbed_power`, :func:`generation_rate`, :class:`IndexChange` and
  :func:`mode_shift`;
- devices: :class:`Photodetector` and its :class:`PhotodetectorResult`,
  :class:`PhaseShifter`, :class:`DepletionModulator`, and the
  :data:`DEVICE_SUPPORT` table;
- models: :class:`DeviceModel`, what a circuit needs from an active device,
  from a recipe's ``to_model()``.

Every refusal is a :class:`MultiphysicsError` with a stable id; a result
whose check fails raises :class:`CheckFailedError` with the result attached.
"""

from __future__ import annotations

from .._material_properties import (
    CitedValue,
    ElectricalProperties,
    MaterialProperties,
    SemiconductorProperties,
    ThermalProperties,
)
from ._errors import CheckFailedError, MultiphysicsError
from .capabilities import DEVICE_SUPPORT, DeviceSupport
from .consumers import mode_shift
from .couplings import absorbed_power, carrier_plasma, generation_rate, thermo_optic
from .devices import (
    DepletionModulator,
    PhaseShifter,
    Photodetector,
    PhotodetectorResult,
)
from .domain import CrossSection
from .fields import Check, Field, Provenance, SampleGrid
from .heat import HeatProblem, HeatSink, Heater
from .index_change import IndexChange
from .junction import Doping, JunctionProblem
from .models import DeviceModel
from .solve import PlanStep, backends, register_backend, solve

# The native finite-volume core registers as "native" when it is installed:
# inside the SDK, or from a separate distribution that installs the same
# subpackage. Without it nothing else changes until a problem is solved.
try:
    from ._native import BACKEND as _NATIVE_BACKEND
except ModuleNotFoundError as _missing:
    if _missing.name != f"{__name__}._native":
        raise
    _NATIVE_BACKEND = None
if _NATIVE_BACKEND is not None and _NATIVE_BACKEND.name not in backends():
    register_backend(_NATIVE_BACKEND)

__all__ = [
    "DEVICE_SUPPORT",
    "Check",
    "CheckFailedError",
    "CitedValue",
    "CrossSection",
    "DepletionModulator",
    "DeviceModel",
    "DeviceSupport",
    "Doping",
    "ElectricalProperties",
    "Field",
    "HeatProblem",
    "HeatSink",
    "Heater",
    "IndexChange",
    "JunctionProblem",
    "MaterialProperties",
    "MultiphysicsError",
    "PhaseShifter",
    "Photodetector",
    "PhotodetectorResult",
    "PlanStep",
    "Provenance",
    "SampleGrid",
    "SemiconductorProperties",
    "ThermalProperties",
    "absorbed_power",
    "backends",
    "carrier_plasma",
    "generation_rate",
    "mode_shift",
    "register_backend",
    "solve",
    "thermo_optic",
]
