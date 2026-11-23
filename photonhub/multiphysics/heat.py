"""Heat in a cross-section: the roles that put heat in and take it out, and
the steady heat problem the native core solves.

``Heater`` names the region that dissipates and its power, ``HeatSink`` a
region or a face of the window held at a temperature, or a face exchanging
with an ambient through a transfer coefficient. ``HeatProblem`` puts them on
a cross-section and, solved, gives the temperature as a field on the heat
grid: the cross-section's own optical cells inside the simulation, graded
beyond it to the window's bounds (``_heat_grid``). The thermal conductivity
of every region comes from its material's thermal properties.

The problem is ``div(k grad T) + q = 0`` per unit length of a heater
``length_um`` long: a heater of ``power_mw`` puts ``power_mw / length_um`` into
the section, spread evenly over its painted area. Every solve checks its
residual and its heat balance, the heater's power against the heat that
leaves through the sinks.

Accuracy: the native core is second order in the cell size where every
material face is a cell face. Beyond the simulation the heat grid puts an
edge on each bound of every structure, so a box's faces are cell faces there;
inside it a face lies where the optical mesh puts it, and a cell that a face
cuts takes the layered rule of ``_heat_grid`` (per axis, in series across the
face and in parallel along it). That rule is exact for a face parallel to a
cell face that sits on the paint's sub-grid (a multiple of
``1 / supersample`` of a cell); a face off that sub-grid is read where the
paint puts it, at most half a sub-cell away. On faces parallel to the axes it
reads a cut block far closer than the fill-fraction mean of the
conductivities; on a curved face it is first order, and there the plain
harmonic mean is closer.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from . import _heat_grid
from ._errors import MultiphysicsError
from ._regions import BACKGROUND
from .domain import CrossSection
from .fields import Check, Field, Provenance, SampleGrid
from .solve import _core_version, _Problem

__all__ = ["HeatProblem", "HeatSink", "Heater"]

_SIDES = ("-x", "+x", "-y", "+y", "-z", "+z")
_CONDUCTIVITY = "thermal_conductivity_w_per_m_k"
_CAPACITY = "heat_capacity_j_per_m3_k"
# the steady-state tolerances of a heat solve: the core's defaults
_RESIDUAL_TOLERANCE = 1e-10
_BALANCE_TOLERANCE = 1e-9


def _number(name: str, value, *, positive: bool = False, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if positive and not value > 0.0:
        raise ValueError(f"{name} must be positive, got {value}")
    if not allow_zero and value == 0.0:
        raise ValueError(f"{name} must not be zero")
    if value < 0.0:
        raise ValueError(f"{name} must not be negative, got {value}")
    return value


@dataclass(frozen=True)
class Heater:
    """Where heat is generated and how much: the region ``structure``
    dissipates ``power_mw`` milliwatts over the heater's length.

    A list of powers is a sweep. A recipe runs a sweep
    (:class:`~photonhub.multiphysics.PhaseShifter`); a
    :class:`HeatProblem` solves one power."""

    structure: str
    power_mw: float | tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.structure, str) or not self.structure:
            raise TypeError(f"Heater.structure must name a structure, got {self.structure!r}")
        power = self.power_mw
        if isinstance(power, (str, bytes)) or power is None:
            raise TypeError(f"Heater.power_mw must be a number of milliwatts or a list of them, got {power!r}")
        if isinstance(power, numbers.Real) and not isinstance(power, bool):
            object.__setattr__(self, "power_mw", _number("Heater.power_mw", power))
            return
        try:
            powers = tuple(power)
        except TypeError:
            raise TypeError(f"Heater.power_mw must be a number of milliwatts or a list of them, "
                            f"got {power!r}") from None
        if not powers:
            raise ValueError("Heater.power_mw holds no power; give at least one")
        object.__setattr__(self, "power_mw", tuple(_number("Heater.power_mw", p) for p in powers))

    @property
    def _is_sweep(self) -> bool:
        return isinstance(self.power_mw, tuple)


@dataclass(frozen=True)
class HeatSink:
    """Where heat leaves: the region ``structure``, or the face ``side`` of
    the section's window (``"-x"``, ``"+x"``, ``"-y"``, ``"+y"``, ``"-z"``,
    ``"+z"``, one of the section's in-plane axes), held at
    ``temperature_k``.

    With ``heat_transfer_w_per_m2k`` a face is not held but exchanges with
    an ambient at ``temperature_k`` through that coefficient, as a surface
    cooled by air. A region held at a temperature is an ideal sink: it
    holds its temperature up to its faces. A heat problem without a sink is
    refused."""

    structure: str | None = None
    side: str | None = field(default=None, kw_only=True)
    temperature_k: float = field(kw_only=True)
    heat_transfer_w_per_m2k: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if (self.structure is None) == (self.side is None):
            found = "both were given" if self.structure is not None else "neither was given"
            raise ValueError(f"a HeatSink is a structure or a side of the window, exactly one of the two; {found}")
        if self.structure is not None and (not isinstance(self.structure, str) or not self.structure):
            raise TypeError(f"HeatSink.structure must name a structure, got {self.structure!r}")
        if self.side is not None and self.side not in _SIDES:
            raise ValueError(f"HeatSink.side must be one of {list(_SIDES)}, got {self.side!r}")
        object.__setattr__(self, "temperature_k",
                           _number("HeatSink.temperature_k", self.temperature_k, positive=True))
        if self.heat_transfer_w_per_m2k is not None:
            if self.structure is not None:
                raise MultiphysicsError(
                    "multiphysics-unsupported-input",
                    f"the heat sink {self.structure!r} is a structure with a transfer coefficient; a structure "
                    "is held at its temperature, and only a face of the window exchanges through a coefficient",
                    "Give the structure temperature_k alone, or put the coefficient on a side of the window.")
            object.__setattr__(self, "heat_transfer_w_per_m2k",
                               _number("HeatSink.heat_transfer_w_per_m2k", self.heat_transfer_w_per_m2k,
                                       positive=True))

    @property
    def _label(self) -> str:
        return self.structure if self.structure is not None else self.side

    def _record(self) -> dict:
        return {"structure": self.structure, "side": self.side, "temperature_k": self.temperature_k,
                "heat_transfer_w_per_m2k": self.heat_transfer_w_per_m2k}


def _tuple_of(name: str, items, kind) -> tuple:
    if isinstance(items, kind):
        return (items,)
    try:
        items = tuple(items)
    except TypeError:
        raise TypeError(f"{name} must be a {kind.__name__} or a list of them") from None
    if any(not isinstance(item, kind) for item in items):
        raise TypeError(f"{name} must hold {kind.__name__} objects")
    return items


def _record_sha256(record) -> str:
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _region_value(domain, region: str, name: str, what: str) -> float:
    """A region's positive thermal value, or the missing-property refusal."""
    value = domain.property_of(region, name)
    if isinstance(value, tuple):
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"region {region!r} gives its {name} as {value}, one value per axis; the heat solve takes one "
            "value per region in this release",
            f"Give the region one {name}.")
    if not (math.isfinite(value) and value > 0.0):
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"region {region!r} has the {name} {value!r}; {what} must be positive",
            f"Give the region a positive {name}.")
    return float(value)


@dataclass(frozen=True, eq=False)
class HeatProblem(_Problem):
    """The steady temperature of a cross-section heated by ``heaters`` and
    cooled by ``sinks``.

    ``domain`` is a :class:`~photonhub.multiphysics.CrossSection`; its
    window is the region of the heat solve, and the parts the optics never
    sees (the heater above the optical window, a handle wafer) are its
    ``extra`` structures. ``heaters`` are :class:`Heater` roles, one power
    each; ``sinks`` are :class:`HeatSink` roles, at least one.
    ``length_um`` is the heaters' length along the section's axis: a power
    becomes a power per length. A face of the window that no sink names is
    insulated. Each cell takes the thermal conductivity of the region that
    fills it; a cell that a material face cuts takes the layered rule, per
    axis in series across the face and in parallel along it.

    Refused here, before anything is solved: no sink; a heater or sink name
    that is no region, or the background; a side that is no in-plane face of
    the section, or one named twice; a heater sweep; a region in the window
    without a thermal conductivity (its region and the way to supply it
    named); a heater the window does not hold, or one a sink covers.

    Solved with ``mp.solve``, the result is a field of ``"temperature"`` in
    ``"K"`` on the heat grid, with its checks: ``residual``;
    ``heat_balance``, the heaters' declared power against the heat that
    leaves through the sinks, relative to the declared power; and, both
    informational, one ``heat_share:<sink>`` per sink (its share of the heat
    that leaves) and ``insulated_face_rise``, the largest rise on an
    insulated outer face of the window over the peak rise. A face that only
    bounds the window should read a few hundredths at most; one that reads
    more cuts the heat's path, and the answer moves with the window. A face
    that is a real surface of the device (an insulated top) reads high by
    design."""

    format: ClassVar[str] = "photonhub-heat-problem"
    format_version: ClassVar[int] = 1

    domain: CrossSection
    heaters: tuple[Heater, ...] = field(kw_only=True)
    sinks: tuple[HeatSink, ...] = field(kw_only=True)
    length_um: float = field(kw_only=True)

    def __post_init__(self) -> None:
        domain = self.domain
        if not isinstance(domain, CrossSection):
            raise TypeError(f"HeatProblem takes a CrossSection, got {type(domain).__name__}")
        heaters = _tuple_of("heaters", self.heaters, Heater)
        sinks = _tuple_of("sinks", self.sinks, HeatSink)
        length = _number("length_um", self.length_um, positive=True)
        names = tuple(domain.names)
        if not sinks:
            raise MultiphysicsError(
                "multiphysics-no-heat-sink",
                "the heat problem has no sink: heat put in must leave somewhere, and without a sink the "
                "temperature has no reference and no steady state",
                "Add a HeatSink: a structure held at a temperature (a handle wafer, say), or a side of the "
                "window, HeatSink(side='-z', temperature_k=300).")
        for heater in heaters:
            self._known(heater.structure, "heater", names)
            if heater._is_sweep:
                raise MultiphysicsError(
                    "multiphysics-unsupported-input",
                    f"the heater {heater.structure!r} holds a sweep of {len(heater.power_mw)} powers; a heat "
                    "problem solves one power",
                    "Solve one HeatProblem per power, or run the sweep with a recipe: PhaseShifter takes it.")
        if len({h.structure for h in heaters}) != len(heaters):
            raise ValueError("each heater names its own structure; a structure is named twice")
        in_plane = domain.grid.axes
        seen = set()
        for sink in sinks:
            if sink.structure is not None:
                self._known(sink.structure, "heat sink", names)
            elif sink.side[1] not in in_plane:
                raise ValueError(f"the heat sink's side {sink.side!r} is no face of the section's window, whose "
                                 f"in-plane axes are {list(in_plane)}; the sides are "
                                 f"{[s + a for a in in_plane for s in '-+']}")
            if sink._label in seen:
                raise ValueError(f"the heat sink {sink._label!r} is named twice")
            seen.add(sink._label)
        set_ = object.__setattr__
        set_(self, "heaters", heaters)
        set_(self, "sinks", sinks)
        set_(self, "length_um", length)
        set_(self, "_layout", self._prepare())

    @staticmethod
    def _known(name: str, role: str, names: tuple) -> None:
        if name == BACKGROUND:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the {role} names the background, which is no structure",
                f"Name a structure of the section; the regions are {list(names)}.")
        if name not in names:
            raise MultiphysicsError(
                "multiphysics-unknown-structure",
                f"the {role} names {name!r}, which is no region of the section; the regions are {list(names)}",
                "Name a structure of the simulation, or add the part as an extra structure of the "
                "CrossSection (extra=[...]).")

    # --- the grid, the properties and the sources ---------------------------------

    def _prepare(self) -> dict:
        """The grid, the held cells, the conductivity per cell and the
        heater's shares, checked once here."""
        domain = self.domain
        made = _heat_grid.layout(domain)
        index = {name: number for number, name in enumerate(made.names)}
        held = np.zeros(made.shape, dtype=bool)
        sink_masks = {}
        for sink in self.sinks:
            if sink.structure is None:
                continue
            mask = made.centre_region == index[sink.structure]
            if not mask.any():
                raise MultiphysicsError(
                    "multiphysics-unsupported-input",
                    f"the heat sink {sink.structure!r} holds no cell centre of the heat grid: the window does "
                    "not reach it, or it is thinner than a cell there",
                    "Widen the window (window_um=) to hold the sink, or hold a side of the window instead.")
            sink_masks[sink.structure] = mask
            held |= mask
        free = ~held
        # a region the free cells hold needs its conductivity; one only held cells hold is not read
        by_region = np.full(len(made.names), np.nan)
        for number, (region, fraction) in enumerate(made.fractions.items()):
            if np.any(fraction[free] > 0.0):
                by_region[number] = _region_value(domain, region, _CONDUCTIVITY, "a thermal conductivity")
        conductivity = _heat_grid.conductivity(made, by_region)
        conductivity[held] = 0.0                     # a held cell's own conductivity is not read
        area = made.area_m2()
        shares = {}
        for heater in self.heaters:
            fraction = made.fractions[heater.structure]
            if not np.any(fraction > 0.0):
                raise MultiphysicsError(
                    "multiphysics-unsupported-input",
                    f"the heater {heater.structure!r} paints no cell of the heat grid: the section's window does "
                    "not hold it, or the section's plane misses it",
                    "Widen the window (window_um=), or move the section to a plane that cuts the heater.")
            if np.any(fraction[held] > 0.0):
                covered = [name for name, mask in sink_masks.items() if np.any(fraction[mask] > 0.0)]
                raise MultiphysicsError(
                    "multiphysics-unsupported-input",
                    f"the heater {heater.structure!r} lies in cells the heat sink(s) {covered} hold, where its "
                    "heat would vanish",
                    "Keep heaters and sinks apart.")
            weight = fraction * area
            shares[heater.structure] = weight / float(weight.sum())        # sums to one
        return {"layout": made, "held": held, "sink_masks": sink_masks, "conductivity": conductivity,
                "shares": shares}

    def _capacity(self) -> np.ndarray:
        """The volumetric heat capacity per cell, for a transient: each
        region's value weighted by its fill fraction, over the free cells.
        A region without one is refused, by its name."""
        made, free = self._layout["layout"], ~self._layout["held"]
        capacity = np.zeros(made.shape)
        for region, fraction in made.fractions.items():
            if not np.any(fraction[free] > 0.0):
                continue
            capacity += fraction * _region_value(self.domain, region, _CAPACITY, "a heat capacity")
        capacity[~free] = 1.0                        # held cells are not stepped
        return capacity

    def _source_w_per_m3(self, scale: float = 1.0) -> np.ndarray:
        """The heat per volume per cell, ``q``: each heater's power per
        length over its painted area."""
        made = self._layout["layout"]
        source = np.zeros(made.shape)
        area = made.area_m2()
        for heater in self.heaters:
            per_length_w_per_m = scale * heater.power_mw * 1e-3 / (self.length_um * 1e-6)
            source += per_length_w_per_m * self._layout["shares"][heater.structure] / area
        return source

    def _core_problem(self, core, *, heat: bool = True, with_capacity: bool = False):
        layout = self._layout
        made = layout["layout"]
        faces = {}
        fixed = []
        for sink in self.sinks:
            if sink.side is not None:
                faces[sink.side] = core.Face(value=sink.temperature_k, transfer=sink.heat_transfer_w_per_m2k)
            else:
                fixed.append(core.FixedRegion(sink.structure, layout["sink_masks"][sink.structure],
                                              sink.temperature_k))
        source = -self._source_w_per_m3() if heat else None
        return core.CoreProblem(
            edges=tuple(e * 1e-6 for e in made.edges_um), conductivity=layout["conductivity"], source=source,
            axes=self.domain.grid.axes, faces=faces, fixed=tuple(fixed),
            capacity=self._capacity() if with_capacity else None)

    def _grid(self) -> SampleGrid:
        made = self._layout["layout"]
        return SampleGrid(self.domain.grid.axes, made.centres_um, {self.domain.axis: self.domain.plane_value_um},
                          made.edges_um)

    def _power_per_length_w_per_m(self) -> float:
        return sum(h.power_mw for h in self.heaters) * 1e-3 / (self.length_um * 1e-6)

    def _settings(self) -> dict:
        return {"length_um": self.length_um, "grading_growth": _heat_grid.GROWTH,
                "grading_cap_cells": _heat_grid.CAP_CELLS, "cut_cell_rule": _heat_grid.CUT_CELL_RULE,
                "supersample": int(self._layout["layout"].supersample),
                "residual_tolerance": _RESIDUAL_TOLERANCE, "balance_tolerance": _BALANCE_TOLERANCE}

    def _heat_checks(self, solution) -> tuple:
        """The core's checks in heat's words: the residual; the heat
        balance, the heaters' declared power against the heat that leaves
        through the sinks; the share of the heat each sink takes, which
        holds by construction and is informational; and the rise on the
        insulated faces of the window (:meth:`_insulated_faces`), also
        informational."""
        power = self._power_per_length_w_per_m()
        out = sum(solution.fluxes.values())
        to_mw = self.length_um * 1e-3
        if power > 0.0:
            balance = abs(power - out) / power
        else:
            moved = sum(abs(flux) for flux in solution.fluxes.values())
            balance = abs(out) / moved if moved > 0.0 else 0.0
        by_sink = ", ".join(f"{label!r} {flux * to_mw:.9g} mW" for label, flux in solution.fluxes.items())
        checks = []
        for check in solution.checks:
            if check.name == "residual":
                checks.append(check)
            elif check.name == "balance":
                checks.append(Check(
                    "heat_balance", balance, _BALANCE_TOLERANCE, balance <= _BALANCE_TOLERANCE,
                    f"the heaters' declared power, {power * to_mw:.9g} mW ({power:.9g} W per metre), against the "
                    f"{out * to_mw:.9g} mW that leave through the sinks ({by_sink}); the value is their "
                    "difference over the declared power. The core's own balance, the outflow against the source "
                    f"it assembled, is {check.value:.3g}"))
        for check in solution.checks:
            if check.name.startswith("flux:"):
                label = check.name[len("flux:"):]
                checks.append(Check(
                    f"heat_share:{label}", check.value, 1.0, True,
                    f"informational: the sink {label!r} takes {solution.fluxes[label] * to_mw:.9g} mW, "
                    f"{check.value:.6g} of the heat that leaves. A share is at most 1 by construction, so this "
                    "cannot fail: heat_balance is the check of the heat the sinks take"))
        checks.append(self._insulated_faces(solution.u))
        return tuple(checks)

    def _insulated_faces(self, temperature: np.ndarray) -> Check:
        """``insulated_face_rise``, informational: the largest temperature
        rise on an insulated outer face of the window (one no sink names),
        over the peak rise, both above the coolest sink. A face that only
        bounds the window should read low, or the window cuts the heat's
        path and the answer moves with it; a face that is a real surface of
        the device (an insulated top) reads high by design, which is why
        the value is reported and not held to a tolerance."""
        named = {sink.side for sink in self.sinks if sink.side is not None}
        reference = min(sink.temperature_k for sink in self.sinks)
        peak = float(np.max(temperature)) - reference
        h, v = self.domain.grid.axes
        edges = {f"-{h}": temperature[0, :], f"+{h}": temperature[-1, :],
                 f"-{v}": temperature[:, 0], f"+{v}": temperature[:, -1]}
        rises = {face: (float(np.max(values)) - reference) / peak if peak > 0.0 else 0.0
                 for face, values in edges.items() if face not in named}
        value = max(rises.values(), default=0.0)
        listed = ", ".join(f"{face} {rise:.3g}" for face, rise in rises.items()) or "none: every face is a sink"
        return Check(
            "insulated_face_rise", value, 1.0, True,
            f"informational: the largest rise on an insulated outer face of the window over the peak rise, "
            f"{peak:.6g} K above {reference:.6g} K; per face, {listed}. A face that only bounds the window should "
            "read a few hundredths at most: one that reads more cuts the heat's path, and a wider window moves "
            "the answer. A face that is a real surface of the device, such as an insulated top, reads high by "
            "design")

    # --- the record and the solve -----------------------------------------------------

    def to_dict(self) -> dict:
        """The problem's record, for its hash: the domain's own digest, the
        roles, the length, the grid's constants and the version of the
        native core, which is bumped on any change that can move a result."""
        return {
            "format": self.format, "format_version": self.format_version,
            "domain_sha256": self.domain.sha256,
            "heaters": [{"structure": h.structure, "power_mw": h.power_mw} for h in self.heaters],
            "sinks": [s._record() for s in self.sinks],
            "length_um": self.length_um,
            "grid": {"growth": _heat_grid.GROWTH, "cap_cells": _heat_grid.CAP_CELLS,
                     "cut_cell_rule": _heat_grid.CUT_CELL_RULE},
            "core_version": _core_version(),
        }

    def _native_solve(self, core, *, backend: str, version: str) -> Field:
        from .. import __version__

        settings = core.Settings(residual_tolerance=_RESIDUAL_TOLERANCE, balance_tolerance=_BALANCE_TOLERANCE)
        solution = core.solve_steady(self._core_problem(core), settings=settings)
        provenance = Provenance(inputs_sha256=self.sha256, photonhub_version=__version__, backend=backend,
                                backend_version=version, settings=self._settings())
        return Field("temperature", "K", self._grid(), solution.u, checks=self._heat_checks(solution),
                     provenance=provenance)


@dataclass(frozen=True)
class _StepResult:
    """The step response of a heat problem: the watched region's mean
    temperature rise against time, its 1/e time and the checks."""

    time_constant_s: float
    steady_rise_k: float
    estimates_s: tuple          # (n steps per block, 2 n steps per block)
    checks: tuple


# the transient's step: doubled every block of this many steps; the run stops
# at the end of the block in which the watched rise passes 1 - 1/e of its
# steady value, which a steady solve gives
_STEPS_PER_BLOCK = 40
_MAX_BLOCKS = 80
_ONE_OVER_E = 1.0 - math.exp(-1.0)
_STEPS_TOLERANCE = 0.05
# the first step, as a share of the energy time
_FIRST_STEP = 1e-3


def _step_method() -> dict:
    """The method constants that move the time a step response reads, for
    its record and a recipe's record and settings."""
    return {"steps_per_block": _STEPS_PER_BLOCK, "first_step_share": _FIRST_STEP, "crossing_share": _ONE_OVER_E}


@dataclass(frozen=True, eq=False)
class _HeatStep(_Problem):
    """The step response of ``problem``: its heaters step from zero to their
    powers at ``t = 0``, from the steady state with them off, and the mean
    temperature rise of ``region`` is watched. Solved through the native
    backend, it gives a :class:`_StepResult`.

    The time constant is the time at which that rise reaches ``1 - 1/e`` of
    its steady value. The problem is linear, so the cooling after a step
    down to zero has the same time. Backward Euler is first order in the
    step. The first step is ``1e-3`` of the section's energy time, the heat
    the steady state stores over the power put in (a scale of the response,
    not its result), and the step doubles every ``n`` steps until the
    crossing; the 1/e time is read linear between steps, at ``n`` and at
    ``2 n`` steps per block, and ``2 tau(2 n) - tau(n)`` is the result."""

    format: ClassVar[str] = "photonhub-heat-step-response"
    format_version: ClassVar[int] = 1

    problem: HeatProblem
    region: str

    def to_dict(self) -> dict:
        """The step response's record, for its hash: the heat problem's
        digest, the watched region, the method constants that move the
        time it reads (the steps per block, the first step as a share of
        the energy time, the share of the steady rise it crosses) and the
        version of the native core."""
        return {"format": self.format, "format_version": self.format_version,
                "problem_sha256": self.problem.sha256, "region": self.region, **_step_method(),
                "core_version": _core_version()}

    def _native_solve(self, core, *, backend: str, version: str) -> _StepResult:
        problem = self.problem
        made = problem._layout["layout"]
        weight = made.fractions[self.region] * made.area_m2()
        if not weight.sum() > 0.0:
            raise MultiphysicsError("multiphysics-unknown-structure",
                                    f"the region {self.region!r} holds no cell of the heat grid")
        weight = weight / weight.sum()
        settings = core.Settings(residual_tolerance=_RESIDUAL_TOLERANCE, balance_tolerance=_BALANCE_TOLERANCE)
        start = core.solve_steady(problem._core_problem(core, heat=False), settings=settings)
        steady = core.solve_steady(problem._core_problem(core), settings=settings)
        base = float(np.sum(weight * start.u))
        rise = float(np.sum(weight * steady.u)) - base
        heated = problem._core_problem(core, with_capacity=True)
        free = ~problem._layout["held"]
        stored = float(np.sum((heated.capacity * made.area_m2() * (steady.u - start.u))[free]))
        power = problem._power_per_length_w_per_m()
        if not (rise > 0.0 and stored > 0.0 and power > 0.0):
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the heaters do not warm {self.region!r}: its steady rise is {rise:.6g} K, so it has no time "
                "constant",
                "Give the heaters a power above zero, and watch a region the heat reaches.")
        first_step = _FIRST_STEP * stored / power
        estimates, checks = [], [*problem._heat_checks(steady)]
        for steps in (_STEPS_PER_BLOCK, 2 * _STEPS_PER_BLOCK):
            tau, run_checks = self._crossing(core, heated, start.u, weight, base, rise, first_step, steps, settings)
            estimates.append(tau)
            checks.extend(run_checks)
        tau = 2.0 * estimates[1] - estimates[0]
        change = abs(estimates[1] - estimates[0]) / tau if tau > 0.0 else 0.0
        checks.append(Check("time_constant_steps", change, _STEPS_TOLERANCE, change <= _STEPS_TOLERANCE,
                            f"the 1/e time read at {_STEPS_PER_BLOCK} and {2 * _STEPS_PER_BLOCK} steps per doubling "
                            f"of the step, {estimates[0]:.9g} s and {estimates[1]:.9g} s, apart by this share of "
                            f"the extrapolated {tau:.9g} s"))
        return _StepResult(time_constant_s=tau, steady_rise_k=rise, estimates_s=tuple(estimates),
                           checks=_worst(checks))

    def _crossing(self, core, heated, initial, weight, base, rise, first_step, steps, settings) -> tuple:
        """The 1/e time at ``steps`` steps per block, and the run's checks."""
        target = _ONE_OVER_E * rise
        times, seen = [0.0], [0.0]
        state = initial
        all_checks = []
        dt = first_step * _STEPS_PER_BLOCK / steps
        for _block in range(_MAX_BLOCKS):
            levels = times[-1] + dt * np.arange(0, steps + 1)
            run = core.solve_transient(heated, levels, state, settings=settings,
                                       observe=lambda u: float(np.sum(weight * u)) - base)
            all_checks.extend(c for c in run.checks if not c.name.startswith("flux:"))
            times.extend(levels[1:].tolist())
            seen.extend(run.observed[1:])
            state = run.u
            if seen[-1] >= target:
                break
            dt *= 2.0
        else:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the step response of {self.region!r} did not settle within {_MAX_BLOCKS} doublings of the step",
                "Check that a sink takes the heat away.")
        values = np.asarray(seen)
        after = int(np.argmax(values >= target))
        t0, t1, v0, v1 = times[after - 1], times[after], values[after - 1], values[after]
        tau = t0 + (target - v0) * (t1 - t0) / (v1 - v0)
        return tau, all_checks


def _worst(checks) -> tuple:
    """One check per name: the worst value of each, in first-seen order."""
    kept = {}
    for check in checks:
        held = kept.get(check.name)
        if held is None or (held.passed and not check.passed) or (held.passed == check.passed
                                                                  and check.value > held.value):
            kept[check.name] = check
    return tuple(kept.values())
