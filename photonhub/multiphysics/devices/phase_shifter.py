"""The phase-shifter recipe: a heater over a waveguide, its power for a pi
shift and its time constant.

``mp.solve(PhaseShifter(...))`` runs a plan a user could run by hand: one
steady :class:`~photonhub.multiphysics.HeatProblem` per power of the
heater's sweep, :func:`~photonhub.multiphysics.thermo_optic` on the
simulation's own regions, :func:`~photonhub.multiphysics.mode_shift` of the
port's mode, and the step response of the heat problem for the time
constant. Everything runs on the host: the native core and the mode solver.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from dataclasses import dataclass, field

import numpy as np

from ...components.simulation import Simulation
from ...spec_hash import spec_sha256
from .. import _heat_grid
from .._errors import CheckFailedError, MultiphysicsError
from .._regions import BACKGROUND
from ..consumers import mode_shift
from ..couplings.to_optics import thermo_optic
from ..domain import CrossSection
from ..fields import Check, Provenance
from ..heat import Heater, HeatProblem, HeatSink, _HeatStep, _step_method, _worst
from ..solve import PlanStep, _core_version, _Recipe, solve
from ._phase_shifter_result import PhaseShifterResult, _over_power

__all__ = ["PhaseShifter"]

_RECIPE_FORMAT = "photonhub-multiphysics-recipe"
# the largest departure of the phase from its line through the origin, over the
# largest phase, that the linearity check passes
_LINEARITY_TOLERANCE = 1e-2
_AXES = "xyz"


def _positive(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be a positive, finite number, got {value}")
    return value


def _digest(record) -> str:
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, eq=False)
class PhaseShifter(_Recipe):
    """A thermo-optic phase shifter: ``heater`` warms the guide of ``port``,
    ``sink`` takes the heat away, and the phase of the port's mode over
    ``length_um`` at ``wlen_um`` follows.

    ``sim`` is a simulation, with ``port`` naming the port whose section and
    mode the recipe reads; or a :class:`~photonhub.multiphysics.CrossSection`
    of one, on a port (``port`` then unset or the section's own), which
    carries what the simulation does not: the window of the heat solve, the
    parts the optics never sees (the heater above the optical window, a
    handle wafer) and the materials of regions the simulation does not know.
    ``heater`` is a :class:`~photonhub.multiphysics.Heater`; a list of powers
    is the sweep, with at least one that is not zero. ``sink`` is one
    :class:`~photonhub.multiphysics.HeatSink` or several, all at one
    temperature, which is the reference of the thermo-optic change: the
    phase is zero at zero power. ``length_um`` is the heater's length.

    The phase is ``2 pi / wlen_um * length_um * Re(d n_eff)``, the first-order
    change of the port's mode (``mode_shift``, solved on the port's own
    window, the simulation's ``port_windows_um``) under ``thermo_optic`` on the
    simulation's own regions, the background included; the extra structures
    of a section are not seen by the optics. Every one of those regions
    needs ``dn_dt_per_k``, and every region of the heat window a thermal
    conductivity and a heat capacity. ``power_for_pi_mw`` is pi over the
    slope of the least-squares line through the origin of the phase against
    the sweep's powers.

    ``time_constant_us`` is the 1/e time of the guide's warming: the time at
    which the mean temperature rise of the region painted at the port's
    centre reaches ``1 - 1/e`` of its steady value after the heater steps
    from zero to the sweep's largest power. The heat problem is linear, so
    the cooling after the heater is switched off has the same time. It is
    the ``1 - 1/e`` crossing of a response of many poles, not the time of
    one: the slowest pole of a heater's section is longer than the crossing,
    by a third on a strip under an oxide-clad heater, so a one-pole model
    with this time matches the crossing and not the tail. It scales with the
    regions' heat capacities.

    Refused at construction, before anything is solved: a sweep with no
    power above zero, sinks at different temperatures, a section without a
    port, a port centred in the background, everything a
    :class:`~photonhub.multiphysics.HeatProblem` refuses, and a region
    without a value the solve needs (``dn_dt_per_k``, the thermal
    conductivity, the heat capacity), by its name."""

    sim: Simulation | CrossSection
    port: str | None = field(default=None, kw_only=True)
    wlen_um: float = field(kw_only=True)
    length_um: float = field(kw_only=True)
    heater: Heater = field(kw_only=True)
    sink: HeatSink | tuple[HeatSink, ...] = field(kw_only=True)

    def __post_init__(self) -> None:
        domain = self._section()
        wlen = _positive("wlen_um", self.wlen_um)
        length = _positive("length_um", self.length_um)
        if not isinstance(self.heater, Heater):
            raise TypeError(f"heater must be a Heater, got {type(self.heater).__name__}")
        powers = self.heater.power_mw if self.heater._is_sweep else (self.heater.power_mw,)
        if not any(p > 0.0 for p in powers):
            raise ValueError(f"the heater's sweep {list(powers)} mW holds no power above zero; the phase per "
                             "power needs one")
        sinks = (self.sink,) if isinstance(self.sink, HeatSink) else tuple(self.sink)
        if not sinks or any(not isinstance(s, HeatSink) for s in sinks):
            raise TypeError("sink must be a HeatSink or a list of them")
        temperatures = sorted({s.temperature_k for s in sinks})
        if len(temperatures) > 1:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the sinks are held at different temperatures, {temperatures} K; a phase shifter takes its "
                "thermo-optic reference from its sinks, so they share one temperature",
                "Hold every sink at one temperature, or solve HeatProblem and thermo_optic by hand.")
        peak = max(powers)
        problem = HeatProblem(domain, heaters=[Heater(self.heater.structure, power_mw=peak)], sinks=sinks,
                              length_um=length)
        problem._capacity()                       # every region of the window has a heat capacity
        optics = self._optics_regions(domain)
        for region in optics:
            self._dn_dt(domain, region)
        watched = self._watched_region(domain)
        set_ = object.__setattr__
        set_(self, "port", domain.port)
        set_(self, "wlen_um", wlen)
        set_(self, "length_um", length)
        set_(self, "sink", sinks[0] if len(sinks) == 1 else sinks)
        set_(self, "_prepared", {"domain": domain, "powers": tuple(powers), "sinks": sinks,
                                 "reference_k": temperatures[0], "optics": optics, "watched": watched,
                                 "problem": problem})

    # --- construction helpers ------------------------------------------------------------

    def _section(self) -> CrossSection:
        given = self.sim
        if isinstance(given, CrossSection):
            if given.port is None:
                raise MultiphysicsError(
                    "multiphysics-unsupported-input",
                    f"the cross-section is the plane {given.axis} = {given.plane_value_um:.6g} um, given without "
                    "a port; a phase shifter reads the mode of a port's section",
                    "Build the section on a port: CrossSection(sim, port=name, ...).")
            if self.port is not None and self.port != given.port:
                raise ValueError(f"port={self.port!r}, but the cross-section is the section of port {given.port!r}")
            return given
        if isinstance(given, Simulation):
            if self.port is None:
                raise ValueError("a phase shifter on a simulation needs port=, the port whose mode it reads")
            return CrossSection(given, port=self.port)
        raise TypeError(f"PhaseShifter takes a Simulation or a CrossSection, got {type(given).__name__}")

    @staticmethod
    def _optics_regions(domain) -> tuple:
        """The regions the optics sees: the background and the regions of
        the simulation's own structures; an extra structure's region is not
        among them."""
        count = len(domain.sim.structures)
        return tuple(region for region in domain.names
                     if region == BACKGROUND or any(i < count for i in domain.structures_of(region)))

    @staticmethod
    def _dn_dt(domain, region: str) -> None:
        try:
            domain.property_of(region, "dn_dt_per_k")
        except MultiphysicsError as exc:
            # thermo_optic's own rule: a background of permittivity exactly 1 is vacuum
            if not (exc.id == "multiphysics-missing-property" and region == BACKGROUND
                    and domain.sim.background.permittivity == 1.0):
                raise

    @staticmethod
    def _watched_region(domain) -> str:
        """The region painted at the port's centre: the guide whose warming
        the time constant follows."""
        params = domain.solve_params()
        # the simulation's own structures, in its stored frame, as the port's own solve paints them
        region = domain._optical_region_at(params["h_center_um"], params["v_center_um"])
        if region is None:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"port {domain.port!r} is centred in the background; the time constant follows the warming of "
                "the guide painted at the port's centre",
                "Centre the port on its guide.")
        return region

    # --- the recipe -------------------------------------------------------------------------

    def plan(self) -> tuple[PlanStep, ...]:
        """The steps the recipe runs."""
        prepared = self._prepared
        count = len(prepared["powers"])
        return (
            PlanStep("heat", "problem",
                     f"solve the steady temperature for each of the {count} power(s) of {self.heater.structure!r}"),
            PlanStep("thermo_optic", "coupling",
                     f"turn each temperature into the index change of the regions {list(prepared['optics'])}"),
            PlanStep("mode_shift", "consumer",
                     f"read the first-order change of the effective index of port {self.port!r} at "
                     f"{self.wlen_um:g} um, and its phase over {self.length_um:g} um"),
            PlanStep("time_constant", "problem",
                     f"step the heater to {max(prepared['powers']):g} mW and read the 1/e time of the warming of "
                     f"{prepared['watched']!r}"),
        )

    def to_dict(self) -> dict:
        """The recipe's record, for its hash, the version of the native core
        that solves its heat problems among it."""
        prepared = self._prepared
        return {
            "format": _RECIPE_FORMAT, "format_version": 1, "kind": "phase_shifter",
            "simulation_sha256": spec_sha256(prepared["domain"].sim),
            "domain_sha256": prepared["domain"].sha256,
            "port": self.port, "wlen_um": self.wlen_um, "length_um": self.length_um,
            "heater": {"structure": self.heater.structure, "power_mw": list(prepared["powers"])},
            "sinks": [s._record() for s in prepared["sinks"]],
            "cut_cell_rule": _heat_grid.CUT_CELL_RULE,
            "time_constant_method": _step_method(),
            "core_version": _core_version(),
        }

    def _solved(self, target, device):
        """A solve whose failed checks are kept, not raised: the recipe's own
        result carries them, and ``mp.solve`` raises with it attached."""
        try:
            return solve(target, device=device)
        except CheckFailedError as exc:
            return exc.result

    def _run(self, *, backend: str, device: str | None, output_dir):
        from ... import __version__

        prepared = self._prepared
        domain, powers = prepared["domain"], prepared["powers"]
        temperatures, shifts, checks = [], [], []
        for power in powers:
            problem = HeatProblem(domain, heaters=[Heater(self.heater.structure, power_mw=power)],
                                  sinks=prepared["sinks"], length_um=self.length_um)
            temperature = self._solved(problem, device)
            temperatures.append(temperature)
            checks.extend(temperature.checks)
            if power == 0.0:
                shifts.append(0j)
                continue
            change = thermo_optic(domain, temperature, reference_temperature_k=prepared["reference_k"],
                                  regions=prepared["optics"])
            shifts.append(mode_shift(domain, change, wlen_um=self.wlen_um))
        phase = np.array([2.0 * math.pi / self.wlen_um * self.length_um * s.real for s in shifts])
        power = np.asarray(powers, dtype=np.float64)
        heated = power > 0.0
        slope = float(np.sum(power[heated] * phase[heated]) / np.sum(power[heated] ** 2))
        line = slope * power
        largest = float(np.max(np.abs(phase)))
        departure = float(np.max(np.abs(phase - line))) / largest if largest > 0.0 else 0.0
        checks.append(Check("phase_linearity", departure, _LINEARITY_TOLERANCE, departure <= _LINEARITY_TOLERANCE,
                            f"the phase departs from its line through the origin, {slope:.9g} rad/mW, by this share "
                            "of the largest phase at most"))
        step = self._solved(_HeatStep(prepared["problem"], prepared["watched"]), device)
        checks.extend(step.checks)
        power_for_pi = math.pi / abs(slope) if slope != 0.0 else math.inf
        settings = {"wlen_um": self.wlen_um, "length_um": self.length_um,
                    "reference_temperature_k": prepared["reference_k"], "regions": list(prepared["optics"]),
                    "watched_region": prepared["watched"], "time_constant_power_mw": max(powers),
                    "linearity_tolerance": _LINEARITY_TOLERANCE, "cut_cell_rule": _heat_grid.CUT_CELL_RULE,
                    "time_constant_method": _step_method()}
        field_provenance = temperatures[0].provenance
        provenance = Provenance(
            inputs_sha256=_digest({"recipe_sha256": self.sha256,
                                   "temperature_sha256": [t.provenance.inputs_sha256 for t in temperatures],
                                   "settings": settings}),
            photonhub_version=__version__, backend=field_provenance.backend,
            backend_version=field_provenance.backend_version, settings=settings)
        ports = tuple(port.name for port in domain.sim.ports)
        result = PhaseShifterResult(
            power_mw=tuple(float(p) for p in powers),
            phase_rad=_over_power(phase, powers),
            power_for_pi_mw=power_for_pi,
            time_constant_us=step.time_constant_s * 1e6,
            temperature=tuple(temperatures),
            checks=_worst(checks),
            provenance=provenance)
        object.__setattr__(result, "_recipe", {**self.to_dict(), "optical_ports": list(ports),
                                               "recipe_sha256": self.sha256})
        return result
