"""The depletion-modulator recipe: a reverse-biased junction in a waveguide,
from its doping and contacts to V_pi L, loss, capacitance and an RC
bandwidth estimate.

``mp.solve(mod)`` solves the junction of the port's cross-section at each
bias (:class:`~photonhub.multiphysics.JunctionProblem`), turns each bias's
carriers into a change of index and absorption with the named carrier fit
(:func:`~photonhub.multiphysics.carrier_plasma`), and reads the change of the
mode's effective index to first order
(:func:`~photonhub.multiphysics.mode_shift`). The junction is reverse-bias
Poisson-Boltzmann (Boltzmann carriers, no current) over the port section's
whole window, the cladding in it solved. The junction's capacitance per
length comes from the change of its charge with bias, and the series
resistance from the neutral silicon between each contact and the junction;
their product gives an RC bandwidth. Both are estimates of the intrinsic
junction: no contact resistance, no driver impedance and no electrode or
travelling-wave model enter them. Everything runs on the host CPU.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import numpy as np

from ... import perturbation as _kit
from ...components.simulation import Simulation
from ...components.structures import Structure
from ...materials import Material
from ...spec_hash import spec_sha256
from .._errors import CheckFailedError, MultiphysicsError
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
from ..consumers import mode_shift
from ..couplings.to_optics import _carrier_band_um, carrier_plasma
from ..domain import CrossSection
from ..fields import Check, Provenance
from ..junction import Doping, JunctionProblem, _JunctionResult, _SeriesResistance
from ..models import DeviceModel
from ..solve import PlanStep, _core_version, _Recipe, solve

if TYPE_CHECKING:
    import xarray

__all__ = ["DepletionModulator"]

_RECIPE_FORMAT = "photonhub-multiphysics-recipe"
_RESULT_FORMAT = "photonhub-depletion-modulator-result"
_RESULT_VERSION = 1
# dB per neper of power: 10 log10(e)
_DB_PER_NEPER = 10.0 / math.log(10.0)
_MOBILITIES = ("electron_mobility_cm2_per_v_s", "hole_mobility_cm2_per_v_s")
# two biases this close are one bias (volts)
_SAME_V = 1e-9


def _over_bias(values, name: str, unit: str, at) -> xarray.DataArray:
    """``values`` over the bias ``at``, a labelled array with the coordinate
    ``bias_v`` in volts."""
    import xarray as xr

    return xr.DataArray(np.asarray(values), dims=("bias_v",),
                        coords={"bias_v": ("bias_v", np.asarray(at, dtype=np.float64), {"units": "V"})},
                        name=name, attrs={"units": unit} if unit else {})


@dataclass(frozen=True, eq=False)
class DepletionModulator(_Recipe):
    """A carrier-depletion modulator: the reverse-biased junction in the
    cross-section of ``port``, read on the port's mode at ``wlen_um``.

    ``sim`` is a simulation, with ``port`` naming the port whose section and
    mode the recipe reads; or a :class:`~photonhub.multiphysics.CrossSection`
    of one, on a port (``port`` then unset or the section's own), which
    fixes what the simulation does not: the window the junction is solved
    over, and so the cladding it holds, the contacts the optics never sees
    and the materials of regions the simulation does not know. ``extra``
    and ``materials`` are those of the cross-section the recipe builds on a
    simulation: the contacts the optics does not see go in ``extra``; the
    semiconductor's intrinsic density and mobilities, and the static
    permittivity of the semiconductor and of every insulator the section
    holds, come with their materials. A cross-section carries its own, so
    with one they stay unset.

    ``doping``, ``contacts``, ``bias_v``, ``temperature_k`` and ``cell_um``
    are those of :class:`~photonhub.multiphysics.JunctionProblem`;
    ``bias_v`` must hold 0 V, the reference of the phase. ``carrier_model``
    names the carrier-plasma fit (required: it moves the answer). ``mode``
    is a label such as ``"TE0"``, the port's own by default. ``regions``
    names the regions whose carriers the readout reads; ``None`` reads every
    semiconductor region whose material carries the model. That default
    also reads the carriers a reverse bias takes from the faces of a slab
    beside a rib, where the cladding's field reaches, which lowers V_pi L
    against the rib's carriers alone and adds to the loss.

    The model: reverse-bias Poisson-Boltzmann, Boltzmann carriers with each
    carrier's level at its contact's voltage and no current, so forward
    bias is out of reach. The section's window is the junction's domain:
    the cladding it holds is solved as an insulator, and its outer faces
    carry no normal displacement. The cladding's field pushes the depletion
    edge out at the semiconductor's faces, so solving it lowers V_pi L
    against a junction whose faces carry no field, and the fringe through
    it adds to the capacitance, which grows with the cladding's extent. On
    a simulation the window is the simulation's own extent, which its
    domain fit sets from the optical mesh: the cladding, and so the
    capacitance, then move with the mesh, while V_pi L barely does. A
    cross-section with ``window_um`` fixes the window. The capacitance also
    holds the fringe of the contacts' metal as it is drawn, which depends
    on where and how the contacts are drawn.

    Refused at construction: everything the cross-section and the junction
    refuse; a cross-section without a port, or with ``extra`` or
    ``materials`` given to the recipe as well; a wavelength outside the
    carrier fit's band; ``bias_v`` without 0 V; a readout region that is
    not semiconductor; a semiconductor without both mobilities, which the
    series resistance needs.

    The result holds, over the bias: ``n_eff_change``, the carriers' complex
    change of the mode's effective index; ``vpi_l_v_cm`` at every nonzero
    bias, ``|V| wlen / (2 dn)`` with ``dn`` the real change from 0 V;
    ``loss_db_per_cm``, the loss the carriers add; ``capacitance_ff_per_mm``,
    the junction's small-signal capacitance, fringe through the cladding
    included; and ``rc_bandwidth_estimate_ghz``, ``1 / (2 pi R C)`` with
    the series resistance ``resistance_ohm_mm`` (resistance times length).
    The capacitance and the bandwidth are estimates of the intrinsic
    junction: no contact resistance, no driver impedance and no electrode
    or travelling-wave model enter them. The resistance counts the depleted
    part of the path as neutral silicon, uses the mobilities as given and
    moves with the junction's grid toward its converged value. The result
    draws the potential at a bias (``plot_potential``), saves and loads
    itself, and its ``to_model()`` writes the
    :class:`~photonhub.multiphysics.DeviceModel` a circuit uses, per
    length: these tables over the bias, the phase per length, the series
    resistance as its circuit, and the estimates named as such.

    A check that fails does not stop the recipe: its result carries every
    check, and ``mp.solve`` raises with that result attached. A junction
    whose solve stops short of a bias has no figures of merit: ``mp.solve``
    raises with what was solved, the junction's result at the biases it
    reached."""

    sim: Simulation | CrossSection
    port: str | None = field(default=None, kw_only=True)
    wlen_um: float = field(kw_only=True)
    doping: tuple[Doping, ...] = field(kw_only=True)
    contacts: Mapping[str, str] = field(kw_only=True)
    bias_v: tuple[float, ...] = field(kw_only=True)
    carrier_model: str = field(kw_only=True)
    mode: str | None = field(default=None, kw_only=True)
    regions: tuple[str, ...] | None = field(default=None, kw_only=True)
    extra: tuple[Structure, ...] = field(default=(), kw_only=True)
    materials: Mapping[str, Material] | None = field(default=None, kw_only=True)
    temperature_k: float = field(default=300.0, kw_only=True)
    cell_um: float | None = field(default=None, kw_only=True)
    _section: CrossSection | None = field(default=None, init=False, repr=False, compare=False)
    _junction: JunctionProblem | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.port is not None and not isinstance(self.port, str):
            raise TypeError(f"port must be the name of a port of the simulation, got {self.port!r}")
        wlen = self.wlen_um
        if isinstance(wlen, bool) or not isinstance(wlen, (int, float, np.integer, np.floating)):
            raise TypeError(f"wlen_um must be one wavelength in microns, got {wlen!r}")
        wlen = float(wlen)
        if not (math.isfinite(wlen) and wlen > 0.0):
            raise ValueError(f"wlen_um must be a positive, finite wavelength in microns, got {wlen}")
        if self.carrier_model not in _kit.CARRIER_MODELS:
            raise ValueError(f"unknown carrier model {self.carrier_model!r}; the models are "
                             f"{sorted(_kit.CARRIER_MODELS)}")
        low, high = _carrier_band_um()
        if not low <= wlen <= high:
            raise MultiphysicsError(
                "multiphysics-carrier-model-band",
                f"the carrier model {self.carrier_model!r} holds from {low} to {high} um; wlen_um is {wlen} um")
        if isinstance(self.extra, Structure):
            raise TypeError("extra takes a sequence of structures; give one structure as [structure]")
        extra = tuple(self.extra)
        section = self._section_of(extra)
        section.solve_params(self.mode)                       # a malformed label or no mode window, here
        junction = JunctionProblem(section, doping=self.doping, contacts=self.contacts, bias_v=self.bias_v,
                                   temperature_k=self.temperature_k, cell_um=self.cell_um)
        if 0.0 not in junction.bias_v:
            raise ValueError(f"bias_v must hold 0 V, the reference the phase change is read from; got "
                             f"{list(junction.bias_v)}")
        semiconductors = junction._layout.semiconductors
        if self.regions is None:
            regions = None
            reading = tuple(r for r in semiconductors
                            if self.carrier_model in section.property_of(r, "carrier_models"))
            if not reading:
                raise MultiphysicsError(
                    "multiphysics-missing-property",
                    f"no semiconductor region carries the carrier model {self.carrier_model!r}; the "
                    f"semiconductor regions are {list(semiconductors)}",
                    "Give the semiconductor a material whose carrier_models hold the model, or name the "
                    "regions to read with regions=[...].")
        else:
            if isinstance(self.regions, str):
                raise TypeError(f"regions must be a sequence of region names, not one string; write "
                                f"regions=[{self.regions!r}]")
            regions = tuple(dict.fromkeys(self.regions))
            if not regions:
                raise ValueError("regions must name at least one region, or be None")
            for region in regions:
                if region not in section.names:
                    raise MultiphysicsError(
                        "multiphysics-unknown-structure",
                        f"no region is named {region!r}; the regions are {list(section.names)}")
                if region not in semiconductors:
                    raise MultiphysicsError(
                        "multiphysics-unsupported-input",
                        f"region {region!r} is not semiconductor, so the junction gives it no carriers; the "
                        f"semiconductor regions are {list(semiconductors)}",
                        "Name semiconductor regions in regions=[...].")
        for region in semiconductors:
            for name in _MOBILITIES:
                section.property_of(region, name)               # missing: the error names both
        set_ = object.__setattr__
        set_(self, "port", section.port)
        set_(self, "wlen_um", wlen)
        set_(self, "extra", extra)
        set_(self, "doping", junction.doping)
        set_(self, "contacts", dict(junction.contacts))
        set_(self, "bias_v", junction.bias_v)
        set_(self, "regions", regions)
        set_(self, "temperature_k", junction.temperature_k)
        set_(self, "cell_um", junction.cell_um)
        set_(self, "_section", section)
        set_(self, "_junction", junction)

    def _section_of(self, extra: tuple) -> CrossSection:
        """The cross-section the recipe reads: the one given, on a port, or
        the port's section of the simulation given, with ``extra`` and
        ``materials``."""
        given = self.sim
        if isinstance(given, CrossSection):
            if given.port is None:
                raise MultiphysicsError(
                    "multiphysics-unsupported-input",
                    f"the cross-section is the plane {given.axis} = {given.plane_value_um:.6g} um, given without "
                    "a port; a depletion modulator reads the mode of a port's section",
                    "Build the section on a port: CrossSection(sim, port=name, ...).")
            if self.port is not None and self.port != given.port:
                raise ValueError(f"port={self.port!r}, but the cross-section is the section of port {given.port!r}")
            if extra or self.materials is not None:
                raise ValueError("a cross-section carries its own extra structures and materials; give them to "
                                 "CrossSection(sim, port=..., extra=[...], materials={...}), not to the recipe")
            return given
        if isinstance(given, Simulation):
            if self.port is None:
                raise ValueError("a depletion modulator on a simulation needs port=, the port whose mode it reads")
            return CrossSection(given, port=self.port, extra=extra, materials=self.materials)
        raise TypeError(f"DepletionModulator takes a ph.Simulation or a CrossSection, got {type(given).__name__}")

    def plan(self) -> tuple[PlanStep, ...]:
        """The steps the recipe runs."""
        mode = self.mode or "the port's mode"
        return (
            PlanStep("junction", "problem",
                     "solve the reverse-biased junction (Poisson-Boltzmann) from 0 V to each bias, with the "
                     "anode's charge and its change with bias"),
            PlanStep("carrier_plasma", "coupling",
                     f"turn each bias's carriers into an index and absorption change with {self.carrier_model!r}"),
            PlanStep("mode_shift", "consumer",
                     f"read the change of {mode}'s effective index at {self.wlen_um:g} um, first order"),
            PlanStep("series_resistance", "problem",
                     "the resistance of the neutral silicon from each contact to the junction; with the "
                     "capacitance, an RC bandwidth estimate"),
        )

    def to_dict(self) -> dict:
        """The recipe's record, for its hash: among it the digests of the two
        problems it solves, the junction's and the series resistance's (whose
        record names its model), and the version of the native core that
        solves them."""
        return {
            "format": _RECIPE_FORMAT, "format_version": 1, "kind": "depletion_modulator",
            "simulation_sha256": spec_sha256(self._section.sim), "port": self.port, "wlen_um": self.wlen_um,
            "junction_sha256": self._junction.sha256,
            "series_resistance_sha256": _SeriesResistance(self._junction).sha256,
            "carrier_model": self.carrier_model,
            "mode": self.mode, "regions": None if self.regions is None else list(self.regions),
            "core_version": _core_version(),
        }

    # --- the chain after the carriers --------------------------------------------------

    def _read(self, junction, resistance_ohm_m: float, resistance_checks=()) -> _DepletionModulatorResult:
        """The result from a solved junction and the series resistance per
        length (ohm m), with the checks of the resistance's solves: the
        readout of each bias's carriers, the figures of merit and the
        checks."""
        from ... import __version__

        biases = tuple(junction.bias_v)
        if biases != self.bias_v:
            raise ValueError(f"the junction was solved at {list(biases)} V, the recipe asks for {list(self.bias_v)}")
        changes = []
        for carriers in junction.carriers:
            change = carrier_plasma(self._section, carriers, model=self.carrier_model, regions=self.regions)
            changes.append(complex(mode_shift(self._section, change, wlen_um=self.wlen_um, mode=self.mode)))
        reference = changes[biases.index(0.0)]
        wlen_cm = self.wlen_um * 1e-4
        k0_per_m = 2.0 * math.pi / (self.wlen_um * 1e-6)
        rises = {v: (n - reference).real for v, n in zip(biases, changes) if v != 0.0}
        vpi_l = {v: (abs(v) * wlen_cm / (2.0 * dn) if dn > 0.0 else math.inf) for v, dn in rises.items()}
        loss = [2.0 * k0_per_m * n.imag * _DB_PER_NEPER / 100.0 for n in changes]
        capacitance_f_per_m = np.asarray(junction.capacitance_f_per_m, dtype=np.float64)
        rc_hz = 1.0 / (2.0 * math.pi * resistance_ohm_m * capacitance_f_per_m)

        nonzero = tuple(v for v in biases if v != 0.0)
        smallest = min(rises.values()) if rises else 0.0
        modulation = Check(
            "modulation", smallest, 0.0, all(dn > 0.0 for dn in rises.values()),
            "the smallest rise of the effective index from 0 V over the reverse biases; the carriers a reverse "
            "bias removes raise the index, so a rise that is not positive means V_pi L is not defined there")
        settings = {"carrier_model": self.carrier_model, "wlen_um": self.wlen_um, "mode": self.mode,
                    "regions": None if self.regions is None else list(self.regions),
                    **dict(junction.provenance.settings)}
        recipe_sha256 = self.sha256
        provenance = Provenance(recipe_sha256, __version__, junction.provenance.backend,
                                junction.provenance.backend_version, settings)
        result = _DepletionModulatorResult(
            bias_v=biases,
            n_eff_change=_over_bias(np.asarray(changes, dtype=np.complex128), "n_eff_change", "", biases),
            vpi_l_v_cm=_over_bias([vpi_l[v] for v in nonzero], "vpi_l_v_cm", "V cm", nonzero),
            loss_db_per_cm=_over_bias(loss, "loss_db_per_cm", "dB/cm", biases),
            capacitance_ff_per_mm=_over_bias(capacitance_f_per_m * 1e12, "capacitance_ff_per_mm", "fF/mm", biases),
            resistance_ohm_mm=float(resistance_ohm_m * 1e3),
            rc_bandwidth_estimate_ghz=_over_bias(rc_hz * 1e-9, "rc_bandwidth_estimate_ghz", "GHz", biases),
            junction=junction, checks=(*junction.checks, *resistance_checks, modulation), provenance=provenance)
        # what the device model needs and the result does not carry: the ports, the contacts, the conditions
        object.__setattr__(result, "_recipe", {
            **self.to_dict(), "recipe_sha256": recipe_sha256,
            "optical_ports": [port.name for port in self._section.sim.ports],
            "contacts": dict(self.contacts), "temperature_k": self.temperature_k})
        return result

    @staticmethod
    def _solved(target):
        """A solve whose failed checks are kept, not raised: the recipe's own
        result carries them, and ``mp.solve`` raises with it attached."""
        try:
            return solve(target)
        except CheckFailedError as exc:
            return exc.result

    def _run(self, *, backend: str, device: str | None, output_dir):
        if device not in (None, "cpu"):
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the depletion modulator solves on the host CPU; device={device!r} names another device",
                "Leave device unset, or pass device='cpu'.")
        try:
            junction = solve(self._junction)
        except CheckFailedError as exc:
            junction = exc.result
            if not isinstance(junction, _JunctionResult) or tuple(junction.bias_v) != self.bias_v:
                # the solve stopped short of a bias: no figure of merit, and the error holds what was solved
                raise CheckFailedError(junction, exc.failed) from None
        resistance = self._solved(_SeriesResistance(self._junction))
        return self._read(junction, resistance.resistance_ohm_m, resistance.checks)


# --- the result -----------------------------------------------------------------------------


def _junction_to_document(junction) -> dict:
    """A solved junction as plain JSON types, its fields embedded."""
    return {"bias_v": list(junction.bias_v),
            "potential": [field_to_document(f) for f in junction.potential],
            "carriers": [field_to_document(f) for f in junction.carriers],
            "anode_charge_c_per_m": [float(v) for v in junction.anode_charge_c_per_m],
            "capacitance_f_per_m": [float(v) for v in junction.capacitance_f_per_m],
            "checks": checks_to_document(junction.checks),
            "provenance": provenance_to_document(junction.provenance)}


def _junction_from_document(document) -> _JunctionResult:
    return _JunctionResult(
        tuple(float(v) for v in document["bias_v"]),
        tuple(field_from_document(f) for f in document["potential"]),
        tuple(field_from_document(f) for f in document["carriers"]),
        tuple(float(v) for v in document["anode_charge_c_per_m"]),
        tuple(float(v) for v in document["capacitance_f_per_m"]),
        checks_from_document(document["checks"]),
        provenance_from_document(document["provenance"]))


@dataclass(frozen=True, eq=False)
class _DepletionModulatorResult:
    """What a depletion modulator gives, over the bias: the carriers'
    change of the mode's effective index, V_pi L at the reverse biases, the
    loss the carriers add, the junction's capacitance and the RC bandwidth
    estimate, with the series resistance, the solved junction, every check
    and the provenance. Arrays over the bias are ``xarray.DataArray`` with
    the coordinate ``bias_v`` in volts. :meth:`plot_potential` draws the
    potential at a bias, :meth:`save` and :meth:`load` store the result,
    and :meth:`to_model` writes the device model a circuit uses."""

    bias_v: tuple[float, ...]
    n_eff_change: xarray.DataArray
    vpi_l_v_cm: xarray.DataArray
    loss_db_per_cm: xarray.DataArray
    capacitance_ff_per_mm: xarray.DataArray
    resistance_ohm_mm: float
    rc_bandwidth_estimate_ghz: xarray.DataArray
    junction: object
    checks: tuple[Check, ...]
    provenance: Provenance
    _recipe: dict | None = field(default=None, init=False, repr=False, compare=False)

    def _digest_record(self) -> dict:
        """The result's figures of merit, checks and provenance with its
        recipe's record: what the model's ``result_sha256`` digests."""

        def numbers(table):
            return np.asarray(table.values, dtype=np.float64).tolist()

        changes = np.asarray(self.n_eff_change.values, dtype=np.complex128)
        return {
            "recipe": self._recipe, "bias_v": list(self.bias_v),
            "n_eff_change": [[float(c.real), float(c.imag)] for c in changes],
            "vpi_l_v_cm": numbers(self.vpi_l_v_cm), "loss_db_per_cm": numbers(self.loss_db_per_cm),
            "capacitance_ff_per_mm": numbers(self.capacitance_ff_per_mm),
            "resistance_ohm_mm": float(self.resistance_ohm_mm),
            "rc_bandwidth_estimate_ghz": numbers(self.rc_bandwidth_estimate_ghz),
            "checks": checks_to_document(self.checks), "provenance": provenance_to_document(self.provenance),
        }

    def plot_potential(self, bias_v: float | None = None, ax=None):
        """Draw the junction's electrostatic potential at ``bias_v`` (one of
        the sweep's biases; the most reverse by default) on ``ax`` (a new
        figure without one), and return the axes."""
        biases = tuple(self.junction.bias_v)
        if bias_v is None:
            index = int(np.argmin(biases))
        else:
            matches = [i for i, v in enumerate(biases) if abs(v - float(bias_v)) <= _SAME_V]
            if not matches:
                raise ValueError(f"bias_v={bias_v!r} is not a bias of the sweep; the biases are {list(biases)} V")
            index = matches[0]
        ax = self.junction.potential[index].plot(ax=ax)
        ax.set_title(f"potential at {biases[index]:g} V")
        return ax

    def _document(self) -> dict:
        return {"format": _RESULT_FORMAT, "format_version": _RESULT_VERSION, **self._digest_record(),
                "junction": _junction_to_document(self.junction)}

    def save(self, path) -> Path:
        """Write the result to ``path`` as one JSON document (suffix
        ``.json``), the junction's fields with it; two saves are byte-equal.
        A result whose V_pi L is not defined at a bias (the ``modulation``
        check fails) holds a number a JSON document cannot carry and is
        refused."""
        path = Path(path)
        if path.suffix.lower() != ".json":
            raise ValueError(f"cannot save a depletion-modulator result to {path.name!r}: the result is one JSON "
                             "document, so the file needs the suffix .json")
        return write_json(path, self._document())

    @classmethod
    def load(cls, path) -> _DepletionModulatorResult:
        """The result :meth:`save` wrote to ``path``."""
        path = Path(path)
        document = read_json(path)
        require_format(document, _RESULT_FORMAT, (_RESULT_VERSION,), source=path.name)
        try:
            biases = tuple(float(v) for v in document["bias_v"])
            nonzero = tuple(v for v in biases if v != 0.0)
            changes = np.array([complex(re, im) for re, im in document["n_eff_change"]], dtype=np.complex128)
            result = cls(
                bias_v=biases,
                n_eff_change=_over_bias(changes, "n_eff_change", "", biases),
                vpi_l_v_cm=_over_bias(np.asarray(document["vpi_l_v_cm"], dtype=np.float64), "vpi_l_v_cm", "V cm",
                                      nonzero),
                loss_db_per_cm=_over_bias(np.asarray(document["loss_db_per_cm"], dtype=np.float64),
                                          "loss_db_per_cm", "dB/cm", biases),
                capacitance_ff_per_mm=_over_bias(np.asarray(document["capacitance_ff_per_mm"], dtype=np.float64),
                                                 "capacitance_ff_per_mm", "fF/mm", biases),
                resistance_ohm_mm=float(document["resistance_ohm_mm"]),
                rc_bandwidth_estimate_ghz=_over_bias(np.asarray(document["rc_bandwidth_estimate_ghz"],
                                                                dtype=np.float64),
                                                     "rc_bandwidth_estimate_ghz", "GHz", biases),
                junction=_junction_from_document(document["junction"]),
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
        """The device model a circuit uses, per length of the modulator.

        Its ports are the simulation's optical ports and the recipe's
        ``anode`` and ``cathode`` as electrical terminals. Its tables run
        over the bias: ``vpi_l_v_cm`` at the reverse biases;
        ``phase_rad_per_cm``, the phase the carriers' change adds per length
        from 0 V, ``2 pi Re(dn) / wlen``, which is ``pi |V| / V_pi L``;
        ``loss_db_per_cm``, the loss the carriers add; and
        ``capacitance_ff_per_mm`` and ``rc_bandwidth_estimate_ghz``. The
        circuit holds ``series_resistance_ohm_m``, the series resistance
        times length. ``validity`` holds the range of the sweep and the
        conditions it holds at (wavelength, port, mode, carrier fit, the
        regions read, temperature, the contacts' structures), and
        ``estimates`` names the figures that are estimates of the intrinsic
        junction: the capacitance, the resistance and the RC bandwidth, with
        no contact resistance, driver impedance, electrode or
        travelling-wave model. ``provenance`` holds the digests of the
        result (its figures of merit, checks and provenance), the
        simulation and the recipe; ``process_sha256`` is ``None`` until a
        process exists. Every table is real: the complex change of the
        effective index goes in as the phase per length (its real part) and
        the loss (its imaginary part).

        ``checks`` are the result's checks, all of them and in their order:
        the junction's at each bias (each detail names its bias), the series
        resistance's and ``modulation``. They are not reduced to one per
        name, as the phase shifter's are: ``modulation`` passes above its
        tolerance, the reverse of the others, so a reduction that keeps the
        largest value would keep its best value. Its own value is already
        the worst over the sweep, the smallest rise of the index.

        A sweep with no reverse bias, or a reverse bias at which the
        effective index did not rise (the ``modulation`` check), has no
        V_pi L there, and a device model holds finite numbers only: both
        are refused with :class:`ValueError`."""
        import xarray as xr

        recipe = self._recipe
        if recipe is None:
            raise ValueError("this result does not hold its recipe's record, so its ports are not known; a result "
                             "from mp.solve or from load holds it")
        reverse = [float(v) for v in self.vpi_l_v_cm.coords["bias_v"].values]
        if not reverse:
            raise ValueError("the sweep holds 0 V alone, so there is no V_pi L; a device model needs at least one "
                             "reverse bias besides 0 V")
        undefined = [v for v, value in zip(reverse, self.vpi_l_v_cm.values) if not math.isfinite(float(value))]
        if undefined:
            raise ValueError(f"V_pi L is not defined at {undefined} V, where the effective index did not rise from "
                             "0 V (the modulation check fails), and a device model holds finite numbers only")
        changes = np.asarray(self.n_eff_change.values, dtype=np.complex128)
        rise = (changes - changes[self.bias_v.index(0.0)]).real
        wlen_cm = float(recipe["wlen_um"]) * 1e-4
        phase = xr.DataArray(2.0 * math.pi * rise / wlen_cm, dims=("bias_v",),
                             coords={"bias_v": ("bias_v", np.asarray(self.bias_v, dtype=np.float64), {"units": "V"})},
                             name="phase_rad_per_cm", attrs={"units": "rad/cm"})
        text = json.dumps(self._digest_record(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        ports = [(name, "optical") for name in recipe["optical_ports"]]
        ports.extend((terminal, "electrical") for terminal in ("anode", "cathode"))
        return DeviceModel(
            kind="depletion_modulator",
            ports=tuple(ports),
            tables={"vpi_l_v_cm": self.vpi_l_v_cm, "phase_rad_per_cm": phase, "loss_db_per_cm": self.loss_db_per_cm,
                    "capacitance_ff_per_mm": self.capacitance_ff_per_mm,
                    "rc_bandwidth_estimate_ghz": self.rc_bandwidth_estimate_ghz},
            circuit={"series_resistance_ohm_m": self.resistance_ohm_mm * 1e-3},
            validity={"bias_v": [min(self.bias_v), max(self.bias_v)], "wlen_um": recipe["wlen_um"],
                      "port": recipe["port"], "mode": recipe["mode"], "carrier_model": recipe["carrier_model"],
                      "regions": recipe["regions"], "temperature_k": recipe["temperature_k"],
                      "contacts": recipe["contacts"],
                      "estimates": ["capacitance_ff_per_mm", "series_resistance_ohm_m", "rc_bandwidth_estimate_ghz"]},
            provenance={"result_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "simulation_sha256": recipe["simulation_sha256"],
                        "recipe_sha256": recipe["recipe_sha256"],
                        "inputs_sha256": self.provenance.inputs_sha256,
                        "process_sha256": None,
                        "photonhub_version": self.provenance.photonhub_version},
            checks=self.checks)
