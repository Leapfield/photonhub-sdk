"""The photodetector recipe: the optical half of a detector, from one FDTD
run.

``mp.solve(pd)`` runs the recipe's simulation through the local runner and
reads the absorbed power, the generation rate and the responsivity upper
bound, one collected pair per absorbed photon. A paid run is never started
from here: a user runs ``pd.simulation`` on the cloud and hands the result to
``pd.read``.

The recipe adds two things to the user's simulation: a field monitor over the
absorber, from which the absorbed power is summed
(:func:`~photonhub.multiphysics.absorbed_power`), and flux planes on the
faces of a box around it. The power the flux planes see go in and not come
out is the same absorbed power by another route, in the same convention, and
the two are compared in the ``energy_balance`` check.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..._compat import caller_stacklevel
from ...components.grid import _geometry_axis_span
from ...components.monitors import PowerMonitor, ProfileMonitor
from ...components.structures import Medium
from ...constants import c0
from ...spec_hash import spec_sha256
from .._constants import ELEMENTARY_CHARGE_C, PLANCK_J_S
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
from .._regions import structure_regions
from ..couplings.from_optics import (
    _E_COMPONENTS,
    _WLEN_REL_TOL,
    _absorbing_structures,
    _digest,
    _mesh_of,
    _needed_cells,
    _power_field,
    _refuse_mirrors,
    _refuse_unmeasured_subpixel,
    _region_samples,
    _run_simulation,
    generation_rate,
)
from ..fields import Check, Field, Provenance
from ..solve import PlanStep, _Recipe

if TYPE_CHECKING:
    import xarray

    from ...components.simulation import Simulation

__all__ = ["Photodetector", "PhotodetectorResult"]

_AXES = "xyz"
_RECIPE_FORMAT = "photonhub-multiphysics-recipe"
_RESULT_FORMAT = "photonhub-photodetector-result"
_RESULT_KEYS = ("absorbed_fraction", "absorbed_power_w", "incident_power_w", "responsivity_limit_a_per_w")
_SIDES = ((-1.0, "minus"), (1.0, "plus"))
# two numbers of a simulation's record closer than this share of the larger of
# them and 1 are one number: round-off of a record read back from a file, as in
# SampleGrid.same_as for a coordinate in microns, not a physical tolerance
_ROUND_OFF = 1e-9


def _wavelengths(wlen_um) -> tuple:
    """``(wavelengths, scalar)``: one wavelength given as a number, or
    several given as a sequence, in microns."""
    scalar = isinstance(wlen_um, (int, float, np.integer, np.floating)) and not isinstance(wlen_um, bool)
    try:
        wlens = (float(wlen_um),) if scalar else tuple(float(w) for w in wlen_um)
    except (TypeError, ValueError):
        raise ValueError(f"wlen_um must be a wavelength in microns, or a sequence of them; got "
                         f"{wlen_um!r}") from None
    if not wlens or any(not (math.isfinite(w) and w > 0.0) for w in wlens):
        raise ValueError(f"wlen_um must hold positive, finite wavelengths in microns; got {wlen_um!r}")
    if len(set(wlens)) != len(wlens):
        raise ValueError(f"wlen_um names a wavelength twice: {wlen_um!r}")
    return wlens, scalar


def _at(values_by_freq, wlen_um: float):
    """The value recorded at ``wlen_um`` in a ``{frequency: value}`` map, or
    None."""
    for freq, value in values_by_freq.items():
        if abs(c0 / float(freq) * 1e6 - wlen_um) <= _WLEN_REL_TOL * wlen_um:
            return float(value)
    return None


def _too_close_to_the_layers(absorber: str, axis: str, side: str, have: float, need: float,
                             margin: float) -> MultiphysicsError:
    """The refusal of an absorber whose box of the energy check does not fit
    between it and the absorbing boundary layers: a flux plane cannot stand
    on the layers' inner edge or inside them."""
    where = (f"runs into the absorbing boundary layers on the {side} side of {axis}" if have <= 0.0 else
             f"ends {have:.4g} um from the absorbing boundary layers on the {side} side of {axis}")
    return MultiphysicsError(
        "multiphysics-unsupported-input",
        f"the absorber {absorber!r} {where}, and the box of the energy check needs {need:.4g} um "
        f"there: it reaches half the longest wavelength in the background ({margin:.4g} um) beyond "
        "the absorber, and its face must lie one cell clear of the layers",
        f"Widen the simulation along {axis}, or move or shorten the absorber, so that it ends at least "
        f"{need:.4g} um before the absorbing boundary layers.")


def _source_reach(source) -> list | None:
    """Per axis, where a source lies in the frame the simulation stores it
    in, microns: a coordinate, or None for an axis it spans whole. None for
    a source whose place this does not read."""
    kind = getattr(source, "type", None)
    if kind == "point_dipole":
        return [float(c) for c in source.center_um]
    if kind in ("plane_wave", "mode_source"):
        reach = [None, None, None]
        reach[_AXES.index(source.axis)] = float(source.position_um)
        return reach
    return None


def _refuse_sources_in_the_box(sim, absorber: str, mesh, box, reach, margin: float) -> None:
    """No source may lie inside the box of the energy check, or within one
    cell of a face of it: the net flux into the box would then hold the
    power the source gives, and the balance would compare the absorbed power
    with something else. ``box`` holds per axis the two grid lines of the
    box, ``reach`` the absorber's own extent in microns.

    The driven port's launch comes first among the simulation's sources, the
    user's own after it. A launch inside the box is refused by the port's
    name, with the distance the port's plane must keep from the absorber."""
    sources = tuple(sim.sources)
    limits = []
    for a, (lo, hi) in enumerate(box):
        q = mesh.nodes[a]
        whole = lo < 0                             # a periodic axis the box fills
        limits.append(None if whole else (float(q[max(lo - 1, 0)]), float(q[min(hi + 1, mesh.cells[a])])))
    inside = []
    for index, source in enumerate(sources):
        place = _source_reach(source)
        if place is not None and all(limit is None or at is None or limit[0] < at < limit[1]
                                     for at, limit in zip(place, limits)):
            inside.append((index, place))
    if not inside:
        return
    record = getattr(sim, "_declarative", None)
    launched = len(sources) - len(getattr(record, "user_sources", None) or ())
    driven = sim.driven_port
    port = next((p for p in sim.ports if p.name == driven), None)
    of_launch = [place for index, place in inside if index < launched]
    held = (f"the box of the energy check, which reaches {margin:.4g} um (half the longest wavelength in "
            f"the background) beyond the absorber {absorber!r}")
    if not of_launch or port is None:
        index, place = inside[0]
        at = ", ".join(f"{axis} {value:.4g}" for axis, value in zip(_AXES, place) if value is not None)
        kind = str(sources[index].type).replace("_", " ")
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"a source of the simulation (source {index}, a {kind} at {at} um in the frame the "
            f"simulation stores) lies inside {held}: the net flux into the box would hold the power "
            "that source gives, not the absorbed power alone",
            f"Keep every source at least {margin:.4g} um and two cells away from the absorber.")
    # along the port's axis: how far the launch must move to stand one cell outside the box,
    # and one cell more, because a moved port snaps to the mesh
    a = _AXES.index(port.axis)
    q = mesh.nodes[a]
    lo, hi = box[a]
    low, high = reach[a]
    plane = float(port.center_um[a])
    at = [place[a] for place in of_launch]
    if plane <= 0.5 * (low + high):
        outer = max(lo - 1, 0)
        shift = max(at) - float(q[outer]) + float(q[outer + 1] - q[outer])
        now = low - plane
    else:
        outer = min(hi + 1, mesh.cells[a])
        shift = float(q[outer]) - min(at) + float(q[outer] - q[outer - 1])
        now = plane - high
    raise MultiphysicsError(
        "multiphysics-unsupported-input",
        f"the launch of the driven port {driven!r} lies inside {held}: the net flux into the box would "
        f"hold the launched power, not the absorbed power alone. The port's plane is {now:.4g} um from "
        f"the absorber along {port.axis} and must be at least {now + shift:.4g} um from it",
        f"Move port {driven!r} {shift:.4g} um or more further from the absorber along {port.axis}, or "
        "give it a longer source_offset_um, so that its launch stands outside the box.")


def _same(ours, theirs) -> bool:
    """Two records of a simulation's parts, equal but for round-off in their
    numbers."""
    if isinstance(ours, dict) and isinstance(theirs, dict):
        return ours.keys() == theirs.keys() and all(_same(ours[key], theirs[key]) for key in ours)
    if isinstance(ours, (list, tuple)) and isinstance(theirs, (list, tuple)):
        return len(ours) == len(theirs) and all(_same(a, b) for a, b in zip(ours, theirs))
    numbers = (int, float, np.integer, np.floating)
    if (isinstance(ours, numbers) and isinstance(theirs, numbers)
            and not isinstance(ours, bool) and not isinstance(theirs, bool)):
        return abs(float(ours) - float(theirs)) <= _ROUND_OFF * max(1.0, abs(float(ours)), abs(float(theirs)))
    return ours == theirs


def _shown(value) -> str:
    text = f"{value:.10g}" if isinstance(value, float) else repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _what_differs(ours: dict, theirs: dict) -> str:
    """The keys of two records that differ, with both values: the recipe's
    first, the run's second."""
    keys = [key for key in dict.fromkeys([*ours, *theirs]) if not _same(ours.get(key), theirs.get(key))]
    return ", ".join(f"{key} {_shown(ours.get(key))} in the recipe's and {_shown(theirs.get(key))} in the "
                     "run's" for key in keys)


def _medium_record(medium) -> dict:
    """What the solver reads of a medium: its permittivity, its
    conductivity, whether it is a perfect conductor, its three diagonal
    permittivities and its poles, by value."""
    if not isinstance(medium, Medium):
        return {"medium": repr(medium)}
    return {
        "permittivity": float(medium.permittivity), "conductivity_s_per_m": float(medium.conductivity_s_per_m),
        "pec": bool(medium.pec),
        "permittivity_xyz": None if medium.permittivity_xyz is None else [float(v) for v in medium.permittivity_xyz],
        "permittivity_data": medium.permittivity_data is not None,
        "lorentz_poles": [[pole.resonance_frequency_hz, pole.delta_eps, pole.linewidth_hz]
                          for pole in medium.all_lorentz_poles()],
        "drude_poles": [[term.plasma_frequency_hz, term.linewidth_hz] for term in (medium.drude or ())],
    }


def _monitor_differences(name: str, ours, theirs) -> list:
    """How the run's monitor ``name`` differs from the recipe's: in its
    record, and in the frequencies the recipe reads that it does not record.
    A monitor that records more frequencies serves."""
    if theirs is None:
        return [f"the run's simulation has no monitor {name!r}"]
    mine, other = ours.model_dump(), theirs.model_dump()
    wanted, recorded = mine.pop("freqs_hz"), other.pop("freqs_hz", None) or ()
    found = []
    differs = _what_differs(mine, other)
    if differs:
        found.append(f"the monitor {name!r}: {differs}")
    unrecorded = [f for f in wanted if not any(abs(float(r) - f) <= _ROUND_OFF * f for r in recorded)]
    if unrecorded:
        found.append(f"the monitor {name!r} does not record "
                     f"{', '.join(f'{c0 / f * 1e6:.6g} um' for f in unrecorded)}")
    return found


@dataclass(frozen=True, eq=False)
class Photodetector(_Recipe):
    """The optical half of a detector: ``absorber`` is the region that
    absorbs, ``wlen_um`` one wavelength or several, ``port`` the driven port
    (the simulation's own by default). ``balance_tolerance`` is the tolerance
    of the energy-balance check.

    ``sim`` is a simulation built with ``ports=`` and ``source=`` naming the
    port the light enters by; ``wlen_um`` holds wavelengths that port reads
    (the simulation's ``wlens_um``). The absorber is a structure name; its
    loss must be a conductivity, as ``material.medium(wlen_um=...)`` gives
    for a library material that absorbs; lossless poles beside it, as
    ``material.medium(band_um=...)`` gives them, are read too. It is drawn
    as one structure, a box (``ph.Box``) or an extruded polygon with
    vertical walls (``ph.Polygon`` with ``sidewall_angle=0``), and every
    structure listed after it that reaches it must be one of those shapes
    too. Everything that can be known here is refused at construction: an
    absorber that does not exist or has no conductivity, a medium whose loss
    rides a damped pole, an absorber drawn as several structures or touched
    by a structure of its own medium under another name, a sphere, a
    cylinder or a polygon with slanted walls as the absorber or over it, a
    subpixel method with a full tensor (``"tensor_full"``,
    ``"contour_full"``), a simulation with symmetry planes or without a
    driven port, a wavelength the port does not read, a source inside the
    box of the energy check, and an absorber too close to the absorbing
    boundary layers for that box.

    The energy check compares the power summed over the absorber with the
    net flux into a box around it. The box reaches half the longest
    wavelength in the background beyond the absorber on every side; its
    faces must lie clear of the absorbing boundary layers, and the driven
    port must stand far enough from the absorber that its launch lies
    outside the box. The flux counts everything lossy inside the box, the
    sum the absorber alone: another lossy part near the absorber, a contact
    or a doped layer, shows in the check as a difference the size of that
    part's share, which is then no fault of the run.

    The result follows the solver's sampling of the conductivity, which is
    read at points of the mesh and is not smoothed at a boundary, also when
    subpixel averaging smooths the permittivity there. A thin absorber's
    absorbed fraction can therefore change with the mesh and with where the
    absorber's faces fall within a cell. The energy balance holds on every
    such run: it tells that the run's energy is accounted for, not that the
    mesh resolves the device. One check is to refine the mesh at the
    absorber, or to repeat the run on a finer mesh, and compare the results.
    The sharper check of a thin absorber is to shift the absorber by part of
    a cell and repeat the run: two meshes can agree with each other while
    the result still moves with the placement.

    ``balance_tolerance`` defaults to 0.02, the bound the solver's numerics
    contract gives for the energy closure of a lossy scene. The two powers
    the check compares are in one convention
    (:func:`~photonhub.multiphysics.absorbed_power`), so a run whose only
    lossy part in the box is a strong absorber closes far inside that
    bound, and a smaller tolerance makes the check sharper for such a run.
    The default leaves room for what a sound run can hold besides: a weakly
    lossy part near the absorber, a weak absorber on a fine mesh, a coarse
    run that ended before it settled."""

    sim: Simulation
    absorber: str = field(kw_only=True)
    wlen_um: float | tuple[float, ...] = field(kw_only=True)
    port: str | None = field(default=None, kw_only=True)
    balance_tolerance: float = field(default=0.02, kw_only=True)
    _layout: dict | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        from ...components.simulation import Simulation

        sim = self.sim
        if not isinstance(sim, Simulation):
            raise TypeError(f"Photodetector takes a ph.Simulation, got {type(sim).__name__}")
        wlens, scalar = _wavelengths(self.wlen_um)
        try:
            tolerance = float(self.balance_tolerance)
        except (TypeError, ValueError):
            raise ValueError(f"balance_tolerance must be a positive number, got "
                             f"{self.balance_tolerance!r}") from None
        if not (math.isfinite(tolerance) and tolerance > 0.0):
            raise ValueError(f"balance_tolerance must be a positive, finite number, got "
                             f"{self.balance_tolerance!r}")
        _refuse_mirrors(sim, "the simulation")
        _refuse_unmeasured_subpixel(sim, "the simulation")
        members = _absorbing_structures(sim, self.absorber)
        driven = sim.driven_port
        if driven is None:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                "the simulation drives no port, so the incident power has no reference: the "
                "absorbed fraction is the absorbed power over the modal power launched at a "
                "driven port",
                "Build the simulation with ports=[...] and source=<the port the light enters by>.")
        monitors = sim.port_monitors
        if self.port is not None and self.port not in monitors:
            raise ValueError(f"no port named {self.port!r}; the ports are {list(monitors)}")
        if self.port is not None and self.port != driven:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"port {self.port!r} is not driven: the incident power is read at the driven port, "
                f"{driven!r}, where the launched mode is known",
                f"Leave port unset or pass port={driven!r}; to send the light in by {self.port!r}, "
                f"build the simulation with source={self.port!r}.")
        read = [c0 / float(f) * 1e6 for f in monitors[driven].field_monitor.freqs_hz]
        unread = [w for w in wlens if not any(abs(r - w) <= _WLEN_REL_TOL * w for r in read)]
        if unread:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the driven port {driven!r} does not read the wavelength(s) {unread} um; it reads "
                f"{[round(r, 9) for r in read]} um, and the incident power is known only there",
                "Use the simulation's own wavelengths, or build it with wlens_um that include these.")
        object.__setattr__(self, "wlen_um", wlens[0] if scalar else wlens)
        object.__setattr__(self, "port", driven)
        object.__setattr__(self, "balance_tolerance", tolerance)
        object.__setattr__(self, "_layout", self._plan_monitors(members, wlens))

    # --- the monitors the recipe adds ------------------------------------------------

    def _plan_monitors(self, members, wlens) -> dict:
        """The field monitor over the absorber and the flux planes of the box
        around it, on the simulation's own mesh, in the frame it stores its
        monitors in."""
        sim = self.sim
        mesh = _mesh_of(sim)
        freqs = tuple(c0 / (w * 1e-6) for w in wlens)
        taken = {getattr(m, "name", None) for m in sim.monitors}
        base, number = "photodetector", 1
        while any(isinstance(name, str) and (name == base or name.startswith(base + "_")) for name in taken):
            number += 1
            base = f"photodetector{number}"

        # the field monitor: exactly the cells that hold the absorber's E samples
        # clear of the absorbing layers, each face a quarter cell past a grid line
        needed = _needed_cells(sim, mesh, members)
        if any(span is None for span in needed):
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the absorber {self.absorber!r} lies outside the part of the simulation that is "
                "clear of the absorbing boundary layers, so none of it can be recorded",
                "Move the absorber inside the simulation, clear of the PML or absorber layers.")
        low, high = [], []
        for a, (first, last) in enumerate(needed):
            q = mesh.nodes[a]
            low.append(float(q[first] + 0.25 * (q[first + 1] - q[first])))
            high.append(float(q[last] + 0.25 * (q[last + 1] - q[last])))
        volume = ProfileMonitor(
            name=f"{base}_field", center_um=tuple(0.5 * (lo + hi) for lo, hi in zip(low, high)),
            size_um=tuple(hi - lo for lo, hi in zip(low, high)), fields=_E_COMPONENTS, freqs_hz=freqs)

        # the box: the absorber's bounding box widened by half the longest
        # wavelength in the background, where a guided field has decayed; its
        # faces are grid lines, each at least one line clear of the absorbing
        # layers, where a flux plane can stand
        margin = 0.5 * max(wlens) / math.sqrt(float(sim.background.permittivity))
        box, reach = [], []
        for a in range(3):
            q = mesh.nodes[a]
            cells = mesh.cells[a]
            spans = [_geometry_axis_span(sim.structures[i].geometry, a) for i in members]
            spans = [span for span in spans if span is not None]
            low, high = min(s[0] for s in spans), max(s[1] for s in spans)
            first, last = mesh.interior[a]
            lo = int(np.searchsorted(q, low - margin, side="right")) - 1
            hi = int(np.searchsorted(q, high + margin, side="left"))
            if mesh.periodic[a] and (lo <= 0 or hi >= cells):
                lo, hi = -1, cells                 # the whole period: what leaves by one side enters by the other
            else:
                if first > 0:                      # absorbing layers on this axis
                    for side, short, have, cell in (("low", lo < first + 1, low - q[first], q[first + 1] - q[first]),
                                                    ("high", hi > last - 1, q[last] - high, q[last] - q[last - 1])):
                        if short:
                            raise _too_close_to_the_layers(self.absorber, _AXES[a], side, float(have),
                                                           float(margin + cell), margin)
                lo, hi = max(first, lo), min(last, hi)
            box.append((lo, hi))
            reach.append((low, high))
        _refuse_sources_in_the_box(sim, self.absorber, mesh, box, reach, margin)
        faces, planes = [], []
        for a, axis in enumerate(_AXES):
            u, v = (a + 1) % 3, (a + 2) % 3        # the solver's order of a plane's two in-plane axes
            window = []
            for b in (u, v):
                q = mesh.nodes[b]
                lo, hi = max(box[b][0], 0), min(box[b][1], mesh.cells[b])
                window.append((float(0.5 * (q[lo] + q[hi])), float(q[hi] - q[lo])))
            for sign, side in _SIDES:
                line = box[a][0] if sign < 0 else box[a][1]
                if not 1 <= line <= mesh.cells[a] - 1:
                    continue                       # a wall of the simulation: nothing crosses it
                name = f"{base}_{axis}_{side}"
                planes.append(PowerMonitor(
                    name=name, axis=axis, position_um=float(mesh.nodes[a][line]), freqs_hz=freqs,
                    center_um=(window[0][0], window[1][0]), size_um=(window[0][1], window[1][1])))
                faces.append((name, sign))
        user = [(float(mesh.nodes[a][max(lo, 0)] + sim.origin_um[a]),
                 float(mesh.nodes[a][min(hi, mesh.cells[a])] + sim.origin_um[a])) for a, (lo, hi) in enumerate(box)]
        return {"volume": volume, "planes": tuple(planes), "faces": tuple(faces), "box": tuple(box),
                "box_um": tuple(user), "simulation": None}

    @property
    def simulation(self) -> Simulation:
        """``sim`` with the monitors the recipe reads added to the user's
        own."""
        layout = self._layout
        if layout["simulation"] is None:
            added = (layout["volume"], *layout["planes"])
            layout["simulation"] = self.sim.model_copy(update={"monitors": tuple(self.sim.monitors) + added})
        return layout["simulation"]

    def plan(self) -> tuple[PlanStep, ...]:
        """The steps the recipe runs."""
        return (
            PlanStep("fdtd", "run",
                     f"run the simulation with a field monitor over {self.absorber!r} and flux planes on "
                     "the box around it"),
            PlanStep("absorbed_power", "coupling",
                     f"sum 0.5 * sigma * cos(omega dt / 2) * |E|**2 over {self.absorber!r} and compare it "
                     "with the net flux into the box"),
            PlanStep("generation_rate", "coupling",
                     "turn the absorbed power density into pairs per volume and time, one pair per "
                     "absorbed photon"),
        )

    def to_dict(self) -> dict:
        """The recipe's record, for its hash."""
        wlen = self.wlen_um
        return {
            "format": _RECIPE_FORMAT, "format_version": 1, "kind": "photodetector",
            "simulation_sha256": spec_sha256(self.sim), "absorber": self.absorber,
            "wlen_um": list(wlen) if isinstance(wlen, tuple) else wlen,
            "port": self.port, "balance_tolerance": self.balance_tolerance,
        }

    # --- reading a run -----------------------------------------------------------------

    def read(self, data) -> PhotodetectorResult:
        """The result of the recipe, read from a run of :attr:`simulation`.

        A check that fails is reported as a warning here; ``mp.solve`` raises
        instead, with the result attached. A run whose recorded fields or
        fluxes are not finite cannot be read at all and is refused. So is a
        run of another simulation, one whose mesh, absorber or the monitors
        the recipe reads differ from those of :attr:`simulation`: the box of
        the energy check and the incident power are the recipe's, and the
        result would name the recipe for a run it does not describe. A
        monitor of the user's added, or a frequency more recorded, is no
        difference."""
        result = self._read(data)
        failed = [check for check in result.checks if not check.passed]
        if failed:
            parts = "; ".join(f"{c.name}: value {c.value:.6g}, tolerance {c.tolerance:.6g} ({c.detail})"
                              for c in failed)
            warnings.warn(
                f"the photodetector result has {len(failed)} failed check(s): {parts}. Read the "
                "checks before using its numbers.", UserWarning, stacklevel=caller_stacklevel())
        return result

    def _refuse_another_simulation(self, run, names) -> None:
        """A run is read as a run of :attr:`simulation`: the absorbed power
        comes from the run's own simulation, while the box of the energy
        check, the incident power and the record the provenance names are
        the recipe's. So the run's simulation must be the recipe's in what
        decides those numbers: the mesh lines along each axis and the
        absorbing layers on them, the absorber's structures and media, and
        the monitors ``names`` the recipe reads, each with its place and the
        frequencies it is read at. Round-off of a simulation read back from
        a file is not a difference; a monitor of the user's added, or more
        frequencies recorded, change nothing the recipe reads. Digests are
        not compared: a simulation with ports built again moves in the last
        digits of its wire."""
        found = []
        mine, theirs = _mesh_of(self.sim), _mesh_of(run)
        for a, axis in enumerate(_AXES):
            q, r = mine.nodes[a], theirs.nodes[a]
            if q.shape != r.shape:
                found.append(f"the mesh along {axis}: {q.size - 1} cells in the recipe's simulation and "
                             f"{r.size - 1} cells in the run's")
            elif not _same(q.tolist(), r.tolist()):
                found.append(f"the mesh along {axis}: grid lines up to {float(np.max(np.abs(q - r))):.4g} um "
                             "apart")
            elif (mine.interior[a], mine.periodic[a]) != (theirs.interior[a], theirs.periodic[a]):
                found.append(f"the boundary along {axis}: its absorbing layers or its wrap")
        own = [s for s, region in zip(self.sim.structures, structure_regions(self.sim)) if region == self.absorber]
        other = [s for s, region in zip(run.structures, structure_regions(run)) if region == self.absorber]
        if len(own) != len(other):
            found.append(f"the absorber {self.absorber!r}: {len(own)} structure(s) in the recipe's simulation "
                         f"and {len(other)} in the run's")
        else:
            for ours, its in zip(own, other):
                for part, record in (("geometry", lambda s: s.geometry.model_dump()),
                                     ("medium", lambda s: _medium_record(s.medium))):
                    differs = _what_differs(record(ours), record(its))
                    if differs:
                        found.append(f"the {part} of the absorber {self.absorber!r}: {differs}")
        declared = {getattr(m, "name", None): m for m in self.simulation.monitors}
        ran = {getattr(m, "name", None): m for m in run.monitors}
        for name in names:
            if name in declared:
                found += _monitor_differences(name, declared[name], ran.get(name))
        if found:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the run is not a run of this recipe's simulation: {'; '.join(found)}. The recipe reads "
                "the absorbed power from the run, and the box of its energy check, the incident power and "
                "the record its result names from its own simulation, so it reads only a run of that "
                "simulation",
                "Run the recipe's own simulation (Photodetector.simulation) and read that run, or build a "
                "new Photodetector on the simulation that ran.")

    def _read(self, data) -> PhotodetectorResult:
        from ... import __version__

        run = _run_simulation(data, "Photodetector.read")
        layout = self._layout
        wlens, scalar = _wavelengths(self.wlen_um)
        volume = layout["volume"].name
        names = [volume, *(name for name, _sign in layout["faces"]), self.port]
        missing = [name for name in names if name not in data]
        if missing:
            raise MultiphysicsError(
                "multiphysics-missing-monitor",
                f"the run does not hold the monitors {missing} of this recipe: its absorber "
                f"{self.absorber!r} is read from a field monitor and flux planes the recipe adds, "
                f"and the incident power from port {self.port!r}. The monitors present: "
                f"{list(data.monitor_names)}",
                "Run the recipe's own simulation (Photodetector.simulation) and read that result.")
        self._refuse_another_simulation(run, names)

        def unreadable(what: str) -> MultiphysicsError:
            reason = f" (the run was aborted: {data.abort_reason})" if data.aborted else ""
            return MultiphysicsError(
                "multiphysics-unsupported-input",
                f"{what}{reason}: the run diverged or recorded nothing, and no photodetector result "
                "can be read from it",
                "Run the simulation again with a setup that stays stable, and read that run.")

        incident_by_freq = self.sim.port_monitors[self.port].mode_power(data)
        flux = {name: {float(f): float(v) for f, v in zip(data[name].coords["f"].values, data[name].values)}
                for name, _sign in layout["faces"]}
        rows, fields, digests, balances = [], [], [], []
        for wlen in wlens:
            sim, samples = _region_samples(data, self.absorber, wlen, volume, caller="Photodetector.read")
            absorbed = samples.total()
            inside = samples.total(layout["box"])
            net = 0.0
            for name, sign in layout["faces"]:
                through = _at(flux[name], wlen)
                if through is None or not math.isfinite(through):
                    raise unreadable(f"the flux plane {name!r} holds no finite power at {wlen:g} um")
                net -= sign * through
            incident = _at(incident_by_freq, wlen)
            if incident is None or not (math.isfinite(incident) and incident > 0.0):
                raise unreadable(f"the modal power launched at port {self.port!r} at {wlen:g} um is "
                                 f"{incident!r}, not a positive number")
            fraction = absorbed / incident
            scale = max(abs(net), abs(inside))
            balances.append((abs(inside - net) / scale if scale > 0.0 else 0.0, wlen, inside, net))
            rows.append((fraction, absorbed, incident,
                         fraction * ELEMENTARY_CHARGE_C * wlen * 1e-6 / (PLANCK_J_S * c0)))
            fields.append(_power_field(sim, self.absorber, samples))
            digests.append(samples.field_sha256)

        tolerance = self.balance_tolerance
        box = ", ".join(f"{axis} {lo:.6g} to {hi:.6g}" for axis, (lo, hi) in zip(_AXES, layout["box_um"]))
        worst = max(balances)
        bound = max(rows)
        stopped = data.stop_reason or "not recorded"
        checks = (
            Check("energy_balance", worst[0], tolerance, worst[0] <= tolerance,
                  f"at {worst[1]:g} um the absorber's samples inside the box sum to {worst[2]:.6g} W and "
                  f"the net flux into the box is {worst[3]:.6g} W; the value is their difference over "
                  f"the larger of the two; the box, in um: {box}"),
            Check("absorbed_fraction_bound", bound[0], 1.0 + tolerance, bound[0] <= 1.0 + tolerance,
                  f"the largest absorbed fraction: {bound[1]:.6g} W absorbed of {bound[2]:.6g} W launched "
                  f"at port {self.port!r}; no more than all of it can be absorbed"),
            Check("run_completed", 1.0 if data.aborted else 0.0, 0.0, not data.aborted,
                  f"the run was aborted: {data.abort_reason or 'no reason recorded'}" if data.aborted
                  else f"the run ended by its own stop rule ({stopped}) after {data.steps_run} steps"),
        )
        settings = {"balance_tolerance": tolerance}
        solver = data.provenance or {}
        provenance = Provenance(
            # the inputs: the recipe (its record holds the simulation's digest),
            # the fields and the powers read from the run, the settings
            inputs_sha256=_digest({
                "recipe_sha256": self.sha256, "field_sha256": digests,
                "net_flux_w": [b[3] for b in balances], "incident_power_w": [row[2] for row in rows],
                "settings": settings}),
            photonhub_version=__version__, backend="fdtd",
            backend_version=" ".join(str(solver[key]) for key in ("solver_version", "git_sha") if solver.get(key)),
            settings=settings)
        generation = tuple(replace(generation_rate(power, wlen), checks=checks)
                           for power, wlen in zip(fields, wlens))
        columns = list(zip(*rows))
        if scalar:
            values = [float(column[0]) for column in columns]
            generation = generation[0]
        else:
            values = [_over_wavelengths(column, wlens, key) for column, key in zip(columns, _RESULT_KEYS)]
        result = PhotodetectorResult(*values, generation=generation, checks=checks, provenance=provenance)
        object.__setattr__(result, "_recipe", self.to_dict())
        return result

    def _run(self, *, backend: str, device: str | None, output_dir):
        from ... import run_local

        return self._read(run_local(self.simulation, device=device, output_dir=output_dir))


def _over_wavelengths(values, wlens, name: str):
    """Values over the wavelength, as a labelled array."""
    import xarray as xr

    units = {"absorbed_power_w": "W", "incident_power_w": "W", "responsivity_limit_a_per_w": "A/W"}
    attrs = {"units": units[name]} if name in units else {}
    return xr.DataArray(np.asarray(values, dtype=np.float64), dims=("wlen_um",),
                        coords={"wlen_um": ("wlen_um", np.asarray(wlens, dtype=np.float64), {"units": "um"})},
                        name=name, attrs=attrs)


@dataclass(frozen=True, eq=False)
class PhotodetectorResult:
    """What a detector's optical run gives: the absorbed fraction and power,
    the incident power, the responsivity upper bound, the generation rate as
    a field, the checks and the provenance. One wavelength gives numbers and
    one field; several give arrays over the wavelength and a tuple of
    fields.

    ``incident_power_w`` is the modal power launched at the driven port and
    ``absorbed_fraction`` the absorbed power over it.
    ``responsivity_limit_a_per_w`` is ``absorbed_fraction * q * wlen / (h c0)``:
    the current per watt if every absorbed photon gave one collected pair, an
    upper bound. ``generation`` is that same bound per volume, in
    cm^-3 s^-1. The checks are ``energy_balance`` (the absorbed power against
    the net flux into a box around the absorber), ``absorbed_fraction_bound``
    and ``run_completed``.

    The absorbed power is what :func:`~photonhub.multiphysics.absorbed_power`
    gives, and follows the solver's sampling of the conductivity as it does:
    for a thin absorber it can change with the mesh and with where the
    absorber's faces fall within a cell, while the energy balance holds."""

    absorbed_fraction: float | xarray.DataArray
    absorbed_power_w: float | xarray.DataArray
    incident_power_w: float | xarray.DataArray
    responsivity_limit_a_per_w: float | xarray.DataArray
    generation: Field | tuple[Field, ...]
    checks: tuple[Check, ...]
    provenance: Provenance
    _recipe: dict | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        several = not isinstance(self.generation, Field)
        generation = tuple(self.generation) if several else self.generation
        if any(not isinstance(g, Field) for g in (generation if several else (generation,))):
            raise TypeError("PhotodetectorResult.generation must be a Field, or a tuple of them")
        if several and not generation:
            raise ValueError("PhotodetectorResult.generation must hold at least one field")
        count = len(generation) if several else 1
        for name in _RESULT_KEYS:
            value = getattr(self, name)
            numbers = np.asarray(value, dtype=np.float64)
            if not np.all(np.isfinite(numbers)):
                raise ValueError(f"PhotodetectorResult.{name} must be finite")
            if several:
                if numbers.shape != (count,):
                    raise ValueError(f"PhotodetectorResult.{name} holds {numbers.shape} values for "
                                     f"{count} generation fields; several wavelengths give one value each")
            else:
                if numbers.shape != ():
                    raise ValueError(f"PhotodetectorResult.{name} must be one number beside one generation field")
                object.__setattr__(self, name, float(numbers))
        checks = tuple(self.checks)
        if any(not isinstance(check, Check) for check in checks):
            raise TypeError("PhotodetectorResult.checks must hold Check objects")
        if not isinstance(self.provenance, Provenance):
            raise TypeError("PhotodetectorResult.provenance must be a Provenance")
        object.__setattr__(self, "generation", generation)
        object.__setattr__(self, "checks", checks)

    def _wavelengths(self) -> tuple:
        """``(wavelengths, scalar)``, read from the result itself: the
        coordinate of its arrays, or the wavelength its one generation field
        was made at."""
        if isinstance(self.generation, Field):
            settings = self.generation.provenance.settings if self.generation.provenance is not None else {}
            if "wlen_um" not in settings:
                raise ValueError("this result does not say its wavelength: its generation field carries "
                                 "no provenance with a wlen_um setting")
            return (float(settings["wlen_um"]),), True
        coords = getattr(self.absorbed_fraction, "coords", None)
        if coords is not None and "wlen_um" in coords:
            return tuple(float(w) for w in np.asarray(coords["wlen_um"].values)), False
        return tuple(float(g.provenance.settings["wlen_um"]) for g in self.generation), False

    def save_generation(self, path, *, wlen_um: float | None = None) -> Path:
        """Write the generation rate to ``path`` as a field file: ``.json``
        always works, ``.h5`` or ``.hdf5`` needs the ``photonhub[hdf5]``
        extra. With several wavelengths ``wlen_um`` says which one."""
        if isinstance(self.generation, Field):
            chosen = self.generation
            if wlen_um is not None:
                own = self._wavelengths()[0][0]
                if abs(float(wlen_um) - own) > _WLEN_REL_TOL * own:
                    raise ValueError(f"this result holds the wavelength {own:g} um, not {wlen_um!r}")
        else:
            wlens = self._wavelengths()[0]
            if wlen_um is None:
                raise ValueError(f"this result holds {len(wlens)} wavelengths ({list(wlens)} um); say "
                                 "which generation field to save with wlen_um")
            match = [i for i, w in enumerate(wlens) if abs(float(wlen_um) - w) <= _WLEN_REL_TOL * w]
            if not match:
                raise ValueError(f"this result holds the wavelengths {list(wlens)} um, not {wlen_um!r}")
            chosen = self.generation[match[0]]
        return chosen.save(path)

    def save(self, path) -> Path:
        """Write the result to ``path`` as one JSON document."""
        path = Path(path)
        if path.suffix.lower() != ".json":
            raise ValueError(f"cannot save a photodetector result to {path.name!r}: the result is one "
                             "JSON document, so the file needs the suffix .json")
        wlens, scalar = self._wavelengths()
        generation = (self.generation,) if scalar else self.generation
        document = {
            "format": _RESULT_FORMAT, "format_version": 1, "recipe": self._recipe,
            "wlens_um": list(wlens), "scalar_wlen": scalar,
            "generation": [field_to_document(g) for g in generation],
            "checks": checks_to_document(self.checks),
            "provenance": provenance_to_document(self.provenance),
        }
        for name in _RESULT_KEYS:
            document[name] = np.atleast_1d(np.asarray(getattr(self, name), dtype=np.float64)).tolist()
        return write_json(path, document)

    @classmethod
    def load(cls, path) -> PhotodetectorResult:
        """The result :meth:`save` wrote to ``path``."""
        path = Path(path)
        document = read_json(path)
        require_format(document, _RESULT_FORMAT, (1,), source=path.name)
        try:
            wlens = tuple(float(w) for w in document["wlens_um"])
            scalar = bool(document["scalar_wlen"])
            generation = tuple(field_from_document(g) for g in document["generation"])
            if len(generation) != len(wlens) or (scalar and len(wlens) != 1):
                raise ValueError(f"{len(generation)} generation fields for {len(wlens)} wavelengths")
            values = []
            for name in _RESULT_KEYS:
                column = [float(v) for v in document[name]]
                if len(column) != len(wlens):
                    raise ValueError(f"{name} holds {len(column)} values for {len(wlens)} wavelengths")
                values.append(column[0] if scalar else _over_wavelengths(column, wlens, name))
            result = cls(*values, generation=generation[0] if scalar else generation,
                         checks=checks_from_document(document["checks"]),
                         provenance=provenance_from_document(document["provenance"]))
            recipe = document["recipe"]
        except MultiphysicsError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            what = f"no {exc}" if isinstance(exc, KeyError) else str(exc)
            raise MultiphysicsError(
                "multiphysics-file-format",
                f"{path.name} says it is {_RESULT_FORMAT!r} version 1 but does not hold such a result: "
                f"{what}") from exc
        object.__setattr__(result, "_recipe", recipe)
        return result
