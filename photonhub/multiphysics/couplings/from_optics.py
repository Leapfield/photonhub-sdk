"""Couplings from optics: the light a region absorbs, and the carrier pairs
it generates.

:func:`absorbed_power` reads the electric field a volume monitor recorded in
an optical run and sums the Joule power
``0.5 * sigma * cos(omega dt / 2) * |E|**2`` over the samples the solver gave
to the region. Each sample is one component of E at its own point of the
mesh, and it carries the conductivity of the last structure that contains
that point, decided exactly as the solver decides it; the conductivity is
never averaged across an interface. A sample stands for the mesh volume
around its point. ``cos(omega dt / 2)`` is the time step's factor: with it
the sum is the power the run's own flux monitors see go into the region and
not come out, on a uniform or a graded mesh.

:func:`generation_rate` turns an absorbed power density into pairs per volume
and time, one pair per absorbed photon.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import NamedTuple

import numpy as np

from ...components.grid import _geometry_axis_span, resolved_cell_counts
from ...components.structures import Medium
from ...constants import c0
from ...data import RunResult
from ...spec_hash import spec_sha256
from .._constants import PLANCK_J_S
from .._errors import MultiphysicsError
from .._regions import BACKGROUND, _extension_hosts, structure_regions
from ..fields import Field, Provenance, SampleGrid, _content_sha256

__all__ = ["absorbed_power", "generation_rate"]

_AXES = "xyz"
_E_COMPONENTS = ("Ex", "Ey", "Ez")
_POWER_DENSITY = ("absorbed_power_density", "W/m^3")
_GENERATION_RATE = ("generation_rate", "cm^-3 s^-1")
# two wavelengths closer than this share of their value are one recorded wavelength:
# the round trip between a wavelength and its frequency moves the last digits only
_WLEN_REL_TOL = 1e-9
# a sample this close to a face of the region's bounding box, as a share of the
# local cell, may be painted either way by rounding, so a monitor must hold it
_FACE_REL_TOL = 1e-9
# two bounding boxes this close, in microns, are taken to meet
_REACH_UM = 1e-9
# the shapes whose samples the sum places exactly as the solver places them,
# a face on a plane of samples included; each is measured in a solver run
# against the solver's own flux monitors
_SUPPORTED_SHAPES = "a box and an extruded polygon with vertical walls"
_SHAPE_HINT = ("Draw the absorber, and every structure listed after it that reaches it, as a box (ph.Box) "
               "or as a polygon extruded with vertical walls (ph.Polygon with sidewall_angle=0).")
# the subpixel methods under which the sum of a lossy region is measured
# against the solver's own flux monitors; with averaging off it is too
_MEASURED_SUBPIXEL_METHODS = ("volume", "tensor", "contour", "contour_diag")


def _digest(record: dict) -> str:
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- the run ----------------------------------------------------------------------

def _run_simulation(data, caller: str):
    """The simulation of the run ``data``, which the sum cannot do without:
    it gives the regions, the mesh and the absolute scale of the fields."""
    if not isinstance(data, RunResult):
        raise TypeError(f"{caller} takes the ph.RunResult of an optical run, got {type(data).__name__}")
    sim = data.simulation
    if sim is None:
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"{caller} needs the simulation the run came from, and this result has none: without "
            "it the fields are not in V/m and the regions are not known",
            "Read the result with ph.RunResult(path, simulation=sim), or keep the sim.json the "
            "runner wrote beside the result.")
    return sim


def _refuse_mirrors(sim, what: str) -> None:
    """A simulation that models part of a device behind a mirror plane: the
    samples on the plane stand for half a mesh volume and the power is the
    modeled part's, which the sum does not work out."""
    folded = [axis for a, axis in enumerate(_AXES) if sim.symmetry[a] != 0]
    walled = [axis for axis in _AXES if getattr(sim.boundaries, axis) == "pmc"]
    if folded or walled or getattr(sim, "_fold", None) is not None:
        found = []
        if folded or getattr(sim, "_fold", None) is not None:
            found.append("symmetry planes" + (f" on {', '.join(folded)}" if folded else ""))
        if walled:
            found.append(f"pmc walls on {', '.join(walled)}")
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"{what} has {' and '.join(found)}: it models part of the device behind a mirror, and "
            "the absorbed power is not read from a mirrored run in this release",
            "Run the whole device, without symmetry planes or pmc walls.")


def _refuse_unmeasured_subpixel(sim, what: str) -> None:
    """Subpixel averaging by a method under which the sum of a lossy region
    is not measured against the solver's flux monitors. The two methods with
    a full tensor are made for lossless media; with a conductivity in a
    smoothed cell the solver's update and the sum are not the same power,
    and the sum reads above the net flux."""
    if not sim.subpixel or sim.subpixel_method in _MEASURED_SUBPIXEL_METHODS:
        return
    measured = ", ".join(repr(method) for method in _MEASURED_SUBPIXEL_METHODS)
    raise MultiphysicsError(
        "multiphysics-unsupported-input",
        f"{what} smooths its interfaces with subpixel_method={sim.subpixel_method!r}; the absorbed "
        f"power is summed under the methods {measured}, and with subpixel averaging off, where the "
        "sum is measured against the solver's own flux monitors. Under this method the sum of a "
        "lossy region is not the power the run's flux monitors see absorbed",
        f"Run the simulation with one of the methods {measured} (subpixel_method='contour' is the "
        "default), or with subpixel=False.")


def _damped_poles(medium) -> list:
    """The poles of ``medium`` that absorb: a Lorentz or a Drude term with a
    linewidth."""
    found = [f"a Lorentz pole at {pole.resonance_frequency_hz:.4g} Hz with a linewidth of "
             f"{pole.linewidth_hz:.4g} Hz" for pole in medium.all_lorentz_poles() if pole.linewidth_hz > 0.0]
    found += [f"a Drude term with a linewidth of {term.linewidth_hz:.4g} Hz"
              for term in (medium.drude or ()) if term.linewidth_hz > 0.0]
    return found


def _region_names(regions) -> list:
    return [BACKGROUND, *dict.fromkeys(regions)]


def _unsupported_shape(geometry) -> str | None:
    """What ``geometry`` is, in words, when the sum cannot place its samples
    as the solver does; None for a supported shape (``_SUPPORTED_SHAPES``)."""
    kind = getattr(geometry, "type", None)
    if kind == "box":
        return None
    if kind == "polyslab":
        return None if float(geometry.sidewall_angle) == 0.0 else \
            "an extruded polygon with slanted walls (sidewall_angle)"
    return {"sphere": "a sphere", "cylinder": "a cylinder"}.get(kind, f"a shape of type {kind!r}")


def _refuse_unsupported_shapes(structures, region: str, members) -> None:
    """Every structure that can decide a sample of ``region`` must be a
    supported shape: the region's own structures, and each structure listed
    after the region's first one whose bounding box meets the region's (the
    last structure that contains a point owns it). A structure listed before
    the region, or clear of it, cannot change the sum."""
    for i in members:
        named = _unsupported_shape(structures[i].geometry)
        if named is not None:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"structure {i} of region {region!r} is {named}; the absorbed power is summed for "
                f"{_SUPPORTED_SHAPES}, the shapes whose samples are placed exactly as the solver "
                "places them when a face lies on a plane of samples",
                _SHAPE_HINT)
    spans = []
    for a in range(3):
        of_members = [_geometry_axis_span(structures[i].geometry, a) for i in members]
        spans.append((min(s[0] for s in of_members), max(s[1] for s in of_members)))
    for j in range(members[0] + 1, len(structures)):
        named = None if j in members else _unsupported_shape(structures[j].geometry)
        if named is None:
            continue
        own = [_geometry_axis_span(structures[j].geometry, a) for a in range(3)]
        if all(span is None or (span[0] <= spans[a][1] + _REACH_UM and span[1] >= spans[a][0] - _REACH_UM)
               for a, span in enumerate(own)):
            name = getattr(structures[j], "name", None)
            called = f" ({name!r})" if name else ""
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"structure {j}{called}, {named}, is listed after region {region!r} and reaches it, so "
                "it decides which samples the region keeps; the absorbed power is summed where "
                f"every such structure is one of: {_SUPPORTED_SHAPES}, the shapes whose samples are "
                "placed exactly as the solver places them when a face lies on a plane of samples",
                _SHAPE_HINT + " A structure whose bounding box stays clear of the absorber's is left "
                "alone, whatever its shape.")


def _listed(positions) -> str:
    """Structure positions in words: ``"structure 3"``, ``"structures 0 and
    2"``, ``"structures 0, 1 and 2"``."""
    positions = [str(i) for i in positions]
    if len(positions) == 1:
        return f"structure {positions[0]}"
    return f"structures {', '.join(positions[:-1])} and {positions[-1]}"


def _refuse_several_structures(sim, structures, region: str, members) -> None:
    """A region must be drawn as one structure.

    Where two structures of one medium are joined face to face, the solver's
    subpixel averaging takes them for one body: a sample on the joint that
    neither structure contains (a polygon does not hold its high edge, and a
    box's face can land one rounding step past a grid line) is then given
    the medium's conductivity. The sum places each sample by the structure
    that contains it and would leave such a sample out. The pieces a
    ``domain=`` fit adds behind a port are not counted: each starts inside
    the structure it continues, so no joint is left between them."""
    made = {position for position in _extension_hosts(sim) if structures[position].name is None}
    drawn = [i for i in members if i not in made]
    if len(drawn) <= 1:
        return
    raise MultiphysicsError(
        "multiphysics-unsupported-input",
        f"region {region!r} is made of {len(drawn)} structures ({_listed(drawn)} of the simulation); "
        "the absorbed power is summed for a region drawn as one structure. Where two structures of "
        "one medium are joined, the solver treats them as one body and can make the samples on the "
        "joint lossy although neither structure contains them, and the sum, which places each sample "
        "by the structure that contains it, would leave them out",
        f"Draw region {region!r} as one structure: a box (ph.Box), or a polygon extruded with vertical "
        "walls (ph.Polygon with sidewall_angle=0), whose outline can follow the pieces' union.")


def _solver_medium(medium) -> tuple:
    """What the solver compares when it asks whether two structures hold one
    medium: the permittivity, the conductivity, the conductor flag and the
    poles, each by value."""
    return (float(medium.permittivity), float(medium.conductivity_s_per_m), bool(medium.pec),
            tuple((pole.resonance_frequency_hz, pole.delta_eps, pole.linewidth_hz)
                  for pole in medium.all_lorentz_poles()),
            tuple((term.plasma_frequency_hz, term.linewidth_hz) for term in (medium.drude or ())))


def _refuse_same_medium_neighbour(sim, structures, region: str, members) -> None:
    """With subpixel averaging on, no structure of another region that holds
    the region's own medium may touch it: the solver joins pieces of one
    medium whatever their names, so the joint of :func:`_refuse_several_structures`
    is the same joint under two names. Bounding boxes that meet count as
    touching, which also takes a piece that overlaps the region or lies
    inside it. With averaging off the solver joins nothing: a sample that
    neither structure contains is the background's, the sum agrees, and it
    was measured to equal the net flux of such runs, so that is the second
    way out the message names, with what such a run does at the joint."""
    if not sim.subpixel:
        return
    held = {_solver_medium(structures[i].medium) for i in members}
    spans = []
    for a in range(3):
        of_members = [_geometry_axis_span(structures[i].geometry, a) for i in members]
        spans.append((min(s[0] for s in of_members), max(s[1] for s in of_members)))
    for j, other in enumerate(structures):
        if j in members or not isinstance(other.medium, Medium) or _solver_medium(other.medium) not in held:
            continue
        own = [_geometry_axis_span(other.geometry, a) for a in range(3)]
        if all(span is None or (span[0] <= spans[a][1] + _REACH_UM and span[1] >= spans[a][0] - _REACH_UM)
               for a, span in enumerate(own)):
            name = getattr(other, "name", None)
            called = f" ({name!r})" if name else ""
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"structure {j}{called} holds the medium of region {region!r} ({_listed(members)} of the "
                "simulation) and touches it. With subpixel averaging on, the solver treats joined "
                "structures of one medium as one body, whatever their names, and can make the samples "
                "on the joint lossy although neither structure contains them; the sum, which places "
                "each sample by the structure that contains it, would leave them out",
                f"Draw structure {j} and region {region!r} as one structure. Or turn subpixel averaging "
                "off for the run (subpixel=False): in the joints measured, the sum then equalled the "
                "run's net flux, and the solver left the samples on a joint that neither structure "
                "contains to the background, so such a run has a gap of one plane of samples at that "
                f"joint. If structure {j} is a piece a domain= fit added behind a port, read the result "
                "with the simulation that was built, ph.RunResult(path, simulation=sim), which knows "
                "the piece as part of its guide.")


def _absorbing_structures(sim, region: str) -> tuple:
    """The positions of the structures of ``region``, after the refusals: a
    region that does not exist, one with no conductivity, a medium whose
    loss this sum does not hold, a shape whose samples it cannot place as
    the solver does, a region drawn as several structures, and a structure
    of the region's own medium that touches it under another name."""
    if not isinstance(region, str):
        raise TypeError(f"a region is addressed by its name, a string; got {type(region).__name__}")
    structures = tuple(sim.structures)
    regions = structure_regions(sim)
    if region not in _region_names(regions):
        raise MultiphysicsError(
            "multiphysics-unknown-structure",
            f"no region is named {region!r}; the regions are {_region_names(regions)}")
    members = tuple(i for i, name in enumerate(regions) if name == region)
    for i in members:
        medium = structures[i].medium
        if not isinstance(medium, Medium):
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"structure {i} of region {region!r} holds the library material "
                f"{getattr(medium, 'name', type(medium).__name__)!r}, not a medium: its conductivity "
                "is not known until it is resolved at a wavelength",
                "Give the structure medium=material.medium(wlen_um=...), or put it in the simulation, "
                "which resolves it.")
        if medium.permittivity_data is not None:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"region {region!r} holds a medium given by a permittivity grid (permittivity_data), "
                "whose conductivity varies from point to point; the absorbed power of such a medium "
                "is not summed in this release",
                "Use a medium with one conductivity (conductivity_s_per_m) for the absorber.")
        if medium.pec:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"region {region!r} is a perfect conductor (PEC): the field inside it is zero and it "
                "absorbs nothing",
                "Use a medium with a finite conductivity (conductivity_s_per_m) for the absorber.")
        damped = _damped_poles(medium)
        if damped:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the loss of region {region!r} rides a damped pole ({'; '.join(damped)}); the "
                "absorbed power is summed from the conductivity alone, so the pole's share would "
                "be missing",
                "Use a medium whose loss is a conductivity: material.medium(wlen_um=...), or "
                "material.medium(band_um=...), which fits a lossless pole and keeps the absorption "
                "as a conductivity.")
    if not any(float(structures[i].medium.conductivity_s_per_m) > 0.0 for i in members):
        where = "the background, which carries no conductivity" if region == BACKGROUND else \
            f"region {region!r}, whose conductivity (conductivity_s_per_m) is zero"
        raise MultiphysicsError(
            "multiphysics-missing-property",
            f"the absorbed power needs a conductivity, and it was asked of {where}: such a region "
            "absorbs nothing",
            "Give the absorber a medium with conductivity_s_per_m > 0; a library material that "
            "absorbs at the wavelength gives one with material.medium(wlen_um=...).")
    _refuse_unsupported_shapes(structures, region, members)
    _refuse_several_structures(sim, structures, region, members)
    _refuse_same_medium_neighbour(sim, structures, region, members)
    return members


class _Mesh(NamedTuple):
    """The mesh of a simulation in the frame its structures are stored in,
    microns. ``nodes[a]`` holds the grid lines of axis ``a`` with the closing
    one; ``interior[a]`` is ``(first, last)``, the grid lines that bound the
    part free of absorbing layers; ``periodic[a]`` says the axis wraps.
    ``dl_um``, ``graded``, ``given`` and ``recentred`` are what the solver's
    own arithmetic needs (:meth:`solver_points`): whether the simulation is
    graded, and which axes then carry coordinates of their own."""

    nodes: tuple
    interior: tuple
    periodic: tuple
    dl_um: float
    graded: bool
    given: tuple
    recentred: tuple

    @property
    def cells(self) -> tuple:
        return tuple(len(q) - 1 for q in self.nodes)

    def points(self, a: int, half: bool) -> np.ndarray:
        """The sample points of a component along axis ``a``, one per cell:
        the middle of the cell for the component's own axis (``half``), the
        cell's low grid line otherwise."""
        q = self.nodes[a]
        return 0.5 * (q[:-1] + q[1:]) if half else q[:-1]

    def solver_points(self, a: int, half: bool) -> np.ndarray:
        """:meth:`points` in metres, formed as the solver forms them, so a
        point that lies exactly on a face of a box compares with that face
        as it does in the solver: ``(i + offset) * dl`` on a uniform mesh,
        ``q[i] + offset * (q[i + 1] - q[i])`` on a graded one, each length
        scaled to metres first. On a graded simulation an axis with
        coordinates has ``q[i]`` as given, scaled to metres; an axis without
        them is uniform and has ``q[i] = i * dl`` with ``dl`` already in
        metres, which is not always the number ``(i * dl_um) * 1e-6`` is.
        With subpixel averaging on, the solver reads a one-cell periodic
        axis at the middle of its cell for every component."""
        offset = 0.5 if half else 0.0
        count = self.cells[a]
        dl = self.dl_um * 1e-6
        if self.recentred[a]:
            return np.full(count, 0.5 * dl)
        if not self.graded:
            return (np.arange(count) + offset) * dl
        q = self.nodes[a][:-1] * 1e-6 if self.given[a] else np.arange(count) * dl
        closing = q[0] + dl if count == 1 else q[-1] + (q[-1] - q[-2])
        upper = np.append(q[1:], closing)
        return q + offset * (upper - q)

    def widths(self, a: int, half: bool) -> np.ndarray:
        """The width each sample stands for along axis ``a``, microns: the
        cell for a sample at its middle, half the two cells that meet at a
        grid line for a sample on it. The first grid line of an axis that
        does not wrap borders one cell, repeated; its samples are pinned by
        the wall."""
        dq = np.diff(self.nodes[a])
        if half:
            return dq
        below = np.roll(dq, 1)
        if not self.periodic[a]:
            below[0] = dq[0]
        return 0.5 * (dq + below)

    def inside(self, a: int, half: bool) -> np.ndarray:
        """Which samples along axis ``a`` lie in the part free of absorbing
        layers, its two bounding grid lines included."""
        first, last = self.interior[a]
        index = np.arange(self.cells[a])
        return (index >= first) & (index <= (last - 1 if half else last))


def _mesh_of(sim) -> _Mesh:
    counts = resolved_cell_counts(sim.size_um, sim.grid, sim._axis_min_cells())
    dl_um = float(sim.grid.dl_um)
    graded = getattr(sim.grid, "coords", None) is not None
    nodes, interior, periodic, given, recentred = [], [], [], [], []
    for a, axis in enumerate(_AXES):
        q = sim._axis_coords_um(a)
        given.append(q is not None)
        if q is None:
            lines = np.arange(counts[a] + 1, dtype=np.float64) * dl_um
        else:
            q = np.asarray(q, dtype=np.float64)
            lines = np.append(q, q[-1] + (q[-1] - q[-2]))
        kind = getattr(sim.boundaries, axis)
        layers = {"pml": sim.pml_num_layers, "absorber": sim.absorber_num_layers}.get(kind, 0)
        nodes.append(lines)
        interior.append((int(layers), int(counts[a] - layers)))
        periodic.append(kind in ("periodic", "bloch"))
        recentred.append(bool(sim.subpixel) and q is None and counts[a] == 1 and kind == "periodic"
                         and sim.symmetry[a] == 0)
    return _Mesh(tuple(nodes), tuple(interior), tuple(periodic), dl_um, graded, tuple(given), tuple(recentred))


def _run_mesh(data, sim) -> _Mesh:
    """The mesh of ``sim``, checked against the cell counts the run recorded."""
    mesh = _mesh_of(sim)
    recorded = (data.manifest.get("grid") or {}).get("shape")
    if recorded is not None and tuple(int(n) for n in recorded) != mesh.cells:
        raise MultiphysicsError(
            "multiphysics-grid-mismatch",
            f"the run recorded a mesh of {tuple(recorded)} cells and its simulation has "
            f"{mesh.cells}: the fields cannot be placed on the simulation's cells",
            "Read the result with the simulation that ran.")
    return mesh


# --- the monitor --------------------------------------------------------------------

def _block(entry: dict) -> tuple:
    """``(origin, shape)`` of the cells a field monitor recorded, in x, y, z
    order."""
    origin = tuple(int(i) for i in entry.get("origin_cells", (0, 0, 0)))
    shape = tuple(int(n) for n in reversed(entry["shape"][2:5]))
    return origin, shape


def _needed_cells(sim, mesh: _Mesh, members) -> list:
    """Per axis, the first and last cell index a monitor must record to hold
    every E sample of the structures ``members`` that lies in the part free of
    absorbing layers, or None when no sample does. The samples are those in
    the structures' bounding box, a little beyond its faces included."""
    needed = []
    for a in range(3):
        spans = [_geometry_axis_span(sim.structures[i].geometry, a) for i in members]
        spans = [span for span in spans if span is not None]
        if not spans:
            needed.append(None)
            continue
        low, high = min(s[0] for s in spans), max(s[1] for s in spans)
        found = []
        for half in (False, True):
            points = mesh.points(a, half)
            reach = _FACE_REL_TOL * np.diff(mesh.nodes[a])
            index = np.nonzero(mesh.inside(a, half) & (points >= low - reach) & (points <= high + reach))[0]
            found.extend(index.tolist())
        needed.append((min(found), max(found)) if found else None)
    return needed


def _recorded_wlens_um(entry: dict) -> np.ndarray:
    return c0 / np.asarray([float(f) for f in entry["freqs_hz"]], dtype=np.float64) * 1e6


def _wlen_index(entry: dict, wlen_um) -> int | None:
    """The position of ``wlen_um`` among the wavelengths the monitor recorded,
    or None."""
    wlens = _recorded_wlens_um(entry)
    close = np.nonzero(np.abs(wlens - wlen_um) <= _WLEN_REL_TOL * wlen_um)[0]
    return int(close[0]) if close.size else None


def _unfit(sim, entry: dict, needed, wlen_um) -> tuple:
    """Why the monitor of ``entry`` cannot give the absorbed power:
    ``(error id, reason)``, or None when it can."""
    components = list(entry.get("components", ()))
    missing = [c for c in _E_COMPONENTS if c not in components]
    if missing:
        return "multiphysics-missing-monitor", f"it records {components} and not {missing}"
    if any(int(s) != 1 for s in entry.get("interval_space", (1, 1, 1))):
        return ("multiphysics-unsupported-input",
                f"it records every {tuple(entry['interval_space'])} cells (interval_space): the sum "
                "needs every sample")
    declared = next((m for m in sim.monitors if getattr(m, "name", None) == entry["name"]), None)
    if getattr(declared, "apodization", None) is not None:
        return ("multiphysics-unsupported-input",
                "it is windowed in time (apodization), so its fields are not the steady-state "
                "amplitudes")
    origin, shape = _block(entry)
    short = [f"{_AXES[a]} cells {origin[a]} to {origin[a] + shape[a] - 1} where the region needs "
             f"{span[0]} to {span[1]}"
             for a, span in enumerate(needed)
             if span is not None and not (origin[a] <= span[0] and span[1] <= origin[a] + shape[a] - 1)]
    if short:
        return "multiphysics-missing-monitor", "it does not cover the region: it records " + "; ".join(short)
    if wlen_um is not None and _wlen_index(entry, wlen_um) is None:
        return ("multiphysics-missing-monitor",
                f"it records the wavelengths {_recorded_wlens_um(entry).round(6).tolist()} um, not {wlen_um:g} um")
    return None


def _field_monitor(data, sim, region: str, needed, wlen_um, monitor) -> dict:
    """The manifest entry of the field monitor to read: the one named, or
    the first that serves."""
    entries = [dict(entry) for entry in data.manifest.get("monitors", ())]
    present = [f"{entry['name']!r} ({entry.get('type')})" for entry in entries]
    at = "" if wlen_um is None else f" at {wlen_um:g} um"
    need = (f"region {region!r} needs a monitor that records Ex, Ey and Ez at every cell over the "
            f"region{at}")
    if monitor is not None:
        entry = next((e for e in entries if e["name"] == monitor), None)
        if entry is None or entry.get("type") != "field_dft":
            what = "is not in the run" if entry is None else \
                f"is a {entry.get('type')} monitor, not a frequency-domain field monitor"
            raise MultiphysicsError(
                "multiphysics-missing-monitor",
                f"the monitor {monitor!r} {what}; {need}. The monitors present: {present}")
        unfit = _unfit(sim, entry, needed, wlen_um)
        if unfit is not None:
            raise MultiphysicsError(
                unfit[0], f"the monitor {monitor!r} cannot give the absorbed power of region {region!r}"
                          f"{at}: {unfit[1]}. The monitors present: {present}",
                "Record Ex, Ey and Ez over the region at the wavelength with a volume monitor that "
                "records every cell and is not windowed in time.")
        return entry
    reasons = []
    for entry in entries:
        if entry.get("type") != "field_dft":
            continue
        unfit = _unfit(sim, entry, needed, wlen_um)
        if unfit is None:
            return entry
        reasons.append(f"{entry['name']!r}: {unfit[1]}")
    why = (" None of the field monitors serves. " + " ".join(f"{reason}." for reason in reasons)) if reasons else ""
    raise MultiphysicsError(
        "multiphysics-missing-monitor",
        f"the run has no field monitor for the absorbed power: {need}.{why} The monitors present: "
        f"{present}")


def _recorded_wavelength(entry: dict, wlen_um) -> tuple:
    """``(position, wavelength)`` of the wavelength to read from a monitor."""
    wlens = _recorded_wlens_um(entry)
    if wlen_um is None:
        if len(wlens) != 1:
            raise ValueError(
                f"the monitor {entry['name']!r} recorded {len(wlens)} wavelengths "
                f"({wlens.round(6).tolist()} um); say which one with wlen_um")
        return 0, float(wlens[0])
    return _wlen_index(entry, wlen_um), float(wlen_um)


def _checked_wlen(wlen_um, optional: bool = False):
    if wlen_um is None and optional:
        return None
    try:
        value = float(wlen_um)
    except (TypeError, ValueError):
        raise ValueError(f"wlen_um must be a wavelength in microns, got {wlen_um!r}") from None
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"wlen_um must be a positive, finite wavelength in microns, got {wlen_um!r}")
    return value


# --- the sum ------------------------------------------------------------------------

class _Samples(NamedTuple):
    """The Joule power of every E sample of one monitor at one wavelength.
    ``power[c]`` is the power of component ``c``'s samples in watts, indexed
    ``[ix, iy, iz]`` over the cells the monitor recorded, zero where the
    sample is not the region's."""

    mesh: _Mesh
    origin: tuple
    shape: tuple
    power: tuple
    monitor: str
    wlen_um: float
    field_sha256: str

    def total(self, box=None) -> float:
        """The power in watts. ``box`` gives per axis the two grid lines of a
        box: the samples inside count whole, those on a face of the box
        half, on an edge a quarter, as a closed surface of flux planes on
        those grid lines sees them."""
        total = 0.0
        for c, power in enumerate(self.power):
            weighted = power
            if box is not None:
                for a in range(3):
                    index = self.origin[a] + np.arange(self.shape[a])
                    low, high = box[a]
                    if a == c:                       # at the middle of a cell
                        weight = ((index >= low) & (index < high)).astype(np.float64)
                    else:                            # on a grid line
                        weight = ((index > low) & (index < high)) + 0.5 * ((index == low) | (index == high))
                    shape = [1, 1, 1]
                    shape[a] = -1
                    weighted = weighted * np.reshape(weight, shape)
            total += float(np.sum(weighted))
        return total


def _in_section(vertices, pu: np.ndarray, pv: np.ndarray) -> np.ndarray:
    """Which of the points ``(pu[i], pv[j])`` lie in the polygon ``vertices``,
    everything in metres, indexed ``[i, j]``: the solver's even-odd count of
    edge crossings, in its order of operations. A point on an edge falls
    where that count puts it: a polygon holds its low edges and not its high
    ones."""
    inside = np.zeros((pu.size, pv.size), dtype=bool)
    for n, (ui, vi) in enumerate(vertices):
        uj, vj = vertices[n - 1]
        straddles = (vi > pv) != (vj > pv)
        if not np.any(straddles):
            continue
        crossing = ((uj - ui) * (pv[straddles] - vi)) / (vj - vi) + ui
        inside[:, straddles] ^= pu[:, None] < crossing[None, :]
    return inside


def _painted(structures, mesh: _Mesh, c: int, origin, shape) -> np.ndarray:
    """The position of the structure that owns each sample of component
    ``c``, ``-1`` for the background, indexed ``[ix, iy, iz]``: the last
    structure that contains the sample's point.

    Each shape is tested with the solver's own comparison, in metres and in
    its order of operations, so a sample that lies exactly on a face falls
    on the side the solver put it; the paint the mode solvers use compares
    in microns and can round such a tie the other way. A box holds its six
    faces. An extruded polygon with vertical walls holds its two end caps,
    and its section is the solver's count of edge crossings
    (:func:`_in_section`). Any other shape is skipped: where it could own a
    sample of the region it was refused (:func:`_refuse_unsupported_shapes`),
    and elsewhere it cannot change the sum."""
    painted = np.full(shape, -1, dtype=np.int64)
    exact = [mesh.solver_points(a, a == c)[origin[a]:origin[a] + shape[a]] for a in range(3)]
    for position, structure in enumerate(structures):
        geometry = structure.geometry
        if _unsupported_shape(geometry) is not None:
            continue
        if geometry.type == "box":
            masks = []
            for a in range(3):
                centre, size = geometry.center_um[a] * 1e-6, geometry.size_um[a] * 1e-6
                masks.append((exact[a] >= centre - size / 2.0) & (exact[a] <= centre + size / 2.0))
            painted[np.ix_(*masks)] = position
            continue
        along = _AXES.index(geometry.axis)
        u, v = (a for a in range(3) if a != along)       # the section's axes: the lower one first
        low, high = geometry.slab_bounds_um[0] * 1e-6, geometry.slab_bounds_um[1] * 1e-6
        caps = (exact[along] >= low) & (exact[along] <= high)
        section = _in_section([(p[0] * 1e-6, p[1] * 1e-6) for p in geometry.vertices_um], exact[u], exact[v])
        held = np.moveaxis(section[:, :, None] & caps[None, None, :], (0, 1, 2), (u, v, along))
        painted[held] = position
    return painted


def _time_step_factor(data, entry: dict, index: int, wlen_um: float) -> float:
    """``cos(omega dt / 2)`` at the frequency number ``index`` of the monitor
    of ``entry``, with ``dt`` the time step of the run.

    The solver's update of a lossy cell acts on the field averaged over one
    time step, ``(E(n + 1) + E(n)) / 2``, while a monitor records E at the
    steps and H half a step later. In those recorded amplitudes the loss
    term of the discrete Ampere law carries ``sigma * cos(omega dt / 2)``,
    and the discrete Poynting identity gives: the net flux into a closed
    surface of flux monitors is the sum of
    ``0.5 * sigma * cos(omega dt / 2) * |E|**2 * volume`` inside it. A pole
    without a linewidth adds no loss."""
    freq = float(entry["freqs_hz"][index])
    dt = float(data.dt_s)
    if not (math.isfinite(freq * dt) and 0.0 <= freq * dt < 0.5):
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"the time step of the run ({dt:.6g} s) does not resolve the wavelength {wlen_um:g} um the "
            f"monitor {entry['name']!r} recorded: half a period or more passes in one step, and no "
            "absorbed power can be read there",
            "Read a wavelength the run resolves.")
    return math.cos(math.pi * freq * dt)


def _sample_powers(data, sim, mesh: _Mesh, members, entry: dict, index: int, wlen_um: float) -> _Samples:
    """``0.5 * sigma * cos(omega dt / 2) * |E|**2 * volume`` of every sample
    the monitor of ``entry`` recorded at its wavelength number ``index``."""
    name = entry["name"]
    origin, shape = _block(entry)
    recorded = data.wire(name).isel(f=index)
    factor = _time_step_factor(data, entry, index, wlen_um)
    structures = tuple(sim.structures)
    # the conductivity of each structure, zero outside the region; the last
    # entry stands for the background, which the paint marks -1
    sigma_of = np.zeros(len(structures) + 1, dtype=np.float64)
    for i in members:
        sigma_of[i] = float(structures[i].medium.conductivity_s_per_m)
    # the digest of the field read: where its samples are, then their values
    read = hashlib.sha256(json.dumps(
        {"components": list(_E_COMPONENTS), "origin_cells": list(origin), "shape": list(shape),
         "dtype": "complex128"}, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    powers = []
    for c, component in enumerate(_E_COMPONENTS):
        field = np.asarray(recorded.sel(component=component).values, dtype=np.complex128)
        field = field.transpose(2, 1, 0)                                 # recorded z, y, x
        read.update(np.ascontiguousarray(field, dtype="<c16").tobytes())
        if not np.all(np.isfinite(field)):
            reason = f" (the run was aborted: {data.abort_reason})" if data.aborted else ""
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the monitor {name!r} holds {component} values that are not finite{reason}: the run "
                "diverged, and no absorbed power can be read from it",
                "Run the simulation again with a setup that stays stable, and read that run.")
        widths = [mesh.widths(a, a == c)[origin[a]:origin[a] + shape[a]] for a in range(3)]
        inside = [mesh.inside(a, a == c)[origin[a]:origin[a] + shape[a]] for a in range(3)]
        sigma = sigma_of[_painted(structures, mesh, c, origin, shape)]
        volume = np.einsum("i,j,k->ijk", widths[0] * inside[0], widths[1] * inside[1],
                           widths[2] * inside[2]) * 1e-18
        powers.append(0.5 * factor * sigma * np.abs(field) ** 2 * volume)
    return _Samples(mesh, origin, shape, tuple(powers), name, wlen_um, read.hexdigest())


def _region_samples(data, region: str, wlen_um, monitor, caller: str = "absorbed_power") -> tuple:
    """``(simulation, samples)``: the checks and the sum of
    :func:`absorbed_power`, with the sample powers kept apart."""
    sim = _run_simulation(data, caller)
    wlen_um = _checked_wlen(wlen_um, optional=True)
    if monitor is not None and not isinstance(monitor, str):
        raise TypeError(f"monitor is the name of a field monitor, a string; got {type(monitor).__name__}")
    _refuse_mirrors(sim, "the run's simulation")
    _refuse_unmeasured_subpixel(sim, "the run's simulation")
    members = _absorbing_structures(sim, region)
    mesh = _run_mesh(data, sim)
    entry = _field_monitor(data, sim, region, _needed_cells(sim, mesh, members), wlen_um, monitor)
    index, wlen_um = _recorded_wavelength(entry, wlen_um)
    return sim, _sample_powers(data, sim, mesh, members, entry, index, wlen_um)


def _share(first: int, cells: int, origin: int, count: int, half: bool) -> np.ndarray:
    """How the samples along one axis share their power among the cells
    ``first`` to ``first + cells - 1``: a matrix ``[cell, sample]``. A sample
    at the middle of a cell gives it all; a sample on a grid line gives half
    to each of the two cells that meet there, and all of it to the one cell
    the grid holds when the other is outside."""
    share = np.zeros((cells, count), dtype=np.float64)
    for s in range(count):
        cell = origin + s - first
        if half or cell == 0:
            share[cell, s] = 1.0
        else:
            share[cell, s] = share[cell - 1, s] = 0.5
    return share


def _density(sim, samples: _Samples) -> tuple:
    """``(grid, values)``: the sample powers as a density on the
    simulation's cells, in W/m^3, with the grid in the user's frame."""
    mesh, origin, shape = samples.mesh, samples.origin, samples.shape
    first = [max(origin[a] - 1, 0) for a in range(3)]
    cells = [origin[a] + shape[a] - first[a] for a in range(3)]
    power = np.zeros(cells, dtype=np.float64)
    for c, of_component in enumerate(samples.power):
        shared = of_component
        for a in range(3):                                # one axis at a time: samples to cells
            share = _share(first[a], cells[a], origin[a], shape[a], a == c)
            shared = np.moveaxis(np.tensordot(share, shared, axes=(1, a)), 0, a)
        power += shared
    edges = [mesh.nodes[a][first[a]:first[a] + cells[a] + 1] for a in range(3)]
    volume = np.einsum("i,j,k->ijk", *(np.diff(e) for e in edges)) * 1e-18
    user = [e + float(sim.origin_um[a]) for a, e in enumerate(edges)]
    grid = SampleGrid(tuple(_AXES), tuple(0.5 * (e[:-1] + e[1:]) for e in user), edges_um=tuple(user))
    return grid, power / volume


def _power_field(sim, region: str, samples: _Samples) -> Field:
    from ... import __version__

    grid, values = _density(sim, samples)
    settings = {"region": region, "monitor": samples.monitor, "wlen_um": samples.wlen_um}
    # the inputs: the simulation that ran (it stands where a coupling on a
    # domain has the domain's digest), the field that was read, the settings
    provenance = Provenance(
        inputs_sha256=_digest({"simulation_sha256": spec_sha256(sim), "field_sha256": samples.field_sha256,
                               "settings": settings}),
        photonhub_version=__version__, backend="coupling:absorbed_power", backend_version=__version__,
        settings=settings)
    return Field(*_POWER_DENSITY, grid, values, provenance=provenance)


def absorbed_power(data, region: str, *, wlen_um: float | None = None,
                   monitor: str | None = None) -> Field:
    """The power density a region absorbs in an optical run, in W/m^3, from
    the electric field a volume monitor recorded: the sum of
    ``0.5 * sigma * cos(omega dt / 2) * |E|**2`` over the region's samples,
    each times the mesh volume it stands for.

    ``data`` is the ``ph.RunResult`` of the run, with its simulation, so the
    fields are in V/m for the sources as declared. ``region`` is a structure
    name, or ``"structure_<i>"`` for an unnamed structure. The region must
    be drawn as one structure: structures that share a name are one region,
    and a region of several structures is refused. ``monitor`` names a
    ``ph.ProfileMonitor``
    that records Ex, Ey and Ez at every cell over the region's bounding box,
    as far as that box lies clear of the absorbing boundary layers; without
    it the first monitor that does is read. ``wlen_um`` is one wavelength the
    monitor recorded, and is needed when it recorded several.

    Each recorded sample of E carries the conductivity the solver gave it:
    that of the last structure that contains the sample's own point, with no
    averaging across an interface. It counts when that structure belongs to
    the region and the point lies clear of the absorbing layers, and it
    stands for the mesh volume around its point. A point that lies exactly
    on a face is inside or outside as the solver has it: a box holds its
    faces, and an extruded polygon holds its two end caps and, of its
    outline, the low edges and not the high ones. So a box whose two faces
    lie on planes of samples holds both planes, one more than its nominal
    thickness in cells; a face between two planes of samples is unambiguous.

    ``cos(omega dt / 2)`` is the time step's factor, with ``dt`` the time
    step of the run and ``omega`` the recorded frequency, both read from
    ``data``. The solver removes energy from the field averaged over each
    time step, while its monitors record the field at the steps; at one
    frequency the two differ by this factor. With it the result is the power
    the run's own flux and port monitors account for: the net flux into a
    closed surface around the absorber equals ``result.integral()``, and the
    absorbed share is one minus what is reflected and transmitted. That flux
    counts everything lossy inside the surface, so the two are equal when
    the region is the only lossy thing there. The energy check of the
    photodetector recipe compares them in this way, over a box around the
    absorber: another lossy part inside that box, a contact or a doped
    layer near the absorber, shows in the check as a difference. Fields
    that came from no time stepping, such as exact amplitudes written into a
    result by hand, get the factor of the time step that result declares;
    their plain sum of ``0.5 * sigma * |E|**2`` is the result divided by it.

    The result follows the solver's sampling of the conductivity, which is
    read at each sample's point and is not smoothed at a boundary, also when
    subpixel averaging smooths the permittivity there. A thin absorber's
    result can therefore change with the mesh and with where its faces fall
    within a cell, although the energy accounting above holds on every run.
    One check is to refine the mesh at the absorber, or to repeat the run on
    a finer mesh, and compare. The sharper check of a thin absorber is to
    shift the absorber by part of a cell and repeat the run: two meshes can
    agree with each other while the result still moves with the placement.

    The result is on the simulation's cells, in the user's frame: each
    sample's power is shared equally among the cells that touch it, so
    ``result.integral()`` is the absorbed power in watts.

    The region's structure must be a box (``ph.Box``) or an extruded polygon
    with vertical walls (``ph.Polygon`` with ``sidewall_angle=0``), and so
    must every structure listed after it that reaches it, because the last
    structure that contains a point owns it. A region drawn as several
    structures is refused: where two pieces of one medium are joined, the
    solver takes them for one body and can make the samples on the joint
    lossy although neither piece contains them. The pieces a ``domain=``
    fit adds behind a port to continue a guide are not counted. For the
    same reason, with subpixel averaging on, a structure of another name
    that holds the region's own medium and touches the region is refused.

    With subpixel averaging on, the sum is taken under the methods
    ``"volume"``, ``"tensor"``, ``"contour"`` and ``"contour_diag"``. The
    two methods with a full tensor, ``"tensor_full"`` and
    ``"contour_full"``, are made for lossless media and are refused.

    A medium may hold lossless poles beside its conductivity, as
    ``material.medium(band_um=...)`` builds it: a pole without a linewidth
    adds no loss, and such a run was measured to close against its flux
    monitors as one with the conductivity alone does, with subpixel
    averaging off and on.

    Refused: a region with no conductivity, a medium whose loss rides a
    damped pole, a medium given by a permittivity grid, a perfect conductor,
    a region of several structures, a structure of the region's medium that
    touches it under another name, a sphere, a cylinder or a polygon with
    slanted walls as the region or listed after it and reaching it, a
    subpixel method with a full tensor, a monitor that skips cells or is
    windowed in time, a run with symmetry planes or pmc walls, a wavelength
    the run's time step does not resolve, and a run whose recorded field is
    not finite."""
    sim, samples = _region_samples(data, region, wlen_um, monitor)
    return _power_field(sim, region, samples)


def generation_rate(power: Field, wlen_um: float) -> Field:
    """The pair generation rate of an absorbed power density at ``wlen_um``,
    one pair per absorbed photon: an upper bound.

    ``power`` is an ``"absorbed_power_density"`` in W/m^3, as
    :func:`absorbed_power` gives it, and ``wlen_um`` the vacuum wavelength of
    the light it absorbed. The rate is ``power * wlen / (h * c0)``, stored in
    cm^-3 s^-1 on the same grid, with the checks of ``power``.

    A power field that says in its provenance where it was summed (the
    ``wlen_um`` setting :func:`absorbed_power` writes) takes that wavelength
    alone: another one would give each absorbed photon another energy, and
    is refused. One without that setting is read at ``wlen_um``."""
    from ... import __version__

    if not isinstance(power, Field):
        raise TypeError(f"generation_rate takes an absorbed power density as a Field, got "
                        f"{type(power).__name__}")
    wlen_um = _checked_wlen(wlen_um)
    if (power.quantity, power.unit) != _POWER_DENSITY or power.components:
        held = f"{power.quantity!r} in {power.unit!r}" + (
            f" with the components {list(power.components)}" if power.components else "")
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"generation_rate takes an {_POWER_DENSITY[0]!r} in {_POWER_DENSITY[1]!r}, and was given "
            f"{held}",
            "Pass the field absorbed_power returns.")
    if np.iscomplexobj(power.values):
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            "generation_rate was given a complex absorbed power density; an absorbed power is real",
            "Pass the field absorbed_power returns.")
    summed_at = (power.provenance.settings if power.provenance is not None else {}).get("wlen_um")
    if summed_at is not None:
        try:
            at = float(summed_at)
        except (TypeError, ValueError):
            at = math.nan
        if not (math.isfinite(at) and at > 0.0):
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the power field says it was summed at wlen_um={summed_at!r} (its provenance's "
                f"settings), which is not a wavelength, so the {wlen_um:.10g} um given cannot be checked "
                "against it",
                "Pass the field absorbed_power returns, whose provenance says where it was summed.")
        if abs(wlen_um - at) > _WLEN_REL_TOL * at:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"generation_rate was asked for {wlen_um:.10g} um, and the power field was summed at "
                f"{at:.10g} um (its provenance's wlen_um setting): the pairs per absorbed watt are those "
                "of the light that was absorbed",
                f"Pass the wavelength the power was summed at, wlen_um={at:.10g}, or the power field of "
                f"the wavelength {wlen_um:.10g} um.")
    pairs_per_joule = wlen_um * 1e-6 / (PLANCK_J_S * c0)
    values = power.values * pairs_per_joule * 1e-6                       # per m^3 to per cm^3
    settings = {"wlen_um": wlen_um}
    # the inputs: the power field's content, the digest of what it was made
    # from (which carries the simulation that ran), the settings
    provenance = Provenance(
        inputs_sha256=_digest({
            "field_sha256": _content_sha256(power.quantity, power.unit, power.grid, power.values,
                                            power.components),
            "field_inputs_sha256": power.provenance.inputs_sha256 if power.provenance is not None else "",
            "settings": settings}),
        photonhub_version=__version__, backend="coupling:generation_rate", backend_version=__version__,
        settings=settings)
    return Field(*_GENERATION_RATE, power.grid, values, checks=power.checks, provenance=provenance)
