"""The reverse-biased p-n junction of a cross-section, as Poisson-Boltzmann.

``JunctionProblem(xs, doping=[...], contacts={"anode": ..., "cathode": ...},
bias_v=[...])`` declares the junction; ``mp.solve`` solves it at each bias
and returns the potential and the carrier densities with the charge on the
contacts and the capacitance.

The model is Poisson's equation with Boltzmann carriers in the semiconductor
and none in the insulators around it,

    div(eps0 eps_s grad psi) = -q (p - n + N_D - N_A),
    n = n_i exp((psi - phi_n) / V_T),   p = n_i exp((phi_p - psi) / V_T),

with the electrons' level ``phi_n`` at the cathode's voltage and the holes'
level ``phi_p`` at the anode's, uniform. No current flows in this model, which
holds at reverse bias; forward bias needs a transport solve, which the package
does not have. At each contact the potential is held where the densities
balance the doping: the contact's metal and the semiconductor cells beside it
are held, and the core holds a held cell's value up to its face.

The semiconductor is every region whose material carries an intrinsic density
(``SemiconductorProperties.intrinsic_density_cm3``); every other region the
section's window holds, a contact's metal aside, is an insulator, solved with
no charge. Each needs a static permittivity
(``ElectricalProperties.static_permittivity``). The domain is the
cross-section's whole window, ``CrossSection(window_um=...)``: the insulators
are solved as far as it reaches, and its outer faces carry no normal
displacement. The fringing field through the insulators adds to the
capacitance and grows with the cladding the window holds, and moves the
carriers near the semiconductor's faces; a window cropped to the
semiconductor and its contacts holds no insulator and leaves those faces
without normal field. The junction has its own grid, graded around the
doping steps and refined at the semiconductor's faces that the junction
meets, with a cell edge on each bound of every structure, the contacts and
the doping geometries (so a box's faces are cell faces).

The core's terms are written in scaled units: lengths in microns, ``u = psi /
V_T``, densities over the largest doping ``n_ref``. Then

    div(K grad u) + f(u) = s,
    K = eps_s eps0 V_T / (q n_ref (1 um)^2),
    f(u) = (n_i / n_ref) (exp(u_a - u) - exp(u - u_c)),   f' < 0,
    s = (N_A - N_D) / n_ref,

with ``u_a`` and ``u_c`` the anode's and the cathode's voltages over ``V_T``.
"""

from __future__ import annotations

import math
import numbers
import re
import warnings
from dataclasses import dataclass, field
from typing import Callable, ClassVar, Mapping

import numpy as np

from .._compat import caller_stacklevel
from ..components.structures import Box, Cylinder, Polygon, Sphere
from ..constants import eps0
from ._constants import BOLTZMANN_J_PER_K, ELEMENTARY_CHARGE_C
from ._errors import CheckFailedError, MultiphysicsError
from ._regions import BACKGROUND
from .domain import CrossSection
from .fields import Check, Field, Provenance, SampleGrid
from .solve import _core_version, _Problem

__all__ = ["Doping", "JunctionProblem"]

_AXES = ("x", "y", "z")
_TERMINALS = ("anode", "cathode")
_GEOMETRIES = (Box, Sphere, Cylinder, Polygon)
_FORMAT = "photonhub-junction-problem"

# The junction's grid. Method constants, not physical ones: the finest cell is
# a quarter of the Debye length of the largest doping unless cell_um says
# otherwise; beyond the reach of the depletion region the spacing grows by
# about this ratio per cell (the cells of an interval are a whole number), up
# to this many finest cells; every interval between two face lines holds at
# least this many cells.
_DEBYE_CELLS = 4.0
_GROWTH = 1.2
_COARSEST = 32.0
_FEWEST_CELLS = 4
# The reach of the refined zone beyond the depletion width, in Debye lengths
# of the smallest doping: the majority-carrier tail has fallen by e^-6 there.
_REACH_DEBYE = 6.0
# The reach of the finest cells on each side of a face of the semiconductor
# that the junction meets, in Debye lengths of the largest doping: where the
# insulator's field bends the depletion edge.
_FACE_REACH_DEBYE = 2.0
# Two face lines closer than this are one line (round-off of a geometry given
# in another frame, far below any cell).
_SAME_LINE_UM = 1e-6
# A grid larger than this is refused: a 2-D solve that big belongs on a box.
_MOST_CELLS = 1_000_000

# Continuation in bias: the largest step, and the smallest a failing step is
# halved to before the solve gives up.
_LARGEST_STEP_V = 0.25
_SMALLEST_STEP_V = 1e-3
# The small-signal capacitance: two more solves this far either side.
_CAPACITANCE_STEP_V = 0.002

# Newton's method in the core: the most iterations of one solve, and the
# largest change of one step, in thermal voltages.
_NEWTON_ITERATIONS = 100
_NEWTON_STEP = 5.0
# The tolerance of each contact's check: the charge it holds against the
# semiconductor over the larger space charge. The residual and Gauss's law
# (the core's balance) keep the core's tolerances.
_CONTACT_TOLERANCE = 1e-3

# Boltzmann statistics hold in silicon below about this doping; above it the
# carriers are degenerate and the model is outside its range (a warning).
_BOLTZMANN_LIMIT_CM3 = 1e19
# a temperature a cited value's conditions name, such as "300 K"
_KELVIN = re.compile(r"(\d+(?:\.\d+)?)\s*K\b")

# The model, named in a problem's record (so in its digest) and in its
# result's settings: a change of model moves the answer, so it moves the
# digest too (as the insulators did, solved since the first build: V_pi L
# moved by 8 to 9 % on a rib in silica).
_MODEL = {"equation": "poisson-boltzmann", "carriers": "boltzmann, each at its contact's level",
          "bias": "reverse, no current", "insulators": "solved", "outer_faces": "no normal displacement",
          "contacts": "held where the densities balance the doping"}


def _method_record() -> dict:
    """The model and the method constants that move a junction's numbers,
    for its record and its result's settings."""
    return {"model": dict(_MODEL),
            "grid": {"debye_cells": _DEBYE_CELLS, "growth": _GROWTH, "coarsest_cells": _COARSEST,
                     "fewest_cells": _FEWEST_CELLS, "reach_debye": _REACH_DEBYE,
                     "face_reach_debye": _FACE_REACH_DEBYE, "same_line_um": _SAME_LINE_UM},
            "capacitance_step_v": _CAPACITANCE_STEP_V}


def _positive(name: str, value, *, allow_none: bool = False) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return value


@dataclass(frozen=True)
class Doping:
    """Dopants in a region: ``region`` is a region name of the domain or a
    geometry (``ph.Box``, ``ph.Polygon``, ...) drawn in the user's frame, with
    either ``donors_cm3`` or ``acceptors_cm3``, a uniform concentration.

    A doping applies only where the semiconductor is; dopings that overlap
    add, so a compensated region is two entries."""

    region: str | Box | Sphere | Cylinder | Polygon
    donors_cm3: float | None = field(default=None, kw_only=True)
    acceptors_cm3: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        region = self.region
        if isinstance(region, str):
            if not region:
                raise ValueError("Doping.region must name a region, or be a geometry")
        elif not isinstance(region, _GEOMETRIES):
            raise TypeError("Doping.region must be a region name or a geometry (ph.Box, ph.Sphere, "
                            f"ph.Cylinder or ph.Polygon), got {type(region).__name__}")
        given = [name for name in ("donors_cm3", "acceptors_cm3") if getattr(self, name) is not None]
        if len(given) != 1:
            raise ValueError("Doping takes exactly one of donors_cm3 and acceptors_cm3; a region that holds "
                             "both is two Doping entries, which add")
        object.__setattr__(self, given[0], _positive(f"Doping.{given[0]}", getattr(self, given[0])))

    @property
    def _net_cm3(self) -> float:
        """Donors less acceptors."""
        return self.donors_cm3 if self.donors_cm3 is not None else -self.acceptors_cm3

    def _record(self) -> dict:
        """The doping as plain JSON types, for the problem's record."""
        region = self.region if isinstance(self.region, str) else {
            "geometry": self.region.model_dump(mode="json")}
        return {"region": region, "donors_cm3": self.donors_cm3, "acceptors_cm3": self.acceptors_cm3}


# --- the grid -----------------------------------------------------------------------


def _merged(lines) -> np.ndarray:
    """Sorted lines, two closer than ``_SAME_LINE_UM`` counted once."""
    out = []
    for line in sorted(float(v) for v in lines):
        if not out or line - out[-1] > _SAME_LINE_UM:
            out.append(line)
    return np.array(out)


def _spacing(points: np.ndarray, steps: np.ndarray, cell: float, reach: float,
             faces: np.ndarray = np.zeros(0), face_reach: float = 0.0) -> np.ndarray:
    """The cell size wanted at ``points``: ``cell`` within ``reach`` of a
    doping step and within ``face_reach`` of a refined face, growing beyond
    by ``_GROWTH`` per cell to ``_COARSEST`` cells; the coarsest size where
    there is neither."""
    coarsest = _COARSEST * cell
    wanted = np.full(points.shape, coarsest)
    for centres, own_reach in ((steps, reach), (faces, face_reach)):
        if len(centres) == 0:
            continue
        distance = np.min(np.abs(points[:, None] - centres[None, :]), axis=1)
        beyond = np.maximum(distance - own_reach, 0.0)
        wanted = np.minimum(wanted, cell + (_GROWTH - 1.0) * beyond)
    return wanted


def _axis_edges(lines: np.ndarray, steps: np.ndarray, cell: float, reach: float,
                faces: np.ndarray = np.zeros(0), face_reach: float = 0.0) -> np.ndarray:
    """The cell edges along one axis: every line of ``lines``, and between two
    of them cells of the size :func:`_spacing` asks for, at least
    ``_FEWEST_CELLS`` of them."""
    edges = [lines[0]]
    for low, high in zip(lines[:-1], lines[1:]):
        samples = max(2001, int(math.ceil((high - low) / (0.125 * cell))) + 1)
        x = np.linspace(low, high, samples)
        density = 1.0 / _spacing(x, steps, cell, reach, faces, face_reach)
        cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(x))])
        count = max(_FEWEST_CELLS, int(math.ceil(cumulative[-1] - 1e-9)))
        inner = np.interp(np.arange(1, count) * cumulative[-1] / count, cumulative, x)
        edges.extend(inner.tolist())
        edges.append(high)
    return np.array(edges)


@dataclass(frozen=True, eq=False)
class _Layout:
    """What the problem knows before any solve: the junction's grid and, per
    cell, what is solved there (semiconductor or insulator), the
    semiconductor's material, the doping and the contacts. All per-cell
    arrays are indexed ``[h, v]`` in the order of the section's in-plane
    axes."""

    grid: SampleGrid
    active: np.ndarray                      # solved cells: semiconductor and insulator
    semiconductor: np.ndarray               # the cells that hold carriers
    owner: np.ndarray                       # the semiconductor region (index into the section's names), -1 elsewhere
    semiconductors: tuple                   # the names of the semiconductor regions
    insulators: tuple                       # the names of the insulator regions the grid holds
    eps_r: np.ndarray                       # static relative permittivity of every solved cell
    intrinsic_cm3: np.ndarray               # intrinsic density, zero off the semiconductor
    donors_cm3: np.ndarray
    acceptors_cm3: np.ndarray
    fixed: dict                             # terminal -> every cell that contact holds
    beside: dict                            # terminal -> the semiconductor cells beside its metal
    face_lines: tuple                       # per axis: the faces of the semiconductor, user frame
    cell_um: float
    temperature_k: float
    n_ref_cm3: float

    @property
    def thermal_voltage(self) -> float:
        return BOLTZMANN_J_PER_K * self.temperature_k / ELEMENTARY_CHARGE_C

    @property
    def scale(self) -> float:
        """eps0 V_T / (q n_ref (1 um)^2): K over the static permittivity."""
        return eps0 * self.thermal_voltage / (ELEMENTARY_CHARGE_C * self.n_ref_cm3 * 1e6 * 1e-12)

    @property
    def areas_um2(self) -> np.ndarray:
        dh, dv = self.grid.cell_sizes_um()
        return np.multiply.outer(dh, dv)

    @property
    def all_fixed(self) -> np.ndarray:
        return self.fixed["anode"] | self.fixed["cathode"]

    @property
    def free(self) -> np.ndarray:
        """The free cells of the semiconductor, where the space charge is."""
        return self.semiconductor & ~self.all_fixed


def _semiconductors(domain) -> dict:
    """``{region: (static permittivity, intrinsic density in cm^-3)}`` for
    every region whose material carries an intrinsic density; such a region
    must carry a static permittivity too."""
    found = {}
    for region in domain.names:
        try:
            intrinsic = domain.property_of(region, "intrinsic_density_cm3")
        except MultiphysicsError as exc:
            if exc.id != "multiphysics-missing-property":
                raise
            continue
        found[region] = (float(domain.property_of(region, "static_permittivity")), float(intrinsic))
    if not found:
        raise MultiphysicsError(
            "multiphysics-missing-property",
            f"no region of the section carries an intrinsic density (intrinsic_density_cm3), so the "
            f"junction has no semiconductor to solve; the regions are {list(domain.names)}",
            "Give the semiconductor its material with materials={region: material}, the material made "
            "with Material.with_properties(semiconductor=SemiconductorProperties(intrinsic_density_cm3=...), "
            "electrical=ElectricalProperties(static_permittivity=...)).")
    return found


def _paint_counts(domain, dopings, h_edges, v_edges, semiconductors) -> tuple:
    """Counts of paint sub-samples per cell, from the section's own paint
    (``CrossSection._paint_cells``): per region, of the semiconductor, and
    of the semiconductor inside each doping, with the number of samples per
    cell. ``h_edges`` and ``v_edges`` are in the stored frame; a doping is
    ``("region", region index)`` or ``("geometry", geometry in the user's
    frame)``."""
    geometries = [what for kind, what in dopings if kind == "geometry"]
    paint = domain._paint_cells((h_edges, v_edges), stored=True, geometries=geometries, within=semiconductors)
    region_counts = paint.counts
    semi_ids = [domain.names.index(region) for region in semiconductors]
    semi_counts = np.sum(region_counts[semi_ids], axis=0)
    doping_counts = np.zeros((len(dopings),) + semi_counts.shape, dtype=np.int64)
    drawn = iter(paint.inside)
    for d, (kind, what) in enumerate(dopings):
        if kind == "region":
            if what in semi_ids:
                doping_counts[d] = region_counts[what]
        else:
            doping_counts[d] = next(drawn)
    return region_counts, semi_counts, doping_counts, paint.samples


def _beside(mask: np.ndarray) -> np.ndarray:
    """The cells that share a face with a cell of ``mask``."""
    out = np.zeros(mask.shape, dtype=bool)
    out[1:, :] |= mask[:-1, :]
    out[:-1, :] |= mask[1:, :]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def _lay_out(problem: JunctionProblem) -> _Layout:
    """The junction's grid and what each of its cells holds. Raises every
    refusal that the inputs alone decide.

    The domain is the cross-section's whole window: the semiconductor, the
    insulators around it as far as the window reaches, and the contacts'
    metal. Its outer faces carry no normal displacement."""
    domain = problem.domain
    in_plane = domain.grid.axes
    origin = domain.frame_origin_um
    names = domain.names
    # every painted structure: its region and its in-plane bounds in the user's frame
    painted = [(names.index(region), bounds) for region, bounds, _at_plane in domain._structure_bounds()]
    semis = _semiconductors(domain)
    semi_ids = {names.index(region) for region in semis}

    for terminal, region in problem.contacts.items():
        if region in semis:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the {terminal} contact names the region {region!r}, which is semiconductor (its material "
                "carries an intrinsic density); a contact is a conductor beside the semiconductor",
                "Name the metal structure of the contact, drawn on or beside the silicon; a contact the "
                "optics does not see goes in the cross-section's extra=[...].")

    # the extent: the window; the semiconductor's own span bounds where a doping face is a step
    window = domain.window_um
    contact_ids = {names.index(region) for region in problem.contacts.values()}
    spans = [[], []]
    semi_spans = [[], []]
    for region, bounds in painted:
        for a in range(2):
            spans[a].append(bounds[a])
            if region in semi_ids:
                semi_spans[a].append(bounds[a])
    if names.index(BACKGROUND) in semi_ids:
        for a in range(2):
            semi_spans[a].append(window[a])
    extent = [tuple(window[a]) for a in range(2)]
    semi_extent = []
    for a in range(2):
        low = max(window[a][0], min(s[0] for s in semi_spans[a]))
        high = min(window[a][1], max(s[1] for s in semi_spans[a]))
        if not high > low:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the semiconductor lies outside the section's window along {in_plane[a]}",
                "Widen the cross-section's window_um to hold the junction and its contacts.")
        semi_extent.append((low, high))

    def inside(value, span):
        return span[0] + _SAME_LINE_UM < value < span[1] - _SAME_LINE_UM

    # the doping, its geometries in the stored frame, and the steps it makes in the semiconductor
    dopings, steps, doping_faces = [], [[], []], [[], []]
    for d in problem.doping:
        if isinstance(d.region, str):
            if d.region not in names:
                raise MultiphysicsError(
                    "multiphysics-unknown-structure",
                    f"a Doping names the region {d.region!r}, which the section does not hold; the regions "
                    f"are {list(names)}")
            dopings.append(("region", names.index(d.region)))
            faces = [bounds for region, bounds in painted if region == names.index(d.region)]
        else:
            dopings.append(("geometry", d.region))
            faces = [domain._drawn_bounds(d.region)]
        for bounds in faces:
            for a in range(2):
                for value in bounds[a]:
                    if inside(value, semi_extent[a]):
                        steps[a].append(value)
                        doping_faces[a].append(value)

    # the cell size and the reach of the refined zone
    concentrations = [d.donors_cm3 if d.donors_cm3 is not None else d.acceptors_cm3 for d in problem.doping]
    densest, sparsest = max(concentrations), min(concentrations)
    temperature = problem.temperature_k
    v_t = BOLTZMANN_J_PER_K * temperature / ELEMENTARY_CHARGE_C
    eps_values = [eps for eps, _ in semis.values()]
    intrinsic_values = [n for _, n in semis.values()]

    def debye_um(density_cm3, eps_r):
        return 1e6 * math.sqrt(eps_r * eps0 * v_t / (ELEMENTARY_CHARGE_C * density_cm3 * 1e6))

    cell = problem.cell_um if problem.cell_um is not None else debye_um(densest, min(eps_values)) / _DEBYE_CELLS
    built_in = v_t * math.log(max(densest ** 2 / min(intrinsic_values) ** 2, 1.0))
    swing = built_in - min(problem.bias_v)
    width = 1e6 * math.sqrt(2.0 * max(eps_values) * eps0 * swing / (ELEMENTARY_CHARGE_C * sparsest * 1e6))
    reach = width + _REACH_DEBYE * debye_um(sparsest, max(eps_values))
    face_reach = _FACE_REACH_DEBYE * debye_um(densest, min(eps_values))

    # the edges: every face line, and the graded cells between them; a face of the
    # semiconductor inside the window is refined where the junction can meet it: along an
    # axis with no doping step (the junction runs across it), or within twice the reach of one
    edges = []
    for a in range(2):
        lines = list(extent[a])
        for low, high in spans[a]:
            lines += [v for v in (low, high) if inside(v, extent[a])]
        lines += doping_faces[a]
        step_lines = _merged(steps[a])
        faces = [v for low, high in semi_spans[a] for v in (low, high) if inside(v, extent[a])]
        refined = [v for v in faces if len(step_lines) == 0 or np.min(np.abs(step_lines - v)) <= 2.0 * reach]
        edges.append(_axis_edges(_merged(lines), step_lines, cell, reach, _merged(refined), face_reach))
    count = (len(edges[0]) - 1) * (len(edges[1]) - 1)
    if count > _MOST_CELLS:
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"the junction's grid would hold {count} cells, more than {_MOST_CELLS}: cells of "
            f"{cell * 1e3:.3g} nm over the reach of the depletion region ({reach:.3g} um each side of every "
            "doping step)",
            "Give a larger cell_um, or narrow the window of the cross-section to the junction.")
    centres = tuple(0.5 * (e[:-1] + e[1:]) for e in edges)
    grid = SampleGrid(in_plane, centres, {domain.axis: domain.plane_value_um}, tuple(edges))

    # the paint: regions, the semiconductor and the doping, per cell
    offsets = [origin[_AXES.index(a)] for a in in_plane]
    region_counts, semi_counts, doping_counts, samples = _paint_counts(
        domain, dopings, edges[0] - offsets[0], edges[1] - offsets[1], tuple(semis))
    samples = float(samples)
    metal = {terminal: region_counts[names.index(problem.contacts[terminal])] / samples > 0.5
             for terminal in _TERMINALS}
    any_metal = metal["anode"] | metal["cathode"]
    semiconductor = (semi_counts / samples > 0.5) & ~any_metal
    active = ~any_metal
    if not semiconductor.any():
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"the semiconductor regions {list(semis)} hold no cell of the section's plane",
            "Check the plane of the cross-section and the structures it cuts.")
    semi_list = sorted(semi_ids)
    picked = np.argmax(np.stack([region_counts[r] for r in semi_list]), axis=0)
    owner = np.where(semiconductor, np.array(semi_list)[picked], -1)
    eps_r = np.zeros(grid.shape)
    intrinsic = np.zeros(grid.shape)
    for region, (eps, n_i) in semis.items():
        here = owner == names.index(region)
        eps_r[here], intrinsic[here] = eps, n_i
    # the insulators: every other cell that no contact holds, by the region that fills most of it
    others = [r for r in range(len(names)) if r not in semi_ids and r not in contact_ids]
    insulator = active & ~semiconductor
    insulators = []
    if insulator.any():
        majority = np.array(others)[np.argmax(np.stack([region_counts[r] for r in others]), axis=0)]
        for r in np.unique(majority[insulator]):
            region = names[int(r)]
            eps_r[insulator & (majority == r)] = float(domain.property_of(region, "static_permittivity"))
            insulators.append(region)
    donors = np.zeros(grid.shape)
    acceptors = np.zeros(grid.shape)
    held = np.maximum(semi_counts, 1)
    for d, doping in enumerate(problem.doping):
        if not doping_counts[d].any():
            where = doping.region if isinstance(doping.region, str) else "its geometry"
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the Doping of {where} covers no semiconductor of the section; a doping applies only where "
                "the semiconductor is",
                "Draw the doping over the semiconductor, at the plane of the cross-section.")
        share = np.where(semiconductor, doping_counts[d] / held, 0.0)
        if doping.donors_cm3 is not None:
            donors += doping.donors_cm3 * share
        else:
            acceptors += doping.acceptors_cm3 * share

    # the contacts: the metal and the semiconductor cells beside it
    fixed, beside = {}, {}
    for terminal in _TERMINALS:
        region = problem.contacts[terminal]
        cells = _beside(metal[terminal]) & semiconductor
        if not cells.any():
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the {terminal} contact, region {region!r}, touches no semiconductor cell of the section",
                "Draw the contact on or beside the semiconductor, at the plane of the cross-section.")
        net = donors[cells] - acceptors[cells]
        wrong = (net >= 0.0) if terminal == "anode" else (net <= 0.0)
        if np.any(wrong):
            kind, other = ("p-type", "n-type or undoped") if terminal == "anode" else ("n-type", "p-type or undoped")
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the {terminal} contact, region {region!r}, touches {other} semiconductor; the {terminal} of "
                f"a diode sits on {kind} silicon",
                "Swap the two contacts, or check the doping beside each contact.")
        beside[terminal] = cells
        fixed[terminal] = cells | metal[terminal]
    if np.any(fixed["anode"] & fixed["cathode"]):
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            "a semiconductor cell touches both contacts",
            "Keep the two contacts apart by more than one cell of the junction's grid.")

    faces = []
    for a in range(2):
        lines = [v for low, high in semi_spans[a] for v in (low, high)
                 if extent[a][0] - _SAME_LINE_UM <= v <= extent[a][1] + _SAME_LINE_UM]
        faces.append(_merged([min(max(v, extent[a][0]), extent[a][1]) for v in lines]))
    for array in (active, semiconductor, owner, eps_r, intrinsic, donors, acceptors, *fixed.values(),
                  *beside.values()):
        array.setflags(write=False)
    return _Layout(grid=grid, active=active, semiconductor=semiconductor, owner=owner,
                   semiconductors=tuple(semis), insulators=tuple(insulators), eps_r=eps_r,
                   intrinsic_cm3=intrinsic, donors_cm3=donors, acceptors_cm3=acceptors, fixed=fixed,
                   beside=beside, face_lines=tuple(faces), cell_um=float(cell), temperature_k=temperature,
                   n_ref_cm3=densest)


# --- the declared problem -------------------------------------------------------------


def _biases(value) -> tuple:
    scalar = isinstance(value, (numbers.Real, np.floating, np.integer)) and not isinstance(value, bool)
    try:
        biases = (float(value),) if scalar else tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise TypeError(f"bias_v must be a voltage or a sequence of voltages, got {value!r}") from None
    if not biases:
        raise ValueError("bias_v must hold at least one voltage")
    if any(not math.isfinite(v) for v in biases):
        raise ValueError(f"bias_v must hold finite voltages, got {value!r}")
    if len(set(biases)) != len(biases):
        raise ValueError(f"bias_v names a voltage twice: {value!r}")
    forward = [v for v in biases if v > 0.0]
    if forward:
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"bias_v holds the forward bias {forward}: in this model no current flows, which holds at "
            "reverse bias only; forward bias needs a drift-diffusion transport solve, which the package "
            "does not have",
            "Give reverse biases: the anode's voltage against the cathode, zero or negative.")
    return tuple(0.0 if v == 0.0 else v for v in biases)


def _contacts(value, names) -> dict:
    if not isinstance(value, Mapping):
        raise TypeError('contacts must map the terminals "anode" and "cathode" to region names')
    if set(value) != set(_TERMINALS):
        raise ValueError(f'contacts must name exactly the two terminals "anode" and "cathode", got '
                         f"{sorted(map(str, value))}; the anode is the contact on the p side")
    held = {}
    for terminal in _TERMINALS:
        region = value[terminal]
        if not isinstance(region, str):
            raise TypeError(f"contacts[{terminal!r}] must be a region name, got {type(region).__name__}")
        if region not in names:
            raise MultiphysicsError(
                "multiphysics-unknown-structure",
                f"the {terminal} contact names {region!r}, which is no region of the section; the regions "
                f"are {list(names)}")
        held[terminal] = region
    if held["anode"] == held["cathode"]:
        raise ValueError(f"the anode and the cathode name the same region, {held['anode']!r}")
    return held


@dataclass(frozen=True, eq=False)
class JunctionProblem(_Problem):
    """The reverse-biased junction of a cross-section, solved as
    Poisson-Boltzmann (see the module text for the model).

    ``domain`` is the :class:`CrossSection`. ``doping`` holds
    :class:`Doping` entries; ``contacts`` maps the terminals ``"anode"`` (on
    the p side) and ``"cathode"`` to the regions of their metal, structures
    of the simulation or extra structures of the section. ``bias_v`` is the
    anode's voltage against the cathode, one voltage or several, each zero
    or negative. ``temperature_k`` sets the thermal voltage; the intrinsic
    density is the material's value as given, for the temperature its
    conditions name, and a ``temperature_k`` other than that one warns
    that it is not scaled. A doping above about 1e19 cm^-3, where Boltzmann
    statistics fail in silicon, warns too. ``cell_um`` is the junction
    grid's finest cell, used
    within reach of every doping step and at the faces the junction meets;
    ``None`` takes a quarter of the Debye length of the largest doping.

    The model is reverse-bias Poisson-Boltzmann over the section's whole
    window, the insulators in it solved (see the module text): the window
    sets how much cladding the fringing field sees, and the capacitance
    follows it.

    Refused here: a forward bias; contacts other than the two terminals, or
    that touch no semiconductor, or an anode on n-type and a cathode on
    p-type silicon; a doping that covers no semiconductor; a section with no
    region whose material carries an intrinsic density; a semiconductor or
    an insulator in the window without a static permittivity (the error
    names the region and the property); a grid of more than a million
    cells.

    ``mp.solve`` reaches each bias from 0 V in steps and returns the
    potential and the carrier densities at each, on a grid of nodes with one
    on every face of the semiconductor, the charge of the anode and the
    small-signal capacitance per length, and the checks of each solve:
    ``residual`` (the core's), ``gauss_law`` (informational: the core's
    balance, the residual summed over the free cells, which holds whenever
    the residual does), and ``contact:anode`` and ``contact:cathode``: the
    charge each contact holds against the semiconductor, at most 1e-3 of
    the space charge. A contact the depletion region reaches fails its
    check, whether or not the other one is reached too. And
    ``outer_face_field``, informational: the largest field along an outer
    face of the window over the largest field anywhere, with each face's
    value and the potential's swing along it in the detail. Where a face
    cuts the cladding it should read a few hundredths at most, or the
    cladding is cut short and the answer moves with the window; a face
    through the semiconductor, in a window cropped to it, reads the
    junction's own field by design."""

    domain: CrossSection
    doping: tuple[Doping, ...] = field(kw_only=True)
    contacts: Mapping[str, str] = field(kw_only=True)
    bias_v: tuple[float, ...] = field(kw_only=True)
    temperature_k: float = field(default=300.0, kw_only=True)
    cell_um: float | None = field(default=None, kw_only=True)
    _layout: _Layout | None = field(default=None, init=False, repr=False, compare=False)

    format: ClassVar[str] = _FORMAT
    format_version: ClassVar[int] = 1

    def __post_init__(self) -> None:
        if not isinstance(self.domain, CrossSection):
            raise TypeError(f"JunctionProblem takes a CrossSection, got {type(self.domain).__name__}")
        if isinstance(self.doping, Doping):
            raise TypeError("doping takes a sequence of Doping entries; give one as [doping]")
        doping = tuple(self.doping)
        if not doping:
            raise ValueError("doping must hold at least one Doping entry")
        for index, entry in enumerate(doping):
            if not isinstance(entry, Doping):
                raise TypeError(f"doping[{index}] must be a Doping, got {type(entry).__name__}")
        object.__setattr__(self, "doping", doping)
        object.__setattr__(self, "contacts", _contacts(self.contacts, self.domain.names))
        object.__setattr__(self, "bias_v", _biases(self.bias_v))
        object.__setattr__(self, "temperature_k", _positive("temperature_k", self.temperature_k))
        object.__setattr__(self, "cell_um", _positive("cell_um", self.cell_um, allow_none=True))
        object.__setattr__(self, "_layout", _lay_out(self))
        self._warn_outside_validity()

    def _warn_outside_validity(self) -> None:
        """Warn where the inputs leave the model's range: a doping above
        which Boltzmann statistics fail, and a temperature other than the
        one a semiconductor's intrinsic density is given for (it is used as
        given, not scaled)."""
        layout = self._layout
        densest = float(max(np.max(layout.donors_cm3, initial=0.0), np.max(layout.acceptors_cm3, initial=0.0)))
        if densest > _BOLTZMANN_LIMIT_CM3:
            warnings.warn(
                f"the junction's doping reaches {densest:.3g} cm^-3, above about {_BOLTZMANN_LIMIT_CM3:.0e} cm^-3, "
                "where Boltzmann statistics hold in silicon: the carriers there are degenerate, and this model "
                "takes them as Boltzmann, so its numbers near that doping are outside its range",
                UserWarning, stacklevel=caller_stacklevel())
        for region in layout.semiconductors:
            cited = self.domain._cited_of(region, "intrinsic_density_cm3")
            found = _KELVIN.search(cited.conditions) if cited is not None else None
            if found is not None and abs(float(found.group(1)) - self.temperature_k) > 1e-9 * self.temperature_k:
                warnings.warn(
                    f"temperature_k is {self.temperature_k:g} K, but the intrinsic density of region {region!r} is "
                    f"given for {found.group(1)} K ({cited.conditions!r}); the junction uses it as given, not "
                    f"scaled to {self.temperature_k:g} K, so only the thermal voltage follows the temperature. "
                    "Give the region a material whose intrinsic density holds at that temperature.",
                    UserWarning, stacklevel=caller_stacklevel())

    def to_dict(self) -> dict:
        """The problem's record, for its hash: the domain's digest, the
        roles and settings, the model and method constants that move the
        answer (``model``, ``grid``, ``capacitance_step_v``) and the version
        of the native core (``core_version``, bumped on any change to the
        core that can move a result), so a change of model, method or core
        moves the digest."""
        return {
            "format": _FORMAT, "format_version": 1,
            "domain_sha256": self.domain.sha256,
            "doping": [d._record() for d in self.doping],
            "contacts": dict(self.contacts),
            "bias_v": list(self.bias_v),
            "temperature_k": self.temperature_k,
            "cell_um": self.cell_um,
            **_method_record(),
            "core_version": _core_version(),
        }

    # --- the native backend ----------------------------------------------------------

    def _native_solve(self, core, *, backend: str, version: str) -> _JunctionResult:
        """Solve with the native core, which the backend hands in: one steady
        solve per step in bias (see :func:`_solve`). The core is never
        imported here."""
        layout = self._layout
        settings = core.Settings(max_iterations=_NEWTON_ITERATIONS, max_step=_NEWTON_STEP)
        free_semiconductor = layout.semiconductor & ~layout.all_fixed

        def newton(terms: _Terms, start: np.ndarray):
            """One steady solve, and per contact the displacement out of its
            held cells into the free semiconductor (scaled units)."""
            fixed = tuple(core.FixedRegion(terminal, layout.fixed[terminal], terms.fixed_value)
                          for terminal in _TERMINALS)
            problem = core.CoreProblem(edges=terms.grid.edges_um, conductivity=terms.conductivity,
                                       source=terms.source, axes=terms.grid.axes, fixed=fixed,
                                       nonlinear=terms._for_core)
            solution = core.solve_steady(problem, initial=start, settings=settings)
            into = {terminal: core.region_flux(problem, solution.u, terminal, into=free_semiconductor)
                    for terminal in _TERMINALS}
            return solution, into

        return _solve(self, newton, backend=backend, version=version)

    # --- the core's terms --------------------------------------------------------------

    def _terms(self, anode_v: float) -> _Terms:
        """The core's terms at the anode voltage ``anode_v``, the cathode at
        zero (module text): ``K`` over the semiconductor and the insulators,
        the doping and the carriers over the semiconductor; each contact's
        semiconductor cells held where their densities balance their doping,
        its metal at the mean of those values."""
        layout = self._layout
        v_t = layout.thermal_voltage
        u_a, u_c = anode_v / v_t, 0.0
        semi = layout.semiconductor
        n_ref = layout.n_ref_cm3
        conductivity = np.where(layout.active, layout.eps_r * layout.scale, 0.0)
        source = np.where(semi, (layout.acceptors_cm3 - layout.donors_cm3) / n_ref, 0.0)
        intrinsic = np.where(semi, layout.intrinsic_cm3 / n_ref, 0.0)
        neutral = _neutral(layout, u_a, u_c)
        value = np.zeros(layout.grid.shape)
        for terminal in _TERMINALS:
            beside = layout.beside[terminal]
            value = np.where(beside, neutral, value)
            value = np.where(layout.fixed[terminal] & ~beside, float(np.mean(neutral[beside])), value)
        return _Terms(grid=layout.grid, active=layout.active, semiconductor=semi, conductivity=conductivity,
                      source=source, intrinsic=intrinsic, fixed=layout.all_fixed, fixed_value=value,
                      u_anode=u_a, u_cathode=u_c)


def _neutral(layout: _Layout, u_a: float, u_c: float) -> np.ndarray:
    """The potential, over V_T, at which the densities balance the doping in
    every semiconductor cell with the holes' level at ``u_a`` and the
    electrons' at ``u_c``: n - p = N_D - N_A, solved exactly; zero elsewhere."""
    net = layout.donors_cm3 - layout.acceptors_cm3
    semi = layout.semiconductor
    n_i = np.where(semi, layout.intrinsic_cm3, 1.0)
    half = 0.5 * (u_a - u_c)
    # n - p = n_i e^{half} 2 sinh(w), w = u - (u_a + u_c) / 2: w = asinh(net e^{-half} / (2 n_i)),
    # taken through logarithms so a large reverse bias does not overflow
    magnitude = np.abs(net) / (2.0 * n_i)
    with np.errstate(divide="ignore"):
        log_argument = np.log(magnitude) - half
    small = log_argument < 20.0
    w = np.where(small, np.arcsinh(np.exp(np.minimum(log_argument, 20.0))), log_argument + math.log(2.0))
    w = np.where(magnitude > 0.0, np.sign(net) * w, 0.0)
    return np.where(semi, 0.5 * (u_a + u_c) + w, 0.0)


@dataclass(frozen=True, eq=False)
class _Terms:
    """The core's terms of one bias, in scaled units (module text), on the
    junction's cells: ``div(K grad u) + f(u) = s`` over the ``active``
    cells (semiconductor and insulators; carriers and doping in the
    ``semiconductor`` alone), with the ``fixed`` cells held at
    ``fixed_value``. The outer faces carry no flux."""

    grid: SampleGrid
    active: np.ndarray
    semiconductor: np.ndarray
    conductivity: np.ndarray
    source: np.ndarray
    intrinsic: np.ndarray
    fixed: np.ndarray
    fixed_value: np.ndarray
    u_anode: float
    u_cathode: float

    def holes(self, u: np.ndarray) -> np.ndarray:
        """p / n_ref."""
        semi = self.semiconductor
        return np.where(semi, self.intrinsic * np.exp(np.where(semi, self.u_anode - u, 0.0)), 0.0)

    def electrons(self, u: np.ndarray) -> np.ndarray:
        """n / n_ref."""
        semi = self.semiconductor
        return np.where(semi, self.intrinsic * np.exp(np.where(semi, u - self.u_cathode, 0.0)), 0.0)

    def f(self, u: np.ndarray) -> np.ndarray:
        """(p - n) / n_ref."""
        return self.holes(u) - self.electrons(u)

    def df(self, u: np.ndarray) -> np.ndarray:
        """The derivative of f with respect to u: -(p + n) / n_ref."""
        return -(self.holes(u) + self.electrons(u))

    def _for_core(self, u: np.ndarray) -> tuple:
        """``(f, df/du)`` on the whole grid, as the core asks for them: the
        carriers in the semiconductor, nothing in an insulator. A cell that is
        not solved (a contact's metal, which the core holds and never
        evaluates) reads ``f = -u``, an equation that couples to nothing. A
        value that overflows is returned as it is; the core halves a Newton
        step that reaches one."""
        with np.errstate(over="ignore", invalid="ignore"):
            f = np.where(self.active, self.f(u), -u)
            df = np.where(self.active, self.df(u), -1.0)
        return f, df


# --- what a solution holds ------------------------------------------------------------------


def _space_charge(layout: _Layout, terms: _Terms, u: np.ndarray) -> dict:
    """The space charge of a solution, per length, in C/m: positive,
    negative and net over the free semiconductor cells; and the holes and
    the electrons of the whole semiconductor, as charges."""
    area = layout.areas_um2
    to_coulombs = ELEMENTARY_CHARGE_C * layout.n_ref_cm3 * 1e6 * 1e-12
    p, n = terms.holes(u), terms.electrons(u)
    rho = np.where(layout.free, p - n - terms.source, 0.0) * area
    return {"positive": float(np.sum(np.maximum(rho, 0.0))) * to_coulombs,
            "negative": float(np.sum(np.maximum(-rho, 0.0))) * to_coulombs,
            "enclosed": float(np.sum(rho)) * to_coulombs,
            "holes": float(np.sum(p * area)) * to_coulombs,
            "electrons": float(np.sum(n * area)) * to_coulombs}


def _predicted(layout: _Layout, u: np.ndarray, from_v: float, to_v: float) -> np.ndarray:
    """The start of a step in bias: the solution at ``from_v`` with the step
    of the anode's level spread over the device as the potential falls from
    the cathode's held cells to the anode's, so that each neutral region
    keeps its level; the held cells at their new values."""
    v_t = layout.thermal_voltage
    cathode = float(np.mean(u[layout.beside["cathode"]]))
    anode = float(np.mean(u[layout.beside["anode"]]))
    span = cathode - anode
    weight = np.clip((cathode - u) / span, 0.0, 1.0) if span != 0.0 else np.zeros_like(u)
    guess = u + (to_v - from_v) / v_t * weight
    return np.where(layout.active, guess, 0.0)


# --- the result ---------------------------------------------------------------------------


def _node_axis(centres: np.ndarray, lines: np.ndarray) -> tuple:
    """The nodes along one axis, the cell centres and the face lines, with
    for each node the two centres it lies between and its weight."""
    nodes = np.union1d(centres, lines)
    keep = [nodes[0]]
    for value in nodes[1:]:
        if value - keep[-1] > 1e-12:
            keep.append(value)
    nodes = np.array(keep)
    right = np.clip(np.searchsorted(centres, nodes, side="left"), 0, len(centres) - 1)
    left = np.clip(right - 1, 0, len(centres) - 1)
    on = np.isclose(centres[right], nodes, rtol=0.0, atol=1e-12)
    left = np.where(on, right, left)
    span = centres[right] - centres[left]
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = np.where(span > 0.0, (nodes - centres[left]) / np.where(span > 0.0, span, 1.0), 0.0)
    return nodes, left, right, np.clip(weight, 0.0, 1.0)


def _onto_nodes(values: np.ndarray, active: np.ndarray, plans, weights=None) -> tuple:
    """``values`` of the active cells read at the nodes, one axis at a time.
    A node on the face between two active cells takes their mean weighted by
    ``weights[a]`` (per cell, for the axis ``a`` read; by default linear
    between the two centres); where only one is active it takes that one's
    value (a face that carries no normal flux); where neither is, nothing.
    A node on a cell's centre keeps the cell's value."""
    for a, (_nodes, left, right, weight) in enumerate(plans):
        va, vb = np.take(values, left, axis=a), np.take(values, right, axis=a)
        aa, ab = np.take(active, left, axis=a), np.take(active, right, axis=a)
        shape = [1, 1]
        shape[a] = -1
        w = weight.reshape(shape)
        between = (1.0 - w) * va + w * vb
        if weights is not None:
            ga, gb = np.take(weights[a], left, axis=a), np.take(weights[a], right, axis=a)
            face = (0.0 < w) & (w < 1.0) & (ga + gb > 0.0)
            between = np.where(face, (ga * va + gb * vb) / np.where(face, ga + gb, 1.0), between)
            carried = []
            for b in range(2):
                wa, wb = np.take(weights[b], left, axis=a), np.take(weights[b], right, axis=a)
                carried.append(np.where(aa & ab, 0.5 * (wa + wb), np.where(aa, wa, wb)))
            weights = carried
        values = np.where(aa & ab, between, np.where(aa, va, np.where(ab, vb, 0.0)))
        active = aa | ab
    return values, active


@dataclass(frozen=True, eq=False)
class _JunctionResult:
    """A junction solved at each bias of its problem, in the order given:
    the potential and the carrier densities, the anode's charge and the
    small-signal capacitance per length, the checks of every solve and the
    provenance. Both fields are on the junction's nodes, the cell centres
    and a node on every face of the semiconductor. The potential is solved
    over the whole window, through the insulators, and a contact's metal
    holds its contact's potential; the carrier densities are zero outside
    the semiconductor. Each field carries the checks of its bias's solve.

    A solve that stops short (a bias step that does not converge) raises
    with the result of the biases it reached, in the order given, whose
    capacitance is NaN where its two extra solves were not reached, and
    whose checks end with the checks that failed."""

    bias_v: tuple[float, ...]
    potential: tuple[Field, ...]
    carriers: tuple[Field, ...]
    anode_charge_c_per_m: tuple[float, ...]
    capacitance_f_per_m: tuple[float, ...]
    checks: tuple[Check, ...]
    provenance: Provenance


def _fields(layout: _Layout, terms: _Terms, u: np.ndarray, provenance: Provenance, checks=()) -> tuple:
    """The potential and the carriers of one solution, on the nodes, each
    with the solve's ``checks``. On a face between two solved cells the
    potential is the face value of the flux between them, each cell
    weighted by its permittivity over its half width (linear between the
    centres for one material); the carriers follow from the potential by the
    Boltzmann relations, on the semiconductor's nodes and its faces."""
    grid = layout.grid
    plans = [_node_axis(grid.coords_um[a], layout.face_lines[a]) for a in range(2)]
    nodes = SampleGrid(grid.axes, tuple(plan[0] for plan in plans), dict(grid.fixed_um))
    sizes = grid.cell_sizes_um()
    # a held cell holds its value up to its faces, as the core holds it
    held = layout.all_fixed
    weights = [np.where(held, 1e300, layout.eps_r / (0.5 * sizes[0][:, None])),
               np.where(held, 1e300, layout.eps_r / (0.5 * sizes[1][None, :]))]
    solved = layout.active | held
    potential, reached = _onto_nodes(np.where(solved, u, 0.0), solved, plans, weights)
    intrinsic, semi = _onto_nodes(layout.intrinsic_cm3, layout.semiconductor, plans)
    with np.errstate(over="ignore", under="ignore"):
        electrons = np.where(semi, intrinsic * np.exp(np.where(semi, potential - terms.u_cathode, 0.0)), 0.0)
        holes = np.where(semi, intrinsic * np.exp(np.where(semi, terms.u_anode - potential, 0.0)), 0.0)
    v_t = layout.thermal_voltage
    checks = tuple(checks)
    return (Field("electrostatic_potential", "V", nodes, np.where(reached, potential * v_t, 0.0), checks=checks,
                  provenance=provenance),
            Field("carrier_density", "cm^-3", nodes, np.stack([electrons, holes], axis=-1),
                  components=("electrons", "holes"), checks=checks, provenance=provenance))


def _outer_faces(grid: SampleGrid, u: np.ndarray) -> dict:
    """Per outer face of the junction's window, ``(field, swing)``: the
    largest field along the face (the potential's difference between two
    neighbouring cells of the face over the distance of their centres) over
    the largest such field anywhere, and the potential's swing along the
    face over its swing over the whole window."""
    h, v = grid.axes
    centres = grid.coords_um
    along = [np.abs(np.diff(u, axis=0)) / np.diff(centres[0])[:, None],
             np.abs(np.diff(u, axis=1)) / np.diff(centres[1])[None, :]]
    peak = max((float(np.max(f)) for f in along if f.size), default=0.0)
    swing = float(np.ptp(u))
    faces = {f"-{h}": (along[1][0, :], u[0, :]), f"+{h}": (along[1][-1, :], u[-1, :]),
             f"-{v}": (along[0][:, 0], u[:, 0]), f"+{v}": (along[0][:, -1], u[:, -1])}
    return {face: (float(np.max(field)) / peak if peak > 0.0 and field.size else 0.0,
                   float(np.ptp(values)) / swing if swing > 0.0 else 0.0)
            for face, (field, values) in faces.items()}


class _Step:
    """One steady solve of the core at one bias: the terms, the solution, its
    space charge and the charge each contact holds. ``into_semiconductor``
    is, per contact, the core's displacement out of its held cells into the
    free semiconductor cells (scaled units)."""

    def __init__(self, layout: _Layout, terms: _Terms, solution, into_semiconductor: Mapping[str, float]):
        self.terms = terms
        self.solution = solution
        self.converged = all(check.passed for check in solution.checks if check.name in ("residual", "balance"))
        self.charge = _space_charge(layout, terms, solution.u)
        to_coulombs = ELEMENTARY_CHARGE_C * layout.n_ref_cm3 * 1e6 * 1e-12
        # the core's flux out of the free cells into a held region is the displacement out of the
        # contact into them, the other way: all of it, through the silicon and through the insulators
        self.contact_charge = {t: -float(solution.fluxes[t]) * to_coulombs for t in _TERMINALS}
        # the part into the free semiconductor: the charge the contact holds against the silicon. A
        # contact in neutral silicon holds none; one the depletion region reaches holds part of the
        # space charge
        self.against_silicon = {t: float(into_semiconductor[t]) * to_coulombs for t in _TERMINALS}
        self.anode = self.contact_charge["anode"] + self.charge["holes"]

    def checks(self, bias: float) -> list:
        """The checks of this solve: the core's residual; its balance, said
        as Gauss's law and informational; the charge each contact holds
        against the semiconductor; and the field along the window's outer
        faces, informational."""
        at = f"at {bias:+g} V"
        out = []
        for check in self.solution.checks:
            if check.name == "residual":
                out.append(Check("residual", check.value, check.tolerance, check.passed, f"{at}: {check.detail}"))
            elif check.name == "balance":
                out.append(Check(
                    "gauss_law", check.value, check.tolerance, check.passed,
                    f"{at}: informational, the core's balance: the displacement out of the solved region's "
                    f"faces against its enclosed charge ({check.detail}), over the larger of the summed "
                    "boundary flux, the summed carrier term and the summed doping term. It is the residual "
                    "summed over the free cells, so it holds whenever the residual check does"))
        scale = max(self.charge["positive"], self.charge["negative"]) or 1.0
        for terminal in _TERMINALS:
            held = self.against_silicon[terminal]
            share = abs(held) / scale
            out.append(Check(
                f"contact:{terminal}", share, _CONTACT_TOLERANCE, share <= _CONTACT_TOLERANCE,
                f"{at}: the {terminal} holds {held:.6g} C/m against the semiconductor ({share:.3g} of the "
                f"larger space charge, {scale:.6g} C/m), and {self.contact_charge[terminal]:.6g} C/m in "
                "all, through the insulators too. A contact in neutral silicon holds none against it; one "
                "the depletion region reaches holds part of the space charge, and the depletion is then "
                "the contact's, not the junction's"))
        faces = _outer_faces(self.terms.grid, self.solution.u)
        value = max(field for field, _swing in faces.values())
        listed = ", ".join(f"{face} {field:.3g} (swing {swing:.3g})" for face, (field, swing) in faces.items())
        out.append(Check(
            "outer_face_field", value, 1.0, True,
            f"{at}: informational: the largest field along an outer face of the window over the largest field "
            f"anywhere; per face, that ratio and the potential's swing along the face over its swing everywhere: "
            f"{listed}. An outer face carries no normal displacement. Where it cuts the cladding it should read a "
            "few hundredths at most, or the cladding is cut short and the window moves the answer; the "
            "capacitance follows the cladding the window holds whatever this reads. A face through the "
            "semiconductor, in a window cropped to it, reads the junction's own field by design"))
        return out


def _solve(problem: JunctionProblem, newton: Callable, *, backend: str, version: str) -> _JunctionResult:
    """Solve ``problem`` at each of its biases with ``newton(terms, start)``,
    one steady solve of the core, which returns the core's solution and, per
    contact, the core's displacement out of the contact's held cells into
    the free semiconductor cells.

    Equilibrium first, from the neutral potential; then each bias, most
    reverse last, in steps of at most ``_LARGEST_STEP_V`` from the bias
    before, each from the solution before (:func:`_predicted`). A step that
    does not converge is halved, down to ``_SMALLEST_STEP_V``; then the
    solve raises with the checks of the step that failed and the result of
    the biases it reached (what was solved). At each bias two more solves,
    ``_CAPACITANCE_STEP_V`` either side, give the capacitance: the change of
    the anode's charge, its holes and the displacement it holds, with its
    voltage."""
    from .. import __version__

    layout = problem._layout
    settings = {"temperature_k": problem.temperature_k, "cell_um": layout.cell_um,
                "continuation_step_v": _LARGEST_STEP_V, **_method_record()}
    provenance = Provenance(problem.sha256, __version__, backend, version, settings)
    solved, capacitance = {}, {}

    def run(bias: float, start: np.ndarray) -> _Step:
        terms = problem._terms(bias)
        solution, into_semiconductor = newton(terms, np.where(terms.fixed, terms.fixed_value, start))
        return _Step(layout, terms, solution, into_semiconductor)

    def result(failing=()) -> _JunctionResult:
        """The result over the biases solved, in the problem's order; a
        capacitance not reached is NaN; ``failing`` ends the checks."""
        biases = tuple(bias for bias in problem.bias_v if bias in solved)
        potential, carriers, charge, checks = [], [], [], []
        for bias in biases:
            step = solved[bias]
            own = Provenance(provenance.inputs_sha256, provenance.photonhub_version, backend, version,
                             dict(settings, bias_v=bias))
            step_checks = step.checks(bias)
            field_v, field_c = _fields(layout, step.terms, step.solution.u, own, step_checks)
            potential.append(field_v)
            carriers.append(field_c)
            charge.append(step.anode)
            checks.extend(step_checks)
        return _JunctionResult(biases, tuple(potential), tuple(carriers), tuple(charge),
                               tuple(capacitance.get(bias, math.nan) for bias in biases),
                               tuple(checks) + tuple(failing), provenance)

    def stopped(step: _Step, bias: float) -> CheckFailedError:
        failing = [c for c in step.checks(bias) if not c.passed] or [Check(
            "residual", math.nan, 0.0, False, f"at {bias:+g} V: the solve did not converge")]
        return CheckFailedError(result(failing), failing)

    step = run(0.0, _neutral(layout, 0.0, 0.0))
    if not step.converged:
        raise stopped(step, 0.0)
    solved[0.0] = step
    current_v, current = 0.0, step
    for target in sorted(set(problem.bias_v), reverse=True):
        size = _LARGEST_STEP_V
        while current_v > target + 1e-12:
            next_v = max(target, current_v - size)
            trial = run(next_v, _predicted(layout, current.solution.u, current_v, next_v))
            if trial.converged:
                current_v, current = next_v, trial
                size = min(_LARGEST_STEP_V, 2.0 * size)
                continue
            size *= 0.5
            if size < _SMALLEST_STEP_V:
                raise stopped(trial, next_v)
        solved[target] = current

    for bias in problem.bias_v:
        step = solved[bias]
        sides = []
        for delta in (_CAPACITANCE_STEP_V, -_CAPACITANCE_STEP_V):
            side = run(bias + delta, _predicted(layout, step.solution.u, bias, bias + delta))
            if not side.converged:
                raise stopped(side, bias + delta)
            sides.append(side.anode)
        capacitance[bias] = (sides[0] - sides[1]) / (2.0 * _CAPACITANCE_STEP_V)
    return result()


# --- the series resistance ------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _ResistanceResult:
    """The series resistance of a junction per length, ohm m: the two sides'
    and their sum, with the checks of the two solves."""

    resistance_ohm_m: float
    sides_ohm_m: Mapping[str, float]
    checks: tuple[Check, ...]
    provenance: Provenance


# the series resistance's model, in its record and its result's settings
_RESISTANCE_MODEL = "neutral silicon at its net doping"


@dataclass(frozen=True, eq=False)
class _SeriesResistance(_Problem):
    """The resistance of the neutral silicon between each contact and the
    junction, per length: an estimate.

    On each side, the cells of that side's type (p for the anode, n for the
    cathode) that the contact reaches carry ``sigma = q mu |N_D - N_A|``, the
    conductivity of the neutral material at its net doping, with the
    mobility the material gives. The contact's held cells stand at 1 V and
    the cells of that type beside the other type at 0 V, and the core solves
    ``div(sigma grad phi) = 0``; the current per length into those cells is
    the side's conductance. The two sides add. The depleted part of each
    side is counted as neutral silicon, so the estimate is high by that
    part's share of the path."""

    junction: JunctionProblem

    format: ClassVar[str] = "photonhub-junction-series-resistance"
    format_version: ClassVar[int] = 1

    def _mobilities(self) -> dict:
        domain = self.junction.domain
        return {region: (domain.property_of(region, "electron_mobility_cm2_per_v_s"),
                         domain.property_of(region, "hole_mobility_cm2_per_v_s"))
                for region in self.junction._layout.semiconductors}

    def to_dict(self) -> dict:
        """The record, for its hash: the junction's digest, the model, the
        mobilities and the version of the native core."""
        return {"format": self.format, "format_version": self.format_version,
                "junction_sha256": self.junction.sha256, "model": _RESISTANCE_MODEL,
                "mobilities_cm2_per_v_s": {region: list(pair) for region, pair in self._mobilities().items()},
                "core_version": _core_version()}

    def _native_solve(self, core, *, backend: str, version: str) -> _ResistanceResult:
        from scipy import ndimage

        from .. import __version__

        layout = self.junction._layout
        names = self.junction.domain.names
        electron = np.zeros(layout.grid.shape)
        hole = np.zeros(layout.grid.shape)
        for region, (mu_n, mu_p) in self._mobilities().items():
            here = layout.owner == names.index(region)
            electron[here], hole[here] = mu_n, mu_p
        net = layout.donors_cm3 - layout.acceptors_cm3
        sides, checks = {}, []
        for side, terminal, sign, mobility in (("p", "anode", -1.0, hole), ("n", "cathode", 1.0, electron)):
            kind = layout.semiconductor & (sign * net > 0.0)
            other = layout.semiconductor & (sign * net < 0.0)
            labels, _count = ndimage.label(kind)
            reached = np.unique(labels[layout.fixed[terminal] & kind])
            keep = np.isin(labels, reached[reached > 0])
            contact = layout.fixed[terminal] & keep
            junction = keep & _beside(other) & ~contact
            if not junction.any():
                raise MultiphysicsError(
                    "multiphysics-unsupported-input",
                    f"the {side}-type silicon the {terminal} reaches does not meet the other type, so the "
                    "junction has no series resistance on that side",
                    "Check the doping: the anode's p side and the cathode's n side must meet.")
            sigma = np.where(keep, ELEMENTARY_CHARGE_C * mobility * 1e-4 * np.abs(net) * 1e6, 0.0)
            # the cells off this side's path are no part of its solve
            problem = core.CoreProblem(
                edges=layout.grid.edges_um, conductivity=sigma, axes=layout.grid.axes, inactive=~keep,
                fixed=(core.FixedRegion("contact", contact, 1.0), core.FixedRegion("junction", junction, 0.0)))
            solution = core.solve_steady(problem, settings=core.Settings())
            current = float(solution.fluxes["junction"])          # A/m into the junction's side, at 1 V
            sides[side] = 1.0 / current if current > 0.0 else math.inf
            for check in solution.checks:
                if check.name == "residual":
                    checks.append(Check("series_resistance_residual", check.value, check.tolerance,
                                        check.passed, f"the {side} side: {check.detail}"))
                elif check.name == "balance":
                    checks.append(Check(
                        "series_resistance_balance", check.value, check.tolerance, check.passed,
                        f"the {side} side, informational: the core's balance, the residual summed over the "
                        f"free cells, which holds whenever the residual does ({check.detail})"))
        total = sides["p"] + sides["n"]
        provenance = Provenance(self.sha256, __version__, backend, version, {"model": _RESISTANCE_MODEL})
        return _ResistanceResult(total, sides, tuple(checks), provenance)
