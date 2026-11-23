"""The cross-section: a view of an optical simulation with named regions,
masks and material properties.

``CrossSection(sim, port="in")`` is a port's plane, or the plane ``axis`` at
``plane_value_um``. It declares nothing twice: geometry, materials, ports and
structure names come from the simulation, and ``extra`` adds only the parts
the optics never sees. Regions follow the one rule of ``_regions``. Every
coordinate is in microns in the user's frame.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import re
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

import numpy as np

from .._material_properties import material_of
from ..analysis._paint import paint_structure_indices
from ..analysis.kfj_smoothing import solve_mode_on_cross_section
from ..analysis.mode_devices import _axis_nodes
from ..components._bounds import geometry_bounds_um
from ..components.authoring import Port
from ..components.declarative import port_cell_um
from ..components.frame import frame_origin, translate
from ..components.simulation import Simulation
from ..components.structures import Medium, Structure
from ..materials import Material
from ..spec_hash import spec_sha256
from ..viz._geometry import physical_in_plane_axes
from ._errors import MultiphysicsError
from ._regions import BACKGROUND, region_optical_permittivity, structure_regions
from .fields import Field, SampleGrid

__all__ = ["CrossSection"]

_AXES = ("x", "y", "z")
# A window bound this close to a mesh line is on it, and a plane this far
# beyond a wall is still on the wall: round-off, about 1e-7 of a 10 nm cell.
_ROUND_OFF_UM = 1e-9
# The paint of the masks is made a block of cells at a time, so a large
# section never holds more paint samples than this at once.
_PAINT_SAMPLES = 4_000_000

# A numeric property: the value of the thermal group that holds it, and the
# unit of its map.
_NUMERIC = {
    "thermal_conductivity_w_per_m_k": ("conductivity_w_per_m_k", "W/(m K)"),
    "heat_capacity_j_per_m3_k": ("heat_capacity_j_per_m3_k", "J/(m^3 K)"),
    "dn_dt_per_k": ("dn_dt_per_k", "1/K"),
}
# A numeric property of the semiconductor group: the value of the group that
# holds it, and the unit of its map. The junction solve reads them.
_SEMICONDUCTOR_NUMERIC = {
    "intrinsic_density_cm3": ("intrinsic_density_cm3", "cm^-3"),
    "electron_mobility_cm2_per_v_s": ("electron_mobility_cm2_per_v_s", "cm^2/(V s)"),
    "hole_mobility_cm2_per_v_s": ("hole_mobility_cm2_per_v_s", "cm^2/(V s)"),
}
# A numeric property of the electrical group: the value of the group that
# holds it, and the unit of its map. The junction solve reads the static
# permittivity of the semiconductor and of the insulators around it.
_ELECTRICAL_NUMERIC = {
    "electrical_conductivity_s_per_m": ("conductivity_s_per_m", "S/m"),
    "static_permittivity": ("static_permittivity", "1"),
}
# Every numeric property, by the group that holds it.
_GROUPS = {**{name: "thermal" for name in _NUMERIC}, **{name: "semiconductor" for name in _SEMICONDUCTOR_NUMERIC},
           **{name: "electrical" for name in _ELECTRICAL_NUMERIC}}
_ALL_NUMERIC = {**_NUMERIC, **_SEMICONDUCTOR_NUMERIC, **_ELECTRICAL_NUMERIC}
# The closed list of property names a cross-section answers.
_PROPERTY_NAMES = (*_ALL_NUMERIC, "carrier_models", "optical_permittivity")

# A mode label: a family and an index in one word, as a port writes it.
_MODE_LABEL = re.compile(r"(TE|TM)(\d+)")


def _unknown_region(region, names) -> MultiphysicsError:
    return MultiphysicsError(
        "multiphysics-unknown-structure",
        f"no region is named {region!r}; the regions are {list(names)}")


def _not_a_property(name) -> ValueError:
    return ValueError(f"{name!r} is not a property name; the names are {list(_PROPERTY_NAMES)}")


def _carrier_models(material) -> tuple:
    """The carrier-plasma fits ``material`` carries; none for no material."""
    group = getattr(getattr(material, "properties", None), "semiconductor", None)
    return tuple(group.carrier_models) if group is not None else ()


def _plain(value):
    """``value`` as plain JSON types, for the record behind the digest. A
    number is a float, so equal numbers of two types read alike."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Real):
        return float(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    raise TypeError(f"the record behind the digest cannot hold a {type(value).__name__}")


def _structure_record(structure) -> dict:
    """An extra structure as plain JSON types, for the record behind the
    digest: its name, its geometry and its medium, field by field."""
    medium = structure.medium
    if isinstance(medium, Medium):
        held = medium.model_dump(mode="json")
    elif isinstance(medium, Material):
        held = {"material": medium.name}         # a library material, not resolved to a medium
    else:
        raise TypeError(f"an extra structure holds a {type(medium).__name__}, which is neither a "
                        "medium nor a library material")
    return {"name": structure.name, "geometry": structure.geometry.model_dump(mode="json"), "medium": held}


def _mesh_lines(sim, index: int) -> np.ndarray:
    """The simulation's mesh lines along one axis, in its stored frame: the
    node of every cell, as the mode devices read them, and the closing line
    of the last cell."""
    nodes = np.asarray(_axis_nodes(sim, _AXES[index]), dtype=np.float64)
    return np.append(nodes, float(sim._realized_um()[index]))


def _plane(sim, port, axis, plane_value_um, origin) -> tuple:
    """``(axis, plane in the user's frame, plane in the stored frame, port
    name)`` from the two ways to give a plane, exactly one of which must be
    used. A port's plane is the simulation's own number in the stored frame;
    a plane given by its axis is the caller's own number in the user's."""
    by_port = port is not None
    by_axis = axis is not None or plane_value_um is not None
    if by_port == by_axis:
        found = "both were given" if by_port else "neither was given"
        raise ValueError("a cross-section takes its plane once: port=, or axis= together with "
                         f"plane_value_um=; {found}")
    if by_port:
        ports = {held.name: held for held in sim.ports if isinstance(held, Port)}
        if port not in ports:
            known = (f"its ports are {list(ports)}" if ports else
                     "it holds no port (it was built without ports=, or read from a file)")
            raise ValueError(f"port={port!r} names no port of the simulation; {known}. A plane "
                             "without a port is given with axis= and plane_value_um=")
        held = ports[port]
        stored = float(held.plane_um)
        return held.axis, stored + origin[_AXES.index(held.axis)], stored, held.name
    if axis is None or plane_value_um is None:
        raise ValueError("a plane is given by axis= together with plane_value_um=; one of the two "
                         "is missing")
    if axis not in _AXES:
        raise ValueError(f"axis must be one of 'x', 'y', 'z', got {axis!r}")
    plane = float(plane_value_um)
    if not math.isfinite(plane):
        raise ValueError(f"plane_value_um must be a finite position in microns, got {plane}")
    index = _AXES.index(axis)
    stored = plane - origin[index]
    length = float(sim._realized_um()[index])
    if not -_ROUND_OFF_UM <= stored <= length + _ROUND_OFF_UM:
        raise ValueError(
            f"the plane {axis} = {plane:.6g} um lies outside the simulation, which spans {axis} "
            f"from {origin[index]:.6g} to {origin[index] + length:.6g} um")
    return axis, plane, stored, None


def _whole_number(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be a whole number, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return int(value)


def _extra_structures(extra) -> tuple:
    if isinstance(extra, Structure):
        raise TypeError("extra takes a sequence of structures; give one structure as [structure]")
    extra = tuple(extra)
    for index, structure in enumerate(extra):
        if not isinstance(structure, Structure):
            raise TypeError(f"extra[{index}] must be a Structure, got {type(structure).__name__}")
    return extra


def _given_materials(materials, names) -> dict:
    """``materials=`` as a dict of its own. A key that is no region is
    refused, with the regions there are."""
    if materials is None:
        return {}
    if not isinstance(materials, Mapping):
        raise TypeError("materials must map a region name to a library material")
    given = {}
    for region, material in materials.items():
        if region not in names:
            raise MultiphysicsError(
                "multiphysics-unknown-structure",
                f"materials= names {region!r}, which is no region; the regions are {list(names)}")
        if not isinstance(material, Material):
            raise TypeError(
                f"materials[{region!r}] must be a library Material (ph.materials.Si, say, or one "
                f"made with Material.with_properties), got {type(material).__name__}")
        given[region] = material
    return given


def _window(window_um, lines, extra, in_plane) -> tuple:
    """The in-plane bounds, in the user's frame. Without ``window_um`` they
    are the extent of the simulation's mesh lines ``lines``, widened to hold
    every extra structure."""
    if window_um is None:
        bounds = [[float(axis_lines[0]), float(axis_lines[-1])] for axis_lines in lines]
        for structure in extra:
            box = geometry_bounds_um(structure.geometry)
            for held, letter in zip(bounds, in_plane):
                low, high = box[_AXES.index(letter)]
                held[0], held[1] = min(held[0], float(low)), max(held[1], float(high))
        return tuple((low, high) for low, high in bounds)
    try:
        (low_h, high_h), (low_v, high_v) = window_um
        window = ((float(low_h), float(high_h)), (float(low_v), float(high_v)))
    except (TypeError, ValueError):
        raise ValueError(
            f"window_um gives the bounds along {in_plane[0]} and along {in_plane[1]}, in that "
            f"order, as ((low, high), (low, high)) in microns; got {window_um!r}") from None
    for (low, high), letter in zip(window, in_plane):
        if not (math.isfinite(low) and math.isfinite(high) and high > low):
            raise ValueError(f"window_um along {letter} must be finite bounds with low below high, "
                             f"got ({low}, {high})")
    return window


def _cells(lines: np.ndarray, low: float, high: float, letter: str, offset: float) -> tuple:
    """The whole cells that hold the window ``low`` to ``high`` along one
    axis: ``(edges, first, last)``, where ``edges[first:last + 1]`` are the
    simulation's own mesh lines ``lines`` in the window. Beyond the
    simulation its outermost spacing continues. Lines and bounds are in the
    simulation's stored frame; ``offset`` puts a message in the user's."""
    first_spacing = float(lines[1] - lines[0])
    last_spacing = float(lines[-1] - lines[-2])
    below = max(0, math.ceil((float(lines[0]) - low - _ROUND_OFF_UM) / first_spacing))
    above = max(0, math.ceil((high - float(lines[-1]) - _ROUND_OFF_UM) / last_spacing))
    every = np.concatenate([lines[0] - first_spacing * np.arange(below, 0, -1), lines,
                            lines[-1] + last_spacing * np.arange(1, above + 1)])
    # the last line at or below the low bound, the first at or above the high one
    start = max(0, int(np.searchsorted(every, low + _ROUND_OFF_UM, side="right")) - 1)
    stop = min(len(every) - 1, int(np.searchsorted(every, high - _ROUND_OFF_UM, side="left")))
    if stop <= start:
        raise ValueError(f"window_um along {letter} has no width: ({low + offset}, {high + offset})")
    first, last = max(start, below), min(stop, below + len(lines) - 1)
    if last <= first:
        raise ValueError(
            f"window_um along {letter}, {low + offset:.6g} to {high + offset:.6g} um, holds no "
            f"cell of the simulation, which spans {letter} from {float(lines[0]) + offset:.6g} to "
            f"{float(lines[-1]) + offset:.6g} um; a cross-section is a view of the simulation, so "
            "its window must reach it")
    return every[start:stop + 1], first - start, last - start


@dataclass(frozen=True, eq=False)
class _Paint:
    """The paint of a set of cells, the one fill-fraction count every solver
    of the section reads (:meth:`CrossSection._paint_cells`).

    ``counts[r, h, v]`` is the number of paint samples of region ``r`` (an
    index into the section's ``names``) in cell ``[h, v]``, out of
    ``samples`` per cell (``per_axis`` per cell and axis); a region's fill
    fraction is its count over ``samples``. ``pure`` is the region that
    fills a cell, -1 for a cell that a face cuts. ``cut`` holds those cells
    as ``(h indices, v indices, paint [cell, h point, v point])`` when asked
    for, else ``None``. ``inside[g, h, v]`` counts the samples of a cell
    that lie inside the geometry ``g`` and in the regions asked for."""

    counts: np.ndarray
    samples: int
    per_axis: int
    pure: np.ndarray
    cut: tuple | None
    inside: np.ndarray


class _Domain(Protocol):
    """The part of a domain that does not depend on its dimension. A solver
    or a coupling written against it works on a cross-section and, later, on
    a box."""

    grid: SampleGrid
    optical_grid: SampleGrid
    names: tuple[str, ...]
    sha256: str

    def mask(self, name: str) -> np.ndarray: ...

    def property_of(self, region: str, name: str, *, wlen_um: float | None = None): ...

    # last in the body: from here on the name ``property`` is this method
    def property(self, name: str, *, wlen_um: float | None = None) -> Field: ...


class CrossSection:
    """A cross-section of ``sim``: the plane of ``port``, or the plane
    ``axis`` at ``plane_value_um`` (exactly one of the two forms).

    ``window_um`` gives the in-plane bounds, in the order of the in-plane
    axes; by default the simulation's own extent, widened to hold every
    ``extra`` structure. ``extra`` structures are drawn in the user's frame,
    are named, and are painted after the simulation's own. ``materials``
    gives a region its library material where the simulation does not know
    it. ``supersample`` is the number of paint samples per cell and axis
    behind a mask.

    ``grid`` holds the cells every mask and property map is given on: whole
    cells that hold the window. ``optical_grid`` holds the simulation's own
    mesh cells among them, a run of the grid's cells; beyond the simulation
    its outermost spacing continues. ``names`` are the region names, the
    background first. ``frame_origin_um`` is the user-frame position of the
    corner of the simulation's stored frame. On a simulation with a symmetry
    plane the section holds the half the simulation models. A cross-section
    is read-only."""

    sim: Simulation
    axis: str
    plane_value_um: float
    window_um: tuple[tuple[float, float], tuple[float, float]]
    port: str | None
    grid: SampleGrid
    optical_grid: SampleGrid
    names: tuple[str, ...]
    frame_origin_um: tuple[float, float, float]
    sha256: str

    def __init__(self, sim, *, port: str | None = None, axis: str | None = None,
                 plane_value_um: float | None = None,
                 window_um: tuple[tuple[float, float], tuple[float, float]] | None = None,
                 extra: Sequence[Structure] = (),
                 materials: Mapping[str, Material] | None = None,
                 supersample: int = 8):
        if not isinstance(sim, Simulation):
            raise TypeError(f"CrossSection takes a Simulation, got {type(sim).__name__}")
        origin = tuple(float(v) for v in frame_origin(sim))
        axis, plane, plane_stored, port = _plane(sim, port, axis, plane_value_um, origin)
        in_plane = physical_in_plane_axes(axis)
        supersample = _whole_number("supersample", supersample)
        extra = _extra_structures(extra)
        # the one region rule; it refuses an extra structure without a name
        regions = tuple(structure_regions(sim, extra))
        names = (BACKGROUND, *dict.fromkeys(regions))
        materials = _given_materials(materials, names)

        # the simulation's mesh lines along the two in-plane axes, stored frame and user's
        offsets = tuple(origin[_AXES.index(letter)] for letter in in_plane)
        stored_lines = tuple(_mesh_lines(sim, _AXES.index(letter)) for letter in in_plane)
        window = _window(window_um, tuple(lines + offset for lines, offset in zip(stored_lines, offsets)),
                         extra, in_plane)
        stored_edges, runs = [], []
        for lines, offset, (low, high), letter in zip(stored_lines, offsets, window, in_plane):
            edges, first, last = _cells(lines, low - offset, high - offset, letter, offset)
            stored_edges.append(edges)
            runs.append((first, last))
        edges = tuple(stored + offset for stored, offset in zip(stored_edges, offsets))
        centres = tuple(0.5 * (e[:-1] + e[1:]) for e in edges)
        fixed = {axis: plane}

        set_ = object.__setattr__
        set_(self, "sim", sim)
        set_(self, "axis", axis)
        set_(self, "plane_value_um", plane)
        set_(self, "window_um", window)
        set_(self, "port", port)
        set_(self, "grid", SampleGrid(in_plane, centres, fixed, edges))
        set_(self, "optical_grid", SampleGrid(
            in_plane, tuple(c[first:last] for c, (first, last) in zip(centres, runs)), fixed,
            tuple(e[first:last + 1] for e, (first, last) in zip(edges, runs))))
        set_(self, "names", names)
        set_(self, "frame_origin_um", origin)
        set_(self, "_plane_stored", plane_stored)
        set_(self, "_stored_edges", tuple(stored_edges))
        set_(self, "_extra", extra)
        set_(self, "_materials", materials)
        set_(self, "_regions", regions)
        set_(self, "_supersample", supersample)

    def __setattr__(self, name, value):
        raise AttributeError(f"a CrossSection is read-only: {name!r} cannot be set; build another one")

    def __delattr__(self, name):
        raise AttributeError(f"a CrossSection is read-only: {name!r} cannot be deleted")

    def _property_record(self) -> dict:
        """``{region: {property: value}}`` for the record behind the digest:
        the carrier models of every region and each numeric property the
        region answers. A citation is not part of it."""
        record = {}
        for region in self.names:
            held = {"carrier_models": list(self.property_of(region, "carrier_models"))}
            for name in _ALL_NUMERIC:
                try:
                    held[name] = self.property_of(region, name)
                except MultiphysicsError:
                    continue                     # absent, or no one material: the region answers none
            record[region] = held
        return record

    def _port_record(self):
        """The port the section was built from, for the record behind the
        digest: its name and the arguments of its own mode solve, less the
        simulation, numbers as floats. ``None`` for a plane given by its
        axis. A port whose solve the section refuses (the simulation holds
        no mode window for it) is recorded by its name, with no arguments."""
        if self.port is None:
            return None
        try:
            params = self.solve_params()
        except MultiphysicsError:
            return {"name": self.port, "solve_params": None}
        return {"name": self.port,
                "solve_params": {key: _plain(value) for key, value in params.items() if key != "sim"}}

    def _record(self) -> dict:
        """The record behind :attr:`sha256`, in plain JSON types."""
        return {
            "format": "photonhub-multiphysics-domain",
            "format_version": 1,
            "simulation_sha256": spec_sha256(self.sim),
            "axis": self.axis,
            "plane_value_um": self.plane_value_um,
            "window_um": [list(bounds) for bounds in self.window_um],
            "frame_origin_um": list(self.frame_origin_um),
            "port": self._port_record(),
            "supersample": self._supersample,
            "extra": [_structure_record(structure) for structure in self._extra],
            "properties": self._property_record(),
        }

    @property
    def sha256(self) -> str:
        """The digest of the section's inputs: the simulation's own digest,
        the plane, the window, the frame origin, the port with the arguments
        of its own mode solve, the paint, the extra structures and the
        property values of every region. Equal inputs give one digest, and
        two different sections of one simulation give two; a citation text
        does not move it. It is read from the inputs at each call and holds
        no object's identity, so a copy reads the same."""
        text = json.dumps(self._record(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _painted(self) -> tuple:
        """Every structure the paint sees, in the simulation's stored frame:
        its own, then the extra ones, moved there from the user's frame."""
        shift = tuple(-v for v in self.frame_origin_um)
        return (*self.sim.structures, *(translate(structure, shift) for structure in self._extra))

    def _paint(self, structures, h_points, v_points) -> np.ndarray:
        """The structure that owns each point of the plane, the last one that
        contains it: ``[v point, h point]``, -1 for the background."""
        return paint_structure_indices(structures, self.axis, self._plane_stored, h_points, v_points,
                                       in_plane=self.grid.axes)

    def _region_of_painted(self) -> np.ndarray:
        """The region (an index into ``names``) of each painted index, the
        background first, then structure by structure."""
        return np.array([0, *(self.names.index(name) for name in self._regions)], dtype=np.intp)

    def _paint_cells(self, edges_um, *, stored: bool = False, geometries=(), within=None,
                     cut: bool = False) -> _Paint:
        """The paint of the cells that ``edges_um`` gives along the two
        in-plane axes: ``supersample`` points per cell and axis, each owned
        by the last structure that contains it, counted per region. The one
        fill-fraction method of the section: its own masks, the heat grid
        and the junction's grid all read it.

        ``edges_um`` are in the user's frame, or in the simulation's stored
        frame with ``stored``; the sample points are placed in the frame the
        edges are given in. ``geometries`` are drawn in the user's frame;
        ``inside`` counts, per geometry, the samples inside it whose region
        is one of ``within`` (region names; ``None``: every region). ``cut``
        keeps the paint of every cell that a face cuts. See :class:`_Paint`."""
        per_axis = int(self._supersample)
        names = self.names
        structures = self._painted()
        region_of = self._region_of_painted()
        fraction = (np.arange(per_axis) + 0.5) / per_axis
        h_edges, v_edges = (np.asarray(edges, dtype=np.float64) for edges in edges_um)
        h_points = (h_edges[:-1, None] + fraction * np.diff(h_edges)[:, None]).ravel()
        v_points = (v_edges[:-1, None] + fraction * np.diff(v_edges)[:, None]).ravel()
        if not stored:
            origin = self.frame_origin_um
            h_letter, v_letter = self.grid.axes
            h_points = h_points - origin[_AXES.index(h_letter)]
            v_points = v_points - origin[_AXES.index(v_letter)]
        n_h, n_v = len(h_edges) - 1, len(v_edges) - 1
        counts = np.zeros((len(names), n_h, n_v), dtype=np.int64)
        pure = np.full((n_h, n_v), -1, dtype=np.intp)
        inside = np.zeros((len(geometries), n_h, n_v), dtype=np.int64)
        shift = tuple(-v for v in self.frame_origin_um)
        drawn = [translate(Structure(geometry=geometry, medium=Medium(permittivity=1.0)), shift)
                 for geometry in geometries]
        counted = np.ones(len(names), dtype=bool)
        if within is not None:
            counted[:] = False
            counted[[names.index(region) for region in within]] = True
        cut_h, cut_v, cut_paint = [], [], []
        rows = max(1, _PAINT_SAMPLES // (len(h_points) * per_axis))      # cells along v per block
        for low in range(0, n_v, rows):
            high = min(n_v, low + rows)
            v_block = v_points[low * per_axis:high * per_axis]
            regions = region_of[self._paint(structures, h_points, v_block) + 1]          # [v point, h point]
            present = np.flatnonzero(np.bincount(regions.ravel(), minlength=len(names)))
            regions = regions.reshape(high - low, per_axis, n_h, per_axis)               # [v, v point, h, h point]
            for index in present:
                counts[index, :, low:high] = np.count_nonzero(regions == index, axis=(1, 3)).T
            smallest, largest = regions.min(axis=(1, 3)).T, regions.max(axis=(1, 3)).T  # [h, v]
            pure[:, low:high] = np.where(smallest == largest, smallest, -1)
            if cut:
                h_index, v_index = np.nonzero(smallest != largest)
                if len(h_index):
                    # [cell, h point, v point]
                    cut_paint.append(regions.transpose(2, 0, 3, 1)[h_index, v_index])
                    cut_h.append(h_index)
                    cut_v.append(v_index + low)
            for number, structure in enumerate(drawn):
                hit = (self._paint([structure], h_points, v_block) == 0).reshape(regions.shape) & counted[regions]
                inside[number, :, low:high] = np.count_nonzero(hit, axis=(1, 3)).T
        cells = None
        if cut:
            empty = np.zeros(0, dtype=np.intp)
            cells = ((np.concatenate(cut_h), np.concatenate(cut_v), np.concatenate(cut_paint)) if cut_h
                     else (empty, empty, np.zeros((0, per_axis, per_axis), dtype=np.intp)))
        return _Paint(counts=counts, samples=per_axis * per_axis, per_axis=per_axis, pure=pure, cut=cells,
                      inside=inside)

    def _regions_at(self, h_points_um: np.ndarray, v_points_um: np.ndarray) -> np.ndarray:
        """The region (an index into ``names``) painted at each point,
        ``[h, v]``, from points in the user's frame."""
        origin = self.frame_origin_um
        h_letter, v_letter = self.grid.axes
        h_stored = h_points_um - origin[_AXES.index(h_letter)]
        v_stored = v_points_um - origin[_AXES.index(v_letter)]
        painted = self._paint(self._painted(), h_stored, v_stored)            # [v, h]
        return self._region_of_painted()[painted + 1].T

    def _structure_bounds(self) -> tuple:
        """Every painted structure as ``(region, bounds, at the plane)``:
        its region's name, its bounds along the two in-plane axes in the
        user's frame, ``((h low, h high), (v low, v high))``, and whether it
        reaches the section's plane. The face lines of a solver's grid come
        from here."""
        origin = self.frame_origin_um
        normal = _AXES.index(self.axis)
        plane = self.plane_value_um - origin[normal]
        found = []
        for region, structure in zip(self._regions, self._painted()):
            box = geometry_bounds_um(structure.geometry)
            low, high = box[normal]
            bounds = tuple((float(box[_AXES.index(a)][0]) + origin[_AXES.index(a)],
                            float(box[_AXES.index(a)][1]) + origin[_AXES.index(a)]) for a in self.grid.axes)
            found.append((region, bounds, bool(low - _ROUND_OFF_UM <= plane <= high + _ROUND_OFF_UM)))
        return tuple(found)

    def _drawn_bounds(self, geometry) -> tuple:
        """The bounds of a geometry drawn in the user's frame along the two
        in-plane axes, ``((h low, h high), (v low, v high))`` in the user's
        frame, read where :meth:`_paint_cells` paints it."""
        origin = self.frame_origin_um
        moved = translate(Structure(geometry=geometry, medium=Medium(permittivity=1.0)), tuple(-v for v in origin))
        box = geometry_bounds_um(moved.geometry)
        return tuple((float(box[_AXES.index(a)][0]) + origin[_AXES.index(a)],
                      float(box[_AXES.index(a)][1]) + origin[_AXES.index(a)]) for a in self.grid.axes)

    def _optical_region_at(self, h_stored_um: float, v_stored_um: float) -> str | None:
        """The region of the simulation's own structure painted at one point
        of the plane, given in the stored frame as a mode solve gives it, or
        ``None`` for the background. The extra structures, which the optics
        does not see, are not painted."""
        index = paint_structure_indices(self.sim.structures, self.axis, self._plane_stored,
                                        np.array([h_stored_um]), np.array([v_stored_um]),
                                        in_plane=self.grid.axes)[0, 0]
        return None if index < 0 else self._regions[int(index)]

    def _fill_fractions(self) -> dict:
        """``{region: fill fraction per cell}``, painted at the first call
        (:meth:`_paint_cells` on the section's own cells)."""
        held = self.__dict__.get("_masks")
        if held is not None:
            return held
        paint = self._paint_cells(self._stored_edges, stored=True)
        fractions = paint.counts / float(paint.samples)
        masks = {name: np.ascontiguousarray(fraction) for name, fraction in zip(self.names, fractions)}
        object.__setattr__(self, "_masks", masks)
        return masks

    def mask(self, name: str) -> np.ndarray:
        """The fill fraction of region ``name`` in each cell of ``grid``,
        from 0 to 1. The masks of all regions sum to 1 in every cell."""
        if name not in self.names:
            raise _unknown_region(name, self.names)
        view = self._fill_fractions()[name].view()
        view.setflags(write=False)
        return view

    def _materials_of(self, region: str) -> list:
        """The library material behind each structure of ``region``, or
        behind the background: the one ``materials=`` gives the region, else
        the one each medium was resolved from, ``None`` where the simulation
        does not know it. The section infers no material."""
        given = self._materials.get(region)
        if given is not None:
            return [given]
        if region == BACKGROUND:
            return [material_of(self.sim.background)]
        structures = (*self.sim.structures, *self._extra)
        return [material_of(structures[position].medium) for position in self.structures_of(region)]

    def _material_of(self, region: str):
        """The one material of ``region``, or ``None``. Structures of one
        region that hold different materials are refused, by the region's
        name. Materials are compared by value: a copy of a simulation holds
        equal copies of its materials."""
        found = self._materials_of(region)
        if any(other != found[0] for other in found[1:]):
            held = ", ".join(
                f"structure {position} holds " + ("no known material" if material is None else
                                                  f"the library material {material.name!r}")
                for position, material in zip(self.structures_of(region), found))
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the structures of region {region!r} hold different materials ({held}), so the "
                "region has no one value of a material property",
                f"Give the region one material with materials={{{region!r}: material}}, or give "
                "structures of different materials different names.")
        return found[0]

    def _missing(self, region: str, name: str, material) -> MultiphysicsError:
        """The refusal of an absent numeric property, with the way to supply it."""
        if material is not None:
            group = {"thermal": "thermal=ThermalProperties(...)",
                     "semiconductor": "semiconductor=SemiconductorProperties(...)",
                     "electrical": "electrical=ElectricalProperties(...)"}[_GROUPS[name]]
            return MultiphysicsError(
                "multiphysics-missing-property",
                f"region {region!r} has no {name}: its material {material.name!r} carries none",
                f"Give the region a material that carries it, materials={{{region!r}: material}}: "
                f"Material.with_properties({group}) adds a value with its source to a library "
                "material.")
        structures = (*self.sim.structures, *self._extra)
        unresolved = [structures[position].medium.name for position in self.structures_of(region)
                      if isinstance(structures[position].medium, Material)]
        if unresolved:
            return MultiphysicsError(
                "multiphysics-missing-property",
                f"region {region!r} has no {name}: its extra structure holds the library material "
                f"{unresolved[0]!r} itself, not a medium resolved from it, so it carries no "
                "reference to its material",
                f"Name the material, materials={{{region!r}: material}}, or give the structure "
                "medium=material.medium(wlen_um=...), which carries the reference.")
        return MultiphysicsError(
            "multiphysics-missing-property",
            f"region {region!r} has no {name}: the simulation does not know the region's material "
            "(its medium was built by hand, or the simulation was read from a file)",
            f"Give the region its library material: materials={{{region!r}: material}}.")

    def property_of(self, region: str, name: str, *, wlen_um: float | None = None):
        """The property ``name`` of ``region``: its constant.

        ``"thermal_conductivity_w_per_m_k"``, ``"heat_capacity_j_per_m3_k"``
        and ``"dn_dt_per_k"`` (the thermal group);
        ``"intrinsic_density_cm3"``, ``"electron_mobility_cm2_per_v_s"`` and
        ``"hole_mobility_cm2_per_v_s"`` (the semiconductor group); and
        ``"electrical_conductivity_s_per_m"`` and ``"static_permittivity"``
        (the electrical group) are numbers, read from the region's library
        material: the one ``materials=`` gives it, else the one the
        simulation resolved its media from. An absent value raises the
        missing-property error with the region and the property.
        ``"carrier_models"`` is the tuple of carrier-plasma fits that hold
        for the region, empty when it carries none; it never raises for a
        known region. ``"optical_permittivity"`` is the complex relative
        permittivity of the region's medium at ``wlen_um`` (three values for
        a diagonal medium)."""
        if region not in self.names:
            raise _unknown_region(region, self.names)
        if name not in _PROPERTY_NAMES:
            raise _not_a_property(name)
        if name == "optical_permittivity":
            if wlen_um is None:
                raise ValueError("optical_permittivity needs wlen_um, the wavelength in microns to "
                                 "read it at")
            return region_optical_permittivity(self.sim, region, wlen_um, self._extra)
        if name == "carrier_models":
            # the fits every structure of the region carries
            held = [_carrier_models(material) for material in self._materials_of(region)]
            return tuple(model for model in held[0] if all(model in other for other in held[1:]))
        material = self._material_of(region)
        group, attribute = _GROUPS[name], _ALL_NUMERIC[name][0]
        cited = getattr(getattr(getattr(material, "properties", None), group, None), attribute, None)
        if cited is None:
            raise self._missing(region, name, material)
        return float(cited.value)

    def _cited_of(self, region: str, name: str):
        """The cited value behind the numeric property ``name`` of
        ``region``, with its source and the conditions it holds for, or
        ``None`` where the region answers none."""
        try:
            material = self._material_of(region)
        except MultiphysicsError:
            return None
        group, attribute = _GROUPS[name], _ALL_NUMERIC[name][0]
        return getattr(getattr(getattr(material, "properties", None), group, None), attribute, None)

    def structures_of(self, region: str) -> tuple[int, ...]:
        """The positions of the structures of ``region``: ``i`` for
        ``sim.structures[i]``, then the extra structures."""
        if region not in self.names:
            raise _unknown_region(region, self.names)
        return tuple(position for position, name in enumerate(self._regions) if name == region)

    def structure_index(self) -> np.ndarray:
        """The structure painted at each cell centre of ``grid``; -1 is the
        background, ``i`` is ``sim.structures[i]`` and
        ``len(sim.structures) + j`` is the extra structure ``j``."""
        h_centres, v_centres = (0.5 * (edges[:-1] + edges[1:]) for edges in self._stored_edges)
        return np.array(self._paint(self._painted(), h_centres, v_centres).T)

    def solve_params(self, mode: str | None = None) -> dict:
        """The arguments of the mode solve on this section, less the
        wavelength: the arguments of the port's own solve, in the
        simulation's stored frame, a new dict at each call. ``mode`` is a
        port label such as ``"TE0"``; the default is the port's own. A
        section given without a port has no mode window and refuses."""
        if self.port is None:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"this cross-section is the plane {self.axis} = {self.plane_value_um:.6g} um, given "
                "without a port; a mode is solved on the section of a port, which carries the "
                "mode's window, its cell and its family",
                "Build the section on a port: CrossSection(sim, port=name).")
        held = next(port for port in self.sim.ports if isinstance(port, Port) and port.name == self.port)
        family, index = held.family_index()
        if mode is not None:
            label = _MODE_LABEL.fullmatch(str(mode).upper())
            if not label:
                raise ValueError(f"mode must read like 'TE0' or 'TM1', got {mode!r}")
            family, index = label.group(1), int(label.group(2))
        windows = self.sim.port_windows_um
        if held.name in windows:
            half_w, half_v = windows[held.name]
        elif held.window_um is not None:
            half_w, half_v = held.window_um
        else:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the simulation holds no mode window for port {held.name!r}: the port's mode was "
                "not solved on this simulation",
                "Give the port its window_um, or build the simulation again with ports=, which "
                "solves each port's mode.")
        h_centre, v_centre = held.hv_center_um()
        # the port's own cell: the one it names, else the finest spacing across its window
        cell = float(held.dl_um) if held.dl_um is not None else port_cell_um(self.sim, held, half_w, half_v)
        return dict(sim=self.sim, axis=held.axis, plane_value_um=held.plane_um, pol=family, mode_index=index,
                    h_center_um=h_centre, v_center_um=v_centre, half_w_um=half_w, half_v_um=half_v,
                    dl_um=cell, supersample=held.supersample, x_symmetry="none", num_modes=held.num_modes,
                    use_yee=True)

    def solve_mode(self, wlen_um: float, *, mode: str | None = None):
        """The mode of this section at ``wlen_um``: the port's own solve, at
        that wavelength. ``mode`` is a label such as ``"TM0"``; the default
        is the port's own."""
        return solve_mode_on_cross_section(**self.solve_params(mode), wlen_um=wlen_um)

    def plot(self, ax=None):
        """Draw the regions of the section on ``ax`` (a new figure without
        one) and return the axes: each cell in the colour of the region that
        fills most of it, the regions named in a legend."""
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch

        masks = self._fill_fractions()
        largest = np.argmax(np.stack([masks[name] for name in self.names]), axis=0)
        if ax is None:
            _, ax = plt.subplots()
        palette = plt.get_cmap("tab10")
        colours = [(0.93, 0.93, 0.93, 1.0), *(palette(index % palette.N) for index in range(len(self.names) - 1))]
        h_edges, v_edges = self.grid.edges_um
        # values are indexed [first axis, second axis]; the mesh wants rows along the vertical axis
        ax.pcolormesh(h_edges, v_edges, largest.T, cmap=ListedColormap(colours), vmin=-0.5,
                      vmax=len(self.names) - 0.5)
        shown = [index for index, name in enumerate(self.names) if masks[name].any()]
        ax.legend(handles=[Patch(color=colours[index], label=self.names[index]) for index in shown],
                  loc="upper right", fontsize="small")
        ax.set_aspect("equal")
        ax.set_xlabel(f"{self.grid.axes[0]} (µm)")
        ax.set_ylabel(f"{self.grid.axes[1]} (µm)")
        ax.set_title(f"{self.axis} = {self.plane_value_um:.4g} µm")
        return ax

    # last in the body: from here on the name ``property`` is this method,
    # not the builtin decorator
    def property(self, name: str, *, wlen_um: float | None = None) -> Field:
        """The map of the property ``name`` on ``grid``: each region's
        constant weighted by its mask, summed over the regions.

        Only a region that fills some cell of the section is asked for its
        value. ``"optical_permittivity"`` needs ``wlen_um`` and gives a
        complex map where a region absorbs. ``"carrier_models"`` is not a
        map: read it with :meth:`property_of`."""
        if name not in _PROPERTY_NAMES:
            raise _not_a_property(name)
        if name == "carrier_models":
            raise ValueError("carrier_models is a tuple of model names for a region, not a map on "
                             "the grid; read it with property_of(region, 'carrier_models')")
        optical = name == "optical_permittivity"
        if optical and wlen_um is None:
            raise ValueError("optical_permittivity needs wlen_um, the wavelength in microns to read "
                             "it at")
        values = np.zeros(self.grid.shape, dtype=np.complex128 if optical else np.float64)
        for region, mask in self._fill_fractions().items():
            if not mask.any():
                continue                         # the section does not cut this region
            value = self.property_of(region, name, wlen_um=wlen_um)
            if isinstance(value, tuple):
                raise MultiphysicsError(
                    "multiphysics-unsupported-input",
                    f"region {region!r} holds a diagonal medium, whose optical permittivity is "
                    f"three values, {value}; a property map holds one value per cell",
                    f"Read the three values with property_of({region!r}, 'optical_permittivity', "
                    "wlen_um=...).")
            values += mask * value
        if optical and not np.any(values.imag):
            values = values.real                 # no region absorbs: a real map
        unit = "1" if optical else _ALL_NUMERIC[name][1]
        return Field(name, unit, self.grid, values)
