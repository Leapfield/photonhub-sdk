"""Fields: the currency of the multiphysics package.

Every solver returns a :class:`Field`, every coupling turns one field into
another, and an imported map is a field with no solver behind it
(:meth:`Field.from_map`). A field is a quantity with its unit on a
:class:`SampleGrid`, with the checks of the solve that made it and its
provenance.

Coordinates are in microns, in the user's frame: the frame the structures
were drawn in. ``Field.values`` is indexed in ``grid.axes`` order, which is
xyz order, with the component axis last.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Mapping

import numpy as np

from ._errors import MultiphysicsError

__all__ = ["Check", "Field", "Provenance", "SampleGrid"]

_AXES = ("x", "y", "z")
# round-off allowance for "this sample lies in its cell", the default of
# SampleGrid.same_as: about 1e-7 of a 10 nm cell, not a physical tolerance
_ROUND_OFF_UM = 1e-9


def _axis_array(label: str, value) -> np.ndarray:
    """``value`` as a read-only float array of strictly increasing, finite
    coordinates, at least one."""
    try:
        array = np.array(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a one-dimensional array of numbers") from None
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{label} must be a one-dimensional array with at least one coordinate, "
                         f"got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must be finite")
    if np.any(np.diff(array) <= 0.0):
        raise ValueError(f"{label} must be strictly increasing")
    array.setflags(write=False)
    return array


def _plain(value, where: str):
    """``value`` as plain JSON types (dict with string keys, list, str, bool,
    int, float, None), so a document that carries it loads back equal."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.generic):
        return _plain(value.item(), where)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} holds a non-finite number, which a JSON document cannot carry")
        return float(value)
    if isinstance(value, np.ndarray):
        return _plain(value.tolist(), where)
    if isinstance(value, Mapping):
        return {str(key): _plain(item, where) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item, where) for item in value]
    raise TypeError(f"{where} holds a {type(value).__name__}, which a JSON document cannot carry; "
                    "use numbers, strings, booleans, lists and mappings")


@dataclass(frozen=True, eq=False)
class SampleGrid:
    """Sample points on one to three axes, in microns.

    ``axes`` names the sampled axes in xyz order and ``coords_um`` holds one
    strictly increasing array per axis. ``fixed_um`` gives the position of an
    axis that is not sampled, the plane of a cross-section, say. ``edges_um``
    holds the cell edges when the samples are cell centres, one more per axis
    than samples; a grid of nodes has none, and then has no cell sizes.

    Arrays are copied and stored read-only. Two grids are compared with
    :meth:`same_as`; ``==`` is identity."""

    axes: tuple[str, ...]
    coords_um: tuple[np.ndarray, ...]
    fixed_um: Mapping[str, float] = field(default_factory=dict)
    edges_um: tuple[np.ndarray, ...] | None = None

    def __post_init__(self) -> None:
        axes = tuple(self.axes)
        if (not 1 <= len(axes) <= 3 or any(a not in _AXES for a in axes)
                or list(axes) != sorted(set(axes))):
            raise ValueError(
                f"SampleGrid.axes must be one to three of 'x', 'y', 'z', each once and in xyz order, "
                f"got {self.axes!r}")
        coords = tuple(self.coords_um)
        if len(coords) != len(axes):
            raise ValueError(f"SampleGrid.coords_um needs one array per axis: {len(axes)} axes, "
                             f"{len(coords)} arrays")
        coords = tuple(_axis_array(f"SampleGrid.coords_um[{a!r}]", c) for a, c in zip(axes, coords))
        if not isinstance(self.fixed_um, Mapping):
            raise TypeError("SampleGrid.fixed_um must map an axis to its position in microns")
        fixed = {}
        for axis in _AXES:
            if axis not in self.fixed_um:
                continue
            if axis in axes:
                raise ValueError(f"SampleGrid.fixed_um fixes {axis!r}, which the grid samples")
            position = float(self.fixed_um[axis])
            if not math.isfinite(position):
                raise ValueError(f"SampleGrid.fixed_um[{axis!r}] must be finite")
            fixed[axis] = position
        unknown = sorted(set(self.fixed_um) - set(_AXES), key=str)
        if unknown:
            raise ValueError(f"SampleGrid.fixed_um names {unknown}; the axes are 'x', 'y', 'z'")
        edges = self.edges_um
        if edges is not None:
            edges = tuple(edges)
            if len(edges) != len(axes):
                raise ValueError(f"SampleGrid.edges_um needs one array per axis: {len(axes)} axes, "
                                 f"{len(edges)} arrays")
            edges = tuple(_axis_array(f"SampleGrid.edges_um[{a!r}]", e) for a, e in zip(axes, edges))
            for axis, c, e in zip(axes, coords, edges):
                if len(e) != len(c) + 1:
                    raise ValueError(f"SampleGrid.edges_um[{axis!r}] has {len(e)} edges for {len(c)} "
                                     "samples; cells need one more edge than samples")
                if np.any(c < e[:-1] - _ROUND_OFF_UM) or np.any(c > e[1:] + _ROUND_OFF_UM):
                    raise ValueError(f"SampleGrid.coords_um[{axis!r}] must lie inside the cells that "
                                     "edges_um gives, one sample per cell")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "coords_um", coords)
        object.__setattr__(self, "fixed_um", fixed)
        object.__setattr__(self, "edges_um", edges)

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of samples on each axis."""
        return tuple(len(c) for c in self.coords_um)

    def _describe(self) -> str:
        spans = ", ".join(f"{a}: {len(c)} from {c[0]:.6g} to {c[-1]:.6g} um"
                          for a, c in zip(self.axes, self.coords_um))
        fixed = "".join(f", {a} fixed at {v:.6g} um" for a, v in self.fixed_um.items())
        return f"({spans}{fixed})"

    def cell_sizes_um(self) -> tuple[np.ndarray, ...]:
        """The cell size along each axis, in microns. Needs ``edges_um``."""
        if self.edges_um is None:
            raise MultiphysicsError(
                "multiphysics-grid-mismatch",
                f"the grid {self._describe()} holds sample points without cell edges (edges_um), "
                "so it has no cell sizes and nothing on it can be integrated",
                "Use a grid of cell centres with its edges_um.")
        return tuple(np.diff(e) for e in self.edges_um)

    def cell_measure_m(self) -> np.ndarray:
        """The length, area or volume of each cell, in metres to the power of
        the number of axes, with the grid's shape. Needs ``edges_um``."""
        measure = None
        for sizes in self.cell_sizes_um():
            metres = sizes * 1e-6
            measure = metres if measure is None else np.multiply.outer(measure, metres)
        return measure

    def same_as(self, other: SampleGrid, *, atol_um: float = 1e-9) -> bool:
        """True when ``other`` has the same axes, sample points, fixed
        positions and cell edges, each coordinate within ``atol_um``. The
        default is a round-off allowance, not a physical tolerance. A grid
        with cell edges and one without are not the same grid."""
        if not isinstance(other, SampleGrid) or self.axes != other.axes or self.shape != other.shape:
            return False
        atol_um = float(atol_um)

        def close(a, b) -> bool:
            return bool(np.all(np.abs(np.asarray(a) - np.asarray(b)) <= atol_um))

        if not all(close(a, b) for a, b in zip(self.coords_um, other.coords_um)):
            return False
        if set(self.fixed_um) != set(other.fixed_um):
            return False
        if not all(close(self.fixed_um[a], other.fixed_um[a]) for a in self.fixed_um):
            return False
        if (self.edges_um is None) != (other.edges_um is None):
            return False
        return self.edges_um is None or all(close(a, b) for a, b in zip(self.edges_um, other.edges_um))

    def to_dict(self) -> dict:
        """The grid as plain JSON types, for a document."""
        return {
            "axes": list(self.axes),
            "coords_um": [c.tolist() for c in self.coords_um],
            "fixed_um": dict(self.fixed_um),
            "edges_um": None if self.edges_um is None else [e.tolist() for e in self.edges_um],
        }

    @classmethod
    def from_dict(cls, d: dict) -> SampleGrid:
        """The grid :meth:`to_dict` describes."""
        missing = [key for key in ("axes", "coords_um") if key not in d]
        if missing:
            raise ValueError(f"a grid document needs {missing}")
        edges = d.get("edges_um")
        return cls(axes=tuple(d["axes"]), coords_um=tuple(d["coords_um"]),
                   fixed_um=dict(d.get("fixed_um") or {}),
                   edges_um=None if edges is None else tuple(edges))


@dataclass(frozen=True)
class Check:
    """One self-check of a solve: a value against its tolerance, and whether
    it passed. ``detail`` says what was compared."""

    name: str
    value: float
    tolerance: float
    passed: bool
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Check.name must be a non-empty string")
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(self, "tolerance", float(self.tolerance))
        object.__setattr__(self, "passed", bool(self.passed))
        object.__setattr__(self, "detail", str(self.detail))


@dataclass(frozen=True)
class Provenance:
    """Where a result came from: the hash of its inputs, the PhotonHub
    version, the backend with its version, and every setting the call used,
    defaults included.

    ``backend`` is ``"imported"`` for a map read in, ``"fdtd"`` for a result
    read from an optical run and ``"coupling:<name>"`` for a coupling.
    ``settings`` holds plain JSON values (a tuple is stored as a list), so a
    saved result loads back equal."""

    inputs_sha256: str
    photonhub_version: str
    backend: str
    backend_version: str
    settings: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("inputs_sha256", "photonhub_version", "backend", "backend_version"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"Provenance.{name} must be a string")
        if not isinstance(self.settings, Mapping):
            raise TypeError("Provenance.settings must be a mapping of setting name to value")
        object.__setattr__(self, "settings", _plain(self.settings, "Provenance.settings"))


def _interpolate_along(values: np.ndarray, axis: int, points: np.ndarray, at: np.ndarray) -> np.ndarray:
    """``values`` along ``axis``, sampled at ``points``, read at ``at``:
    linear between samples, the edge value beyond the outermost one."""
    if len(points) == 1:
        return np.repeat(values, len(at), axis=axis)
    low = np.clip(np.searchsorted(points, at, side="right") - 1, 0, len(points) - 2)
    weight = np.clip((at - points[low]) / (points[low + 1] - points[low]), 0.0, 1.0)
    shape = [1] * values.ndim
    shape[axis] = len(at)
    weight = weight.reshape(shape)
    return np.take(values, low, axis=axis) * (1.0 - weight) + np.take(values, low + 1, axis=axis) * weight


def _content_sha256(quantity: str, unit: str, grid: SampleGrid, values: np.ndarray,
                    components: tuple[str, ...]) -> str:
    """The digest of a field's content: what it is, where its samples are and
    their values, byte for byte."""
    head = {"quantity": quantity, "unit": unit, "components": list(components),
            "axes": list(grid.axes), "shape": list(values.shape), "dtype": values.dtype.name,
            "fixed_um": dict(grid.fixed_um), "edges": grid.edges_um is not None}
    digest = hashlib.sha256(json.dumps(head, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for array in (*grid.coords_um, *(grid.edges_um or ())):
        digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    kind = "<c16" if np.iscomplexobj(values) else "<f8"
    digest.update(np.ascontiguousarray(values, dtype=kind).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True, eq=False)
class Field:
    """A quantity on a grid: ``values`` in ``unit``, real or complex, with the
    shape of ``grid`` and, when ``components`` are named, one more axis for
    them.

    ``checks`` are the self-checks of the solve that produced the field and
    ``provenance`` says where it came from. Values are copied and stored
    read-only, and must be finite. ``==`` is identity, as for any object that
    holds arrays."""

    quantity: str
    unit: str
    grid: SampleGrid
    values: np.ndarray
    components: tuple[str, ...] = ()
    checks: tuple[Check, ...] = ()
    provenance: Provenance | None = None

    def __post_init__(self) -> None:
        for name in ("quantity", "unit"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"Field.{name} must be a non-empty string")
        if not isinstance(self.grid, SampleGrid):
            raise TypeError("Field.grid must be a SampleGrid")
        if isinstance(self.components, str):
            raise TypeError("Field.components must be a tuple of names, not one string")
        components = tuple(self.components)
        if any(not isinstance(c, str) or not c for c in components) or len(set(components)) != len(components):
            raise ValueError(f"Field.components must be distinct non-empty names, got {components!r}")
        try:
            given = np.asarray(self.values)
            values = np.array(given, dtype=np.complex128 if np.iscomplexobj(given) else np.float64)
        except (TypeError, ValueError):
            raise ValueError("Field.values must be an array of real or complex numbers") from None
        expected = self.grid.shape + ((len(components),) if components else ())
        if values.shape != expected:
            raise ValueError(f"Field.values has shape {values.shape}; the grid and the components say "
                             f"{expected}")
        if not np.all(np.isfinite(values)):
            raise ValueError("Field.values must be finite")
        values.setflags(write=False)
        checks = tuple(self.checks)
        if any(not isinstance(c, Check) for c in checks):
            raise TypeError("Field.checks must hold Check objects")
        if self.provenance is not None and not isinstance(self.provenance, Provenance):
            raise TypeError("Field.provenance must be a Provenance or None")
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "checks", checks)

    def component(self, name: str) -> Field:
        """The scalar field of one named component."""
        if name not in self.components:
            raise ValueError(f"the field {self.quantity!r} has no component {name!r}; its components "
                             f"are {list(self.components)}")
        return replace(self, values=self.values[..., self.components.index(name)], components=())

    def with_grid(self, grid: SampleGrid) -> Field:
        """The field on another grid: multilinear between its samples, the
        edge value beyond the outermost one.

        An axis this field has and ``grid`` lacks is read at
        ``grid.fixed_um[axis]``. An axis ``grid`` has and this field lacks
        does not vary. Checks and provenance are kept."""
        if not isinstance(grid, SampleGrid):
            raise TypeError("with_grid takes a SampleGrid")
        source = self.grid
        values = self.values
        kept = list(source.axes)
        for axis, points in zip(source.axes, source.coords_um):
            position = kept.index(axis)
            if axis in grid.axes:
                values = _interpolate_along(values, position, points, grid.coords_um[grid.axes.index(axis)])
                continue
            if axis in grid.fixed_um:
                at = grid.fixed_um[axis]
            elif len(points) == 1:
                at = float(points[0])             # one sample: it does not vary along the axis
            else:
                raise MultiphysicsError(
                    "multiphysics-grid-mismatch",
                    f"the field {self.quantity!r} varies along {axis}, and the target grid neither "
                    f"samples {axis} nor fixes it: field grid {source._describe()}, target grid "
                    f"{grid._describe()}",
                    f"Give the target grid fixed_um={{{axis!r}: position}}.")
            values = np.take(_interpolate_along(values, position, points, np.array([at])), 0, axis=position)
            kept.pop(position)
        for position, axis in enumerate(grid.axes):
            if axis not in kept:
                values = np.repeat(np.expand_dims(values, position), grid.shape[position], axis=position)
                kept.insert(position, axis)
        return replace(self, grid=grid, values=values)

    def integral(self, mask: np.ndarray | None = None):
        """``sum(values * cell measure * mask)``, the cell measure in metres:
        a length, an area or a volume by the number of axes. ``mask`` weights
        each cell, a fill fraction or a boolean, with the grid's shape. A
        field with components gives one number per component. Needs a grid
        with cell edges."""
        weights = self.grid.cell_measure_m()
        if mask is not None:
            mask = np.asarray(mask)
            if mask.shape != self.grid.shape:
                raise MultiphysicsError(
                    "multiphysics-grid-mismatch",
                    f"the mask has shape {mask.shape}; the field {self.quantity!r} is on the grid "
                    f"{self.grid._describe()} of shape {self.grid.shape}",
                    "Build the mask on the field's own grid.")
            weights = weights * mask
        if self.components:
            return np.sum(self.values * weights[..., None], axis=tuple(range(weights.ndim)))
        total = np.sum(self.values * weights)
        return complex(total) if np.iscomplexobj(self.values) else float(total)

    def to_dataarray(self):
        """The field as an ``xarray.DataArray``: one dimension per axis, then
        ``"component"`` when components are named. A fixed axis is a scalar
        coordinate. The array is named after the quantity and carries the
        unit in ``attrs["units"]``, as the SDK's other arrays do."""
        import xarray as xr

        microns = {"units": "um"}
        dims = list(self.grid.axes)
        coords = {axis: (axis, np.array(c), microns) for axis, c in zip(self.grid.axes, self.grid.coords_um)}
        coords.update({axis: ((), position, microns) for axis, position in self.grid.fixed_um.items()})
        if self.components:
            dims.append("component")
            coords["component"] = list(self.components)
        return xr.DataArray(np.array(self.values), dims=dims, coords=coords, name=self.quantity,
                            attrs={"units": self.unit, "long_name": self.quantity})

    def plot(self, ax=None, **kwargs):
        """Draw the field on ``ax`` (a new figure without one) and return the
        axes."""
        from . import _field_plot

        return _field_plot.plot_field(self, ax=ax, **kwargs)

    def save(self, path) -> Path:
        """Write the field to ``path`` and return it. The suffix decides the
        encoding: ``.json`` always works; ``.h5`` or ``.hdf5`` needs the
        ``photonhub[hdf5]`` extra. Two saves of one field are byte-equal."""
        from . import _field_io

        return _field_io.save_field(self, path)

    @classmethod
    def load(cls, path) -> Field:
        """The field :meth:`save` wrote to ``path``."""
        from . import _field_io

        return _field_io.load_field(path)

    @classmethod
    def from_map(cls, source, *, quantity: str, unit: str) -> Field:
        """A field from an imported map: a ``ph.SpatialMap``, or a mapping of
        component name to ``ph.SpatialMap`` on one grid.

        An axis the map gives one coordinate does not vary and is dropped.
        The field's provenance says ``"imported"``, with the digest of the
        map's content."""
        from .. import __version__
        from ..perturbation import SpatialMap

        if isinstance(source, SpatialMap):
            components, maps = (), [source]
        elif isinstance(source, Mapping):
            if not source:
                raise ValueError("from_map needs at least one component")
            components, maps = tuple(source), list(source.values())
        else:
            raise TypeError("from_map takes a ph.SpatialMap, or a mapping of component name to ph.SpatialMap")
        if any(not isinstance(m, SpatialMap) for m in maps):
            raise TypeError("from_map takes a ph.SpatialMap, or a mapping of component name to ph.SpatialMap")
        first = maps[0]
        kept = [i for i, c in enumerate(first.coords_um) if len(c) > 1]
        if not kept:
            raise ValueError("the map has one coordinate on every axis; a field needs an axis it varies along")
        grid = SampleGrid(axes=tuple(_AXES[i] for i in kept), coords_um=tuple(first.coords_um[i] for i in kept))
        for name, other in zip(components[1:], maps[1:]):
            if not first.same_grid(other):
                raise MultiphysicsError(
                    "multiphysics-grid-mismatch",
                    f"the components {components[0]!r} and {name!r} are on different grids: "
                    f"shapes {first.values.shape} and {other.values.shape}; a field holds its "
                    "components on one grid",
                    "Resample the maps onto one grid first.")
        arrays = [m.values.reshape(grid.shape) for m in maps]
        values = np.stack(arrays, axis=-1) if components else arrays[0]
        made = cls(quantity, unit, grid, values, components)
        provenance = Provenance(
            inputs_sha256=_content_sha256(made.quantity, made.unit, grid, made.values, made.components),
            photonhub_version=__version__, backend="imported", backend_version=__version__)
        return replace(made, provenance=provenance)
