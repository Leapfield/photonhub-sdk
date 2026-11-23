"""The native finite-volume core: ``div(K grad u) + f(u) = s`` on a tensor grid.

The core knows no physics. A wrapper (heat, current flow, electrostatics, the
reverse-bias junction) fills the conductivity ``K``, the source ``s``, the
monotone term ``f`` and the boundaries, and reads ``u`` and the checks back.
The interface it uses is stated in the subpackage's own text
(``photonhub.multiphysics._native``).

The discretisation
------------------
Cells on a tensor grid of one to three axes, any strictly increasing cell
edges per axis, ``u`` at the cell centres. Lengths are in one unit the caller
chooses; ``K``, ``s``, ``f`` and the capacity are in that unit. ``K`` is
diagonal-anisotropic: one value per cell, or one per cell and axis.

- A face between two free cells ``i`` and ``j`` along an axis carries
  ``G (u_j - u_i)`` with ``G = A / (h_i / (2 K_i) + h_j / (2 K_j))``: ``A`` is
  the face's area (the product of the other axes' cell sizes) and ``h`` the
  cell size along the axis. A cell of zero conductivity along an axis blocks
  its faces along it.
- An outer face not given is insulated. One held at a value ``g`` carries
  ``G (g - u_i)`` with ``G = A / (h_i / (2 K_i))``; one given a transfer
  coefficient ``H`` exchanges with an ambient ``g`` through
  ``G = A / (h_i / (2 K_i) + 1 / H)``.
- A fixed region is a mask of cells held at a value. Its cells are no
  unknowns: they are eliminated, and a face between a free cell and a fixed
  one moves ``G u_fixed`` to the right-hand side with
  ``G = A / (h_free / (2 K_free))``. A fixed region holds its value up to its
  faces (an ideal body at that value), and its own conductivity is not read.
  The operator on the free cells is symmetric positive definite.
- An inactive cell is no part of the problem: no unknown, its faces carry
  nothing, ``u`` is NaN there. A part of the free cells that no held value
  or face reaches, and in which ``f`` does not fall with ``u``, has no
  unique solution and is refused.
- Per free cell: ``sum over faces of G (u_neighbour - u) + V f(u) - V s = 0``,
  ``V`` the cell's volume. The residual is the negative of that,
  ``F(u) = A u - V f(u) - (b - V s)``.

The unknowns are ``u`` less one constant, the first held value, so a flux
(a difference of two values) keeps its digits when the values are large
beside their differences: a temperature near 300 K that rises by a
millikelvin.

``f`` must be non-increasing (``df/du <= 0``), so the Jacobian
``A - V diag(df/du)`` stays symmetric positive definite. A linear problem is
one sparse factorisation, refined at most three times. A nonlinear one is
damped Newton: the Newton step, scaled down when its largest change exceeds
``Settings.max_step``, then halved until the residual's 2-norm falls by the
Armijo factor and every value is finite. It stops when the residual and the
balance are both within their tolerances.

Backward Euler, for a caller's increasing time levels:
``C V (u' - u) / dt = sum of face terms of u' + V f(u') - V s``. A linear
problem is factorised once per distinct step length.

The checks
----------
Every solve returns its checks, each with its value, its tolerance and a pass
or fail:

- ``residual``: ``||F(u)||_2`` over the 2-norm of the scale, which is per
  free cell the summed magnitude of the terms of its balance: every face's
  flux, ``V |f|``, ``V |s|`` and a transient's storage term. It does not
  depend on the size of the values. A transient reports its worst step.
- ``balance``: the boundary fluxes out of the free cells against the
  integral of ``f - s`` over them. The flux out through a boundary is
  ``G (u_cell - u_boundary)`` summed over its faces, so for heat (``f = 0``,
  ``s = -q``) it is the heat that leaves and the integral is the power put
  in. The value is their difference over the larger of the summed
  magnitudes. A transient reports ``transient_balance`` instead: the stored
  change ``sum of C V (u_end - u_start)`` against the time integral of the
  net source less the outflow, which backward Euler keeps exactly.
- ``flux:<boundary>`` for every outer face held at a value or given a
  transfer coefficient and every fixed region: its outward flux over the
  summed magnitude of all boundary fluxes, against the boundary's
  ``max_share`` (default 1). The flux itself is in the detail. At the
  default a share is at most 1 by construction, so the check cannot fail:
  a wrapper passes it on only with a limit of its own, or as information.
  An insulated face carries no flux by construction and has no check.

A non-finite term, scale or flux reads ``inf`` in its check, which then
fails: a NaN never passes as zero.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..fields import Check

__all__ = [
    "CORE_VERSION", "Assembly", "CoreProblem", "Face", "FixedRegion", "Settings", "Solution",
    "TransientSolution", "assemble", "region_flux", "solve_steady", "solve_transient",
]

#: The version of the core, written into a result's provenance as the
#: backend's version and into the record of every problem solved on it, so
#: into its digest. It is bumped on any change to the core that can move a
#: result.
CORE_VERSION = "1"

_LABELS = ("x", "y", "z")
# Armijo's sufficient decrease, and the halvings a Newton step may take
_ARMIJO = 1e-4
_HALVINGS = 40


def _number_or_array(value, what: str, shape: tuple) -> np.ndarray:
    """``value`` as a float array of ``shape``: one number broadcast, or an
    array of exactly that shape. Finite."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(shape, float(array))
    elif array.shape != shape:
        raise ValueError(f"{what} has shape {array.shape}; it must be one number or an array of shape {shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{what} must be finite")
    return array


@dataclass(frozen=True)
class Face:
    """The condition on one outer face of the grid.

    ``value`` alone holds the face at that value; ``value`` with ``transfer``
    exchanges with an ambient at ``value`` through the coefficient
    ``transfer`` (flux per area per unit of ``u``). Each is one number or an
    array over the face's cells (the grid's shape without the face's axis).
    ``max_share`` bounds the share of the boundary flux this face may carry
    in its ``flux:`` check."""

    value: float | np.ndarray | None = None
    transfer: float | np.ndarray | None = None
    max_share: float = 1.0


@dataclass(frozen=True, eq=False)
class FixedRegion:
    """Cells held at a value: ``mask`` (a boolean array of the grid's shape)
    and ``value`` (one number or an array of the grid's shape). ``name``
    labels its ``flux:`` check, against ``max_share``."""

    name: str
    mask: np.ndarray
    value: float | np.ndarray
    max_share: float = 1.0


@dataclass(frozen=True)
class Settings:
    """How a solve stops. ``residual_tolerance`` and ``balance_tolerance``
    are the tolerances of the two checks; ``max_iterations`` bounds Newton;
    ``max_step`` bounds the largest change of one Newton step, in the units
    of ``u`` (``None``: no bound)."""

    residual_tolerance: float = 1e-10
    balance_tolerance: float = 1e-9
    max_iterations: int = 100
    max_step: float | None = None


@dataclass(frozen=True, eq=False)
class CoreProblem:
    """One problem for the core: ``div(K grad u) + f(u) = s``.

    ``edges`` holds the cell edges per axis. ``conductivity`` is ``K``: the
    grid's shape, or that shape plus one value per axis. ``source`` is ``s``
    per unit volume, the grid's shape (``None``: zero). ``axes`` names the
    axes for the faces (``"-x"``, ``"+x"`` and so on); the default is
    ``x``, ``y``, ``z`` in order. ``faces`` maps a face name to its
    :class:`Face`; a face not given is insulated. ``fixed`` holds the
    :class:`FixedRegion` s, which must not overlap. ``nonlinear`` is ``f``:
    a callable that takes ``u`` on the whole grid and returns ``f(u)`` and
    ``df/du``, each of the grid's shape, with ``df/du <= 0`` in every free
    cell (``None``: ``f = 0``). ``capacity`` is ``C`` per unit volume, the
    grid's shape, needed by a transient. ``inactive`` is a boolean mask of
    the grid's shape: cells that are not part of the problem, no unknowns,
    their faces insulated, ``u`` NaN there and ``f`` never read there
    (``None``: every cell is part of it); it must not overlap a fixed
    region."""

    edges: tuple
    conductivity: np.ndarray
    source: np.ndarray | None = None
    axes: tuple[str, ...] | None = None
    faces: Mapping[str, Face] = field(default_factory=dict)
    fixed: Sequence[FixedRegion] = ()
    nonlinear: Callable | None = None
    capacity: np.ndarray | None = None
    inactive: np.ndarray | None = None

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        edges = tuple(self.edges)
        if not 1 <= len(edges) <= 3:
            raise ValueError(f"a core problem has one to three axes, got {len(edges)}")
        checked = []
        for index, axis_edges in enumerate(edges):
            array = np.array(axis_edges, dtype=np.float64)
            if array.ndim != 1 or array.size < 2 or not np.all(np.isfinite(array)):
                raise ValueError(f"edges[{index}] must be finite cell edges, at least two")
            if np.any(np.diff(array) <= 0.0):
                raise ValueError(f"edges[{index}] must be strictly increasing")
            array.setflags(write=False)
            checked.append(array)
        edges = tuple(checked)
        shape = tuple(len(e) - 1 for e in edges)
        ndim = len(shape)
        axes = tuple(self.axes) if self.axes is not None else _LABELS[:ndim]
        if len(axes) != ndim or len(set(axes)) != ndim or any(not isinstance(a, str) or not a for a in axes):
            raise ValueError(f"axes must name each of the {ndim} axes once, got {self.axes!r}")
        k = np.array(self.conductivity, dtype=np.float64)
        if k.shape == shape:
            k = np.repeat(k[..., None], ndim, axis=-1)
        if k.shape != shape + (ndim,):
            raise ValueError(f"conductivity has shape {k.shape}; the grid's shape is {shape}, so it must be "
                             f"{shape} or {shape + (ndim,)}")
        if not np.all(np.isfinite(k)) or np.any(k < 0.0):
            raise ValueError("conductivity must be finite and not negative")
        source = None if self.source is None else _number_or_array(self.source, "source", shape)
        capacity = None if self.capacity is None else _number_or_array(self.capacity, "capacity", shape)
        if capacity is not None and np.any(capacity <= 0.0):
            raise ValueError("capacity must be positive in every cell")
        faces = {}
        for name, face in dict(self.faces).items():
            if not isinstance(face, Face):
                raise TypeError(f"faces[{name!r}] must be a Face")
            known = [f"{side}{a}" for a in axes for side in "-+"]
            if name not in known:
                raise ValueError(f"no face is named {name!r}; the faces are {known}")
            axis = axes.index(name[1:])
            face_shape = shape[:axis] + shape[axis + 1:]
            if face.value is None and face.transfer is None:
                continue                                   # insulated, as if not given
            if face.value is None:
                raise ValueError(f"face {name!r} has a transfer coefficient and no ambient value")
            value = _number_or_array(face.value, f"the value of face {name!r}", face_shape)
            transfer = None
            if face.transfer is not None:
                transfer = _number_or_array(face.transfer, f"the transfer coefficient of face {name!r}", face_shape)
                if np.any(transfer <= 0.0):
                    raise ValueError(f"the transfer coefficient of face {name!r} must be positive")
            share = float(face.max_share)
            if not (math.isfinite(share) and share > 0.0):
                raise ValueError(f"the max_share of face {name!r} must be positive")
            faces[name] = (axis, name[0], value, transfer, share)
        fixed = []
        held = np.zeros(shape, dtype=bool)
        names = set()
        for region in tuple(self.fixed):
            if not isinstance(region, FixedRegion):
                raise TypeError("fixed must hold FixedRegion objects")
            if not isinstance(region.name, str) or not region.name or region.name in names:
                raise ValueError(f"each fixed region needs its own name, got {region.name!r}")
            if f"flux:{region.name}" in {f"flux:{n}" for n in faces}:
                raise ValueError(f"the fixed region {region.name!r} has a face's name")
            names.add(region.name)
            mask = np.asarray(region.mask)
            if mask.shape != shape or mask.dtype != bool:
                raise ValueError(f"the mask of fixed region {region.name!r} must be a boolean array of shape {shape}")
            if np.any(mask & held):
                raise ValueError(f"the fixed region {region.name!r} and another overlap")
            held |= mask
            value = _number_or_array(region.value, f"the value of fixed region {region.name!r}", shape)
            share = float(region.max_share)
            if not (math.isfinite(share) and share > 0.0):
                raise ValueError(f"the max_share of fixed region {region.name!r} must be positive")
            fixed.append((region.name, mask.copy(), value, share))
        if self.nonlinear is not None and not callable(self.nonlinear):
            raise TypeError("nonlinear must be a callable that returns f(u) and df/du")
        inactive = np.zeros(shape, dtype=bool)
        if self.inactive is not None:
            given = np.asarray(self.inactive)
            if given.shape != shape or given.dtype != bool:
                raise ValueError(f"inactive must be a boolean array of shape {shape}")
            if np.any(given & held):
                raise ValueError("a cell is both inactive and held by a fixed region; a held cell is part of the "
                                 "problem, an inactive one is not")
            inactive = given.copy()
        set_(self, "edges", edges)
        set_(self, "axes", axes)
        set_(self, "conductivity", k)
        set_(self, "source", source)
        set_(self, "capacity", capacity)
        set_(self, "_shape", shape)
        set_(self, "_faces", faces)
        set_(self, "_fixed", tuple(fixed))
        set_(self, "_held", held)
        set_(self, "_inactive", inactive)

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of cells along each axis."""
        return self._shape


@dataclass(frozen=True, eq=False)
class Assembly:
    """The problem on its free cells, the fixed regions eliminated.

    The unknowns are ``w = u - offset``: one constant taken off every value,
    the first held value (a fixed region's, else a face's), so a flux, a
    difference of two values, is not lost to the size of the values (a
    temperature near 300 K that rises by a millikelvin). ``matrix`` is the
    symmetric operator on the free cells, ``rhs`` the boundary and
    fixed-region terms of ``w``, ``free`` the mask of free cells and
    ``volume`` the volume of each free cell. ``pairs`` (the two free cells
    and the conductance of every face between free cells) and
    ``boundaries`` feed the checks."""

    matrix: sp.csr_matrix
    rhs: np.ndarray
    free: np.ndarray
    volume: np.ndarray
    offset: float
    held_values: np.ndarray    # w on the whole grid where held, zero elsewhere
    pairs: tuple               # (first cells, second cells, conductances)
    boundaries: tuple          # (name, kind, free cells, conductances, boundary w, max_share)
    inactive: np.ndarray | None = None    # the cells that are not part of the problem


def _sizes(problem: CoreProblem) -> tuple:
    return tuple(np.diff(e) for e in problem.edges)


def _broadcast(values: np.ndarray, axis: int, ndim: int) -> np.ndarray:
    shape = [1] * ndim
    shape[axis] = len(values)
    return values.reshape(shape)


def _area(sizes: tuple, axis: int, shape: tuple) -> np.ndarray:
    """The area of a face normal to ``axis`` for every cell: the product of
    the other axes' sizes, broadcast to ``shape``."""
    ndim = len(shape)
    area = np.ones(shape)
    for other, h in enumerate(sizes):
        if other != axis:
            area = area * _broadcast(h, other, ndim)
    return area


def _half_resistance(h: np.ndarray, k: np.ndarray) -> np.ndarray:
    """``h / (2 K)``, infinite where ``K`` is zero."""
    with np.errstate(divide="ignore"):
        return np.where(k > 0.0, h / (2.0 * np.where(k > 0.0, k, 1.0)), np.inf)


def _offset(problem: CoreProblem) -> float:
    """The constant the unknowns are measured from: the first fixed
    region's middle value, else the first held face's, else zero."""
    for _name, mask, value, _share in problem._fixed:
        if mask.any():
            return float(np.median(value[mask]))
    for _axis, _side, value, _transfer, _share in problem._faces.values():
        return float(np.median(value))
    return 0.0


def assemble(problem: CoreProblem, *, offset: float | None = None) -> Assembly:
    """The operator and the right-hand side on the free cells, the fixed
    regions eliminated, for ``w = u - offset`` (by default the first held
    value)."""
    offset = _offset(problem) if offset is None else float(offset)
    shape = problem.shape
    ndim = len(shape)
    sizes = _sizes(problem)
    held = problem._held
    free = ~held & ~problem._inactive
    count = int(free.sum())
    index = np.full(shape, -1, dtype=np.int64)
    index[free] = np.arange(count)
    held_values = np.zeros(shape)
    labels = np.full(shape, -1, dtype=np.int64)
    for number, (_name, mask, value, _share) in enumerate(problem._fixed):
        held_values[mask] = value[mask] - offset
        labels[mask] = number
    volume = np.ones(shape)
    for axis, h in enumerate(sizes):
        volume = volume * _broadcast(h, axis, ndim)

    firsts, seconds, conductances = [], [], []
    diagonal = np.zeros(count)
    rhs = np.zeros(count)
    region_terms = {number: ([], [], []) for number in range(len(problem._fixed))}
    for axis in range(ndim):
        n = shape[axis]
        if n < 2:
            continue
        low = [slice(None)] * ndim
        high = [slice(None)] * ndim
        low[axis], high[axis] = slice(0, n - 1), slice(1, n)
        low, high = tuple(low), tuple(high)
        h = _broadcast(sizes[axis], axis, ndim) * np.ones(shape)
        k = problem.conductivity[..., axis]
        area = _area(sizes, axis, shape)[low]
        r_low = _half_resistance(h[low], k[low])
        r_high = _half_resistance(h[high], k[high])
        free_low, free_high = free[low], free[high]
        both = free_low & free_high
        with np.errstate(divide="ignore", invalid="ignore"):
            g_both = np.where(both, area / (r_low + r_high), 0.0)
            g_low_only = np.where(free_low & held[high], area / r_low, 0.0)     # free below, held above
            g_high_only = np.where(held[low] & free_high, area / r_high, 0.0)   # held below, free above
        g_both = np.nan_to_num(g_both, nan=0.0, posinf=0.0)
        i_low, i_high = index[low], index[high]
        sel = both & (g_both > 0.0)
        a, b, g = i_low[sel], i_high[sel], g_both[sel]
        firsts.append(a)
        seconds.append(b)
        conductances.append(g)
        np.add.at(diagonal, a, g)
        np.add.at(diagonal, b, g)
        for g_side, i_free, held_side_values, held_labels in (
                (g_low_only, i_low, held_values[high], labels[high]),
                (g_high_only, i_high, held_values[low], labels[low])):
            sel = g_side > 0.0
            if not np.any(sel):
                continue
            cells, g, values, owners = i_free[sel], g_side[sel], held_side_values[sel], held_labels[sel]
            np.add.at(diagonal, cells, g)
            np.add.at(rhs, cells, g * values)
            for number in np.unique(owners):
                pick = owners == number
                terms = region_terms[int(number)]
                terms[0].append(cells[pick])
                terms[1].append(g[pick])
                terms[2].append(values[pick])

    boundaries = []
    for name, (axis, side, value, transfer, share) in problem._faces.items():
        n = shape[axis]
        at = [slice(None)] * ndim
        at[axis] = 0 if side == "-" else n - 1
        at = tuple(at)
        h = sizes[axis][0 if side == "-" else n - 1]
        k = problem.conductivity[..., axis][at]
        resistance = _half_resistance(np.full(k.shape, h), k)
        if transfer is not None:
            resistance = resistance + 1.0 / transfer
        with np.errstate(divide="ignore"):
            g = np.where(np.isfinite(resistance), _area(sizes, axis, shape)[at] / resistance, 0.0)
        cells = index[at]
        sel = (cells >= 0) & (g > 0.0)
        cells, g, values = cells[sel], g[sel], value[sel] - offset
        np.add.at(diagonal, cells, g)
        np.add.at(rhs, cells, g * values)
        boundaries.append((name, "face", cells, g, values, share))
    for number, (name, _mask, _value, share) in enumerate(problem._fixed):
        cells, g, values = (np.concatenate(part) if part else np.zeros(0) for part in region_terms[number])
        boundaries.append((name, "region", cells.astype(np.int64), g, values, share))

    first = np.concatenate(firsts) if firsts else np.zeros(0, dtype=np.int64)
    second = np.concatenate(seconds) if seconds else np.zeros(0, dtype=np.int64)
    conductance = np.concatenate(conductances) if conductances else np.zeros(0)
    rows = np.concatenate([first, second, np.arange(count)])
    cols = np.concatenate([second, first, np.arange(count)])
    vals = np.concatenate([-conductance, -conductance, diagonal])
    matrix = sp.csr_matrix((vals, (rows, cols)), shape=(count, count))
    return Assembly(matrix=matrix, rhs=rhs, free=free, volume=volume[free], offset=offset,
                    held_values=held_values, pairs=(first, second, conductance), boundaries=tuple(boundaries),
                    inactive=problem._inactive)


@dataclass(frozen=True, eq=False)
class Solution:
    """A steady solve: ``u`` on the whole grid (a fixed cell holds its
    value), the ``checks``, the outward flux through each boundary
    (``fluxes``), ``net_source`` (the integral of ``f - s`` over the free
    cells) and the Newton ``iterations`` (0 for a linear problem)."""

    u: np.ndarray
    checks: tuple[Check, ...]
    fluxes: dict
    net_source: float
    iterations: int


@dataclass(frozen=True, eq=False)
class TransientSolution:
    """A transient: the time levels, ``u`` at the last one, what the
    observer returned at every level (the first included), the checks, the
    outward fluxes at the last level and the number of factorisations."""

    times: np.ndarray
    u: np.ndarray
    observed: list
    checks: tuple[Check, ...]
    fluxes: dict
    factorizations: int


def _full(assembly: Assembly, w_free: np.ndarray) -> np.ndarray:
    """``u`` on the whole grid from ``w`` on the free cells; NaN in an
    inactive cell."""
    w = assembly.held_values.copy()
    w[assembly.free] = w_free
    if assembly.inactive is not None and assembly.inactive.any():
        w[assembly.inactive] = np.nan
    return w + assembly.offset


def _evaluate(problem: CoreProblem, assembly: Assembly, w_free: np.ndarray) -> tuple:
    """``(f, df/du)`` on the free cells; zeros without a nonlinear term."""
    if problem.nonlinear is None:
        zero = np.zeros_like(w_free)
        return zero, zero
    f, df = problem.nonlinear(_full(assembly, w_free))
    shape = problem.shape
    f, df = np.asarray(f, dtype=np.float64), np.asarray(df, dtype=np.float64)
    if f.shape != shape or df.shape != shape:
        raise ValueError(f"nonlinear returned arrays of shapes {f.shape} and {df.shape}; both must be {shape}")
    f, df = f[assembly.free], df[assembly.free]
    if np.all(np.isfinite(f)) and np.all(np.isfinite(df)) and np.any(df > 0.0):
        raise ValueError("f must be non-increasing (df/du <= 0 in every free cell): the core's Newton relies "
                         f"on it; the largest df/du found is {float(df.max()):.6g}")
    return f, df


def _source(problem: CoreProblem, assembly: Assembly) -> np.ndarray:
    if problem.source is None:
        return np.zeros(len(assembly.rhs))
    return problem.source[assembly.free]


@dataclass
class _State:
    """One evaluation of the residual: ``F`` on the free cells, its 2-norm,
    the relative residual and the balance."""

    w: np.ndarray
    f: np.ndarray
    df: np.ndarray
    residual: np.ndarray
    norm: float
    relative: float
    balance: float


def _state(assembly: Assembly, w, f, df, v_s, mass_dt=None, w_before=None) -> _State:
    """The residual of ``w`` and its two measures. Per cell the scale is the
    summed magnitude of its balance's terms: every face's flux, the boundary
    terms, ``V |f|``, ``V |s|`` and a transient's storage term, so the
    relative residual does not depend on the size of the values. The balance
    is the residual summed over the free cells (the boundary fluxes out less
    the integral of ``f - s``, less the stored change) over the larger of
    the summed magnitudes of its parts."""
    residual = assembly.matrix @ w - assembly.volume * f - (assembly.rhs - v_s)
    first, second, conductance = assembly.pairs
    count = len(w)
    face_flux = conductance * np.abs(w[first] - w[second])
    scale = (np.bincount(first, weights=face_flux, minlength=count)
             + np.bincount(second, weights=face_flux, minlength=count))
    boundary_total = 0.0
    for _name, _kind, cells, g, values, _share in assembly.boundaries:
        flux = g * np.abs(w[cells] - values)
        scale += np.bincount(cells, weights=flux, minlength=count)
        boundary_total += float(np.sum(flux))
    volume_f = assembly.volume * np.abs(f)
    scale = scale + volume_f + np.abs(v_s)
    stored_total = 0.0
    if mass_dt is not None:
        stored = mass_dt * (w - w_before)
        residual = residual + stored
        scale = scale + np.abs(stored)
        stored_total = float(np.sum(np.abs(stored)))
    size = float(np.linalg.norm(scale))
    norm = float(np.linalg.norm(residual))
    # a non-finite term, scale or sum reads inf, so its check fails (a NaN
    # would otherwise slip past the comparisons below and read 0.0)
    relative = _ratio(norm, size)
    totals = (boundary_total, float(np.sum(volume_f)), float(np.sum(np.abs(v_s))), stored_total)
    summed = float(np.sum(residual))
    balance = math.inf if not _finite(summed, *totals) else _ratio(abs(summed), max(totals))
    return _State(w, f, df, residual, norm, relative, balance)


def _finite(*values) -> bool:
    return all(math.isfinite(value) for value in values)


def _ratio(value: float, scale: float) -> float:
    """``value / scale`` for a check, zero over a zero scale; inf when
    either is not finite, so the check fails."""
    if not _finite(value, scale):
        return math.inf
    return value / scale if scale > 0.0 else 0.0


def _boundary_fluxes(assembly: Assembly, w_free: np.ndarray) -> dict:
    """The outward flux through each boundary, from ``w`` on the free cells."""
    return {name: float(np.sum(g * (w_free[cells] - values)))
            for name, _kind, cells, g, values, _share in assembly.boundaries}


def _flux_checks(assembly: Assembly, fluxes: dict) -> list:
    total = sum(abs(v) for v in fluxes.values())
    checks = []
    for name, kind, _cells, _g, _values, share in assembly.boundaries:
        flux = fluxes[name]
        value = math.inf if not _finite(flux, total) else (flux / total if total > 0.0 else 0.0)
        what = "outer face" if kind == "face" else "fixed region"
        checks.append(Check(f"flux:{name}", value, share, value <= share,
                            f"the {what} {name!r} carries {fluxes[name]:.9g} out, {value:.6g} of the summed "
                            "boundary flux"))
    return checks


def _anchored(problem: CoreProblem, assembly: Assembly) -> bool:
    return bool(problem._held.any()) or any(kind == "face" for _n, kind, *_rest in assembly.boundaries)


class _Factorised:
    """A sparse LU of a symmetric positive definite matrix: a symmetric
    ordering and no pivoting off the diagonal, which such a matrix does not
    need."""

    def __init__(self, matrix):
        try:
            self._lu = spla.splu(sp.csc_matrix(matrix), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                                 options={"SymmetricMode": True})
        except RuntimeError as exc:
            raise ValueError(f"the core's operator is singular ({exc}): a part of the grid is not tied to any "
                             "held value, face value or transfer face, or is cut off by cells of zero "
                             "conductivity") from None

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        return self._lu.solve(rhs)


# a linear solve refines its answer at most this often
_REFINEMENTS = 3


def _converged(state: _State, settings: Settings) -> bool:
    return state.relative <= settings.residual_tolerance and state.balance <= settings.balance_tolerance


def _newton(problem, assembly, settings, w, v_s, mass_dt=None, w_before=None, factorised=None) -> tuple:
    """Solve ``F(w) = 0`` from ``w``. Returns ``(state, iterations)``. A
    linear problem is a direct solve with up to three steps of iterative
    refinement; ``factorised`` reuses its factorisation."""
    if problem.nonlinear is None:
        if factorised is None:
            matrix = assembly.matrix if mass_dt is None else assembly.matrix + sp.diags(mass_dt)
            factorised = _Factorised(matrix)
        b = assembly.rhs - v_s + (0.0 if mass_dt is None else mass_dt * w_before)
        zero = np.zeros(len(b))
        w = factorised.solve(b)
        state = _state(assembly, w, zero, zero, v_s, mass_dt, w_before)
        for _ in range(_REFINEMENTS):
            if _converged(state, settings):
                break
            trial = _state(assembly, w - factorised.solve(state.residual), zero, zero, v_s, mass_dt, w_before)
            if trial.norm >= state.norm:
                break
            w, state = trial.w, trial
        return state, 0
    f, df = _evaluate(problem, assembly, w)
    state = _state(assembly, w, f, df, v_s, mass_dt, w_before)
    iterations = 0
    while not _converged(state, settings) and iterations < settings.max_iterations:
        iterations += 1
        diag = -assembly.volume * state.df
        if mass_dt is not None:
            diag = diag + mass_dt
        step = _Factorised(assembly.matrix + sp.diags(diag)).solve(-state.residual)
        alpha = 1.0
        largest = float(np.max(np.abs(step))) if step.size else 0.0
        if settings.max_step is not None and largest > settings.max_step:
            alpha = settings.max_step / largest
        accepted = None
        for _ in range(_HALVINGS):
            trial = state.w + alpha * step
            with np.errstate(over="ignore", invalid="ignore"):
                f_t, df_t = _evaluate(problem, assembly, trial)
                if np.all(np.isfinite(f_t)) and np.all(np.isfinite(df_t)):
                    candidate = _state(assembly, trial, f_t, df_t, v_s, mass_dt, w_before)
                    if math.isfinite(candidate.norm) and candidate.norm <= (1.0 - _ARMIJO * alpha) * state.norm:
                        accepted = candidate
                        break
            alpha *= 0.5
        if accepted is None:
            break                                          # stalled: the checks report it
        state = accepted
    return state, iterations


def _initial(problem: CoreProblem, assembly: Assembly, initial) -> np.ndarray:
    """``w`` on the free cells from the caller's ``u`` on the whole grid,
    which must be finite in every free cell (the held and inactive ones are
    not read)."""
    if initial is None:
        return np.full(len(assembly.rhs), -assembly.offset)          # u = 0
    array = np.asarray(initial, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(problem.shape, float(array))
    elif array.shape != problem.shape:
        raise ValueError(f"initial has shape {array.shape}; it must be one number or an array of shape "
                         f"{problem.shape}")
    values = array[assembly.free]
    if not np.all(np.isfinite(values)):
        raise ValueError("initial must be finite in every free cell")
    return values - assembly.offset


def _refuse_unheld(problem: CoreProblem, assembly: Assembly) -> None:
    if not _anchored(problem, assembly) and problem.nonlinear is None:
        raise ValueError("nothing holds this problem: it has no fixed region, no face held at a value and no "
                         "transfer face, so its solution is not unique")


def _refuse_islands(problem: CoreProblem, assembly: Assembly, df: np.ndarray | None) -> None:
    """Refuse free cells that nothing ties down. The free cells fall into
    parts that faces of nonzero conductance join; a part is tied when one of
    its cells meets a held value (a fixed region, a face held at a value, a
    transfer face) or, for a steady solve, ``f`` falls with ``u`` in one of
    its cells (``df`` on the free cells, ``df/du < 0``). An untied part has
    no unique solution, and a sparse factorisation without pivoting may not
    see it: it returns some constant there. So it is refused, with its
    size and a cell of it."""
    from scipy.sparse.csgraph import connected_components

    count = len(assembly.rhs)
    if count == 0:
        return
    first, second, _conductance = assembly.pairs
    graph = sp.csr_matrix((np.ones(len(first)), (first, second)), shape=(count, count))
    parts, labels = connected_components(graph, directed=False)
    tied = np.zeros(parts, dtype=bool)
    for _name, _kind, cells, _g, _values, _share in assembly.boundaries:
        tied[labels[cells]] = True
    if df is not None:
        tied[labels[df < 0.0]] = True
    if tied.all():
        return
    untied = np.flatnonzero(~tied[labels])
    where = tuple(int(i) for i in np.argwhere(assembly.free)[untied[0]])
    raise ValueError(
        f"{len(untied)} free cell(s) of the grid are tied to nothing: no held value, face value or transfer face "
        f"reaches them through faces of nonzero conductivity, and f does not fall with u there, so their values "
        f"are not unique (the first is the cell {where}, in the order of the edges). Hold a value in that part, "
        "give it a face, join it to the rest, or leave its cells out with inactive=")


def region_flux(problem: CoreProblem, u: np.ndarray, region: str, into: np.ndarray | None = None) -> float:
    """The flux out of the fixed region ``region`` into the free cells
    beside it, in the core's own discretisation, from ``u`` on the whole
    grid (a solution's ``u``): ``sum of G (u_region - u_cell)`` over the
    faces between the region and a free cell, ``G = A / (h_free / (2
    K_free))``. With ``into`` (a boolean mask of the grid's shape) only the
    faces into the free cells of the mask count. It is the negative of the
    region's part of :attr:`Solution.fluxes` when ``into`` holds every free
    cell."""
    assembly = assemble(problem)
    for name, kind, cells, g, values, _share in assembly.boundaries:
        if name == region and kind == "region":
            break
    else:
        known = [name for name, kind, *_rest in assembly.boundaries if kind == "region"]
        raise ValueError(f"no fixed region is named {region!r}; the fixed regions are {known}")
    w_free = np.asarray(u, dtype=np.float64)[assembly.free] - assembly.offset
    terms = g * (values - w_free[cells])
    if into is not None:
        mask = np.asarray(into)
        if mask.shape != problem.shape or mask.dtype != bool:
            raise ValueError(f"into must be a boolean array of shape {problem.shape}")
        terms = terms[mask[assembly.free][cells]]
    return float(np.sum(terms))


def solve_steady(problem: CoreProblem, *, initial: np.ndarray | None = None,
                 settings: Settings | None = None) -> Solution:
    """Solve the steady problem. ``initial`` is the starting ``u`` on the
    whole grid for Newton (default zero); a
    linear problem ignores it. Newton stops when both the residual and the
    balance are within their tolerances, or at ``max_iterations``. Refused:
    a problem that nothing holds (no fixed region, no face value, no
    transfer face and no nonlinear term); a part of the free cells that
    nothing ties down (no held value or face reaches it through faces of
    nonzero conductivity, and ``f`` does not fall with ``u`` in it at the
    start), whose values would not be unique; an increasing ``f``."""
    settings = settings or Settings()
    assembly = assemble(problem)
    _refuse_unheld(problem, assembly)
    start = _initial(problem, assembly, initial)
    _refuse_islands(problem, assembly, None if problem.nonlinear is None else _evaluate(problem, assembly, start)[1])
    v_s = assembly.volume * _source(problem, assembly)
    state, iterations = _newton(problem, assembly, settings, start, v_s)
    fluxes = _boundary_fluxes(assembly, state.w)
    net = float(np.sum(assembly.volume * state.f - v_s))
    out = sum(fluxes.values())
    checks = [
        Check("residual", state.relative, settings.residual_tolerance,
              state.relative <= settings.residual_tolerance,
              f"the relative residual after {iterations} Newton iteration(s)" if problem.nonlinear is not None
              else "the relative residual of the direct solve"),
        Check("balance", state.balance, settings.balance_tolerance, state.balance <= settings.balance_tolerance,
              f"the boundary fluxes sum to {out:.9g} out and the integral of f - s is {net:.9g}"),
        *_flux_checks(assembly, fluxes),
    ]
    return Solution(u=_full(assembly, state.w), checks=tuple(checks), fluxes=fluxes, net_source=net,
                    iterations=iterations)


def solve_transient(problem: CoreProblem, times, initial, *, settings: Settings | None = None,
                    observe: Callable | None = None) -> TransientSolution:
    """Backward Euler from ``initial`` (``u`` on the whole grid at
    ``times[0]``) through the increasing ``times``, one step per interval.
    ``observe(u)`` is called with ``u`` on the whole grid at every time
    level, the first included, and its returns are kept in order; no state
    is kept otherwise. Needs ``capacity``. A linear problem is factorised
    once per distinct step length."""
    settings = settings or Settings()
    if problem.capacity is None:
        raise ValueError("a transient needs the capacity C of every cell")
    times = np.array(times, dtype=np.float64)
    if times.ndim != 1 or times.size < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        raise ValueError("times must be at least two finite, strictly increasing time levels")
    if initial is None:
        raise ValueError("a transient needs its initial u on the whole grid")
    assembly = assemble(problem)
    _refuse_unheld(problem, assembly)
    mass = problem.capacity[assembly.free] * assembly.volume
    w = _initial(problem, assembly, initial)
    v_s = assembly.volume * _source(problem, assembly)
    observed = [] if observe is None else [observe(_full(assembly, w))]
    start = w.copy()
    cache = {}
    worst_residual = 0.0
    integral = 0.0
    magnitude = 0.0
    fluxes = _boundary_fluxes(assembly, w)
    for dt in np.diff(times):
        key = float(f"{dt:.12e}")
        mass_dt = mass / dt
        factorised = None
        if problem.nonlinear is None:
            factorised = cache.get(key)
            if factorised is None:
                factorised = cache[key] = _Factorised(assembly.matrix + sp.diags(mass_dt))
        state, _iterations = _newton(problem, assembly, settings, w, v_s, mass_dt=mass_dt, w_before=w,
                                     factorised=factorised)
        w = state.w
        worst_residual = max(worst_residual, state.relative)       # inf, never NaN, when not finite
        fluxes = _boundary_fluxes(assembly, w)
        net = float(np.sum(assembly.volume * state.f - v_s))
        integral += dt * (net - sum(fluxes.values()))
        magnitude += dt * (abs(net) + sum(abs(v) for v in fluxes.values()))
        if observe is not None:
            observed.append(observe(_full(assembly, w)))
    stored = float(np.sum(mass * (w - start)))
    if _finite(stored, integral, magnitude):
        balance = _ratio(abs(stored - integral), max(abs(stored), magnitude))
    else:
        balance = math.inf                                 # a non-finite term fails the check
    checks = [
        Check("residual", worst_residual, settings.residual_tolerance,
              worst_residual <= settings.residual_tolerance,
              f"the worst relative residual over {len(times) - 1} backward-Euler steps"),
        Check("transient_balance", balance, settings.balance_tolerance, balance <= settings.balance_tolerance,
              f"the stored change {stored:.9g} against the time integral of the net source less the outflow, "
              f"{integral:.9g}"),
        *_flux_checks(assembly, fluxes),
    ]
    return TransientSolution(times=times, u=_full(assembly, w), observed=observed, checks=tuple(checks),
                             fluxes=fluxes, factorizations=len(cache))
