"""Adjoint shape gradients through the engine's volume-average subpixel smoothing.

The forward and adjoint runs both smooth with ``subpixel=True`` and
``subpixel_method="volume"`` (each Yee component takes the volume-fraction
average of the materials in its voxel): the model a design is verified with
when ``subpixel_method="volume"`` is chosen (the client default is
``contour``), instead of the subpixel-off pixel model of
:func:`~photonhub.value_and_gradient`. The design is a set of axis-aligned
:class:`~photonhub.Box` structures of one medium whose face coordinates are
functions of the shape parameters ``p``: :class:`BoxDesign` for any such map,
:class:`BoxWidthProfile` for a guide whose width varies along one axis.

Under the volume method each Yee component ``c`` at node ``n`` takes

    eps_c(n) = eps_bg + (eps_d - eps_bg) F_c(n),

where ``F_c(n)`` is the exact union fill of the same-medium boxes over that
component's voxel, the cube of side ``dl`` centred on its Yee point: the
separable box fill for one box and the engine's inclusion-exclusion union
of same-medium pieces for up to four that clip the voxel. ``F`` is
piecewise multilinear in the face coordinates, so ``dF/dq`` is closed form.
The discrete adjoint identity per component node is that of the subpixel-off
path (the E update still uses ``dt / (eps0 eps_c(n))``), so

    dJ/dq = sum_c sum_n Re(beta a E_fwd,c(n) E_adj,c(n)) (eps_d - eps_bg) dF_c(n)/dq

and ``dJ/dp = (dq/dp)^T dJ/dq``. This module computes ``F`` and ``dF/dq``
itself and refuses, before any solve, every scene in which the engine would
leave that closed form (see :func:`subpixel_value_and_gradient`). The engine
test ``SubpixelAdjointLockstep`` and
``photonhub/tests/test_subpixel_gradient.py`` read one fixture,
``engine/tests/data/volume_subpixel_lockstep.json``, so a change to the
engine's volume smoothing of boxes or to its union rule fails one of them.
"""

from __future__ import annotations

import re
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse

from ._compat import caller_stacklevel
from . import inverse_design as _idz
from .components import Box, Medium, Simulation, Structure
from .components import Cylinder, Polygon, Sphere
from .components.grid import UniformMesh
from .components.medium import Background
from .components.simulation import realized_cells
from .inverse_design import (
    _BAND_OBJECTIVES,
    DesignRegion,
    FiniteDifferenceResult,
    ParametricGradientResult,
    _broadband_value_and_gradient,
    _central_differences,
    _fd_options,
    _fd_result,
    _objective_freqs,
    _parameter_vector,
    _single_frequency_gradient,
    _spot_check_jacobian,
    _spot_check_sparse_jacobian,
    _validate_pml_clear,
)

# The engine's closed-form union takes at most this many clipping pieces; a
# fifth sends it to the 8x8x8 sampled union.
_CLOSED_UNION_MAX = 4
# Yee offsets, in cells, of Ex, Ey and Ez.
_YEE_OFFSETS = np.array([(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)])
_COMPONENTS = ("Ex", "Ey", "Ez")
# A face slope, in fill per cell, below this is rounding of terms that cancel.
_SLOPE_FLOOR = 1e-12
# A face within this many cells of a kink (a half-cell plane, another box's
# face) is on it, and a box overlap below it is none: rebuilt from centre and
# size, butt-joined faces overlap by about 1e-14 cell.
_KINK_TOLERANCE = 1e-9
# On a kink the slope is the mean of the slopes this many cells to either
# side, or half the distance to the next kink on that side when it is closer.
_SIDE_STEP = 1e-6
# Nodes judged together, so the member arrays stay a few MB.
_NODE_BLOCK = 8192
# The adjoint run must rasterize exactly like the forward run (spec choice 4).
_RASTER_FIELDS = ("size_um", "grid", "structures", "boundaries", "background",
                  "subpixel", "subpixel_method", "pml_num_layers",
                  "absorber_num_layers", "symmetry", "origin_um")

BuildStructures = Callable[[Tuple[Structure, ...]], Simulation]
"""User callback for the volume path: ``structures -> Simulation``. It must
place ``design.structures(p)`` (the argument) last in ``structures``, include
``design.monitor(freq)`` (``design.monitor(objective.freqs_hz)`` for a
:class:`~photonhub.BroadbandModeTransmission` or
:class:`~photonhub.MultiPortModeTransmission`) and the objective's monitors,
and set ``subpixel=True, subpixel_method="volume"``."""


# ---------------------------------------------------------------------------
# The fill model
# ---------------------------------------------------------------------------

def _union_fill(vlo: np.ndarray, vhi: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The engine's closed-form union fill and its face slopes.

    ``vlo``, ``vhi`` are ``(N, 3)`` voxel bounds; ``lo``, ``hi`` are
    ``(N, K, 3)`` faces of up to ``K`` member boxes per voxel and ``valid``
    ``(N, K)`` marks the slots in use. Returns ``F`` ``(N,)``, clamped to
    ``[0, 1]`` as the engine clamps it, and the slopes ``(N, K, 3,
    2)``, ``dF/d lo`` in ``[..., 0]`` and ``dF/d hi`` in ``[..., 1]``, in fill
    per unit of the coordinates. Each nonempty subset ``S`` of members adds
    ``(-1)^(|S|+1)`` times the separable fill of its common box. A face's slope
    counts in a subset where it binds that box (the first member reaching the
    extreme, the engine's tie order being immaterial away from ties), while
    the box's overlap on that axis is positive and the face lies strictly
    inside the voxel. These are the slopes strictly between kinks. On a kink
    (a face on a voxel boundary, or on another member's face across which the
    boxes overlap) the fill has no derivative; the gradient then takes the
    mean of the two one-sided slopes, which :func:`_one_sided_mean` computes
    from this function to either side of the kink."""
    n, k = valid.shape
    ext = vhi - vlo
    total = np.zeros(n)
    slopes = np.zeros((n, k, 3, 2))
    rows = np.arange(n)
    for mask in range(1, 1 << k):
        members = np.array([s for s in range(k) if mask >> s & 1])
        sign = 1.0 if members.size % 2 else -1.0
        ok = np.all(valid[:, members], axis=1)
        if not np.any(ok):
            continue
        sub_lo = lo[:, members, :]
        sub_hi = hi[:, members, :]
        cap_lo = np.max(sub_lo, axis=1)
        cap_hi = np.min(sub_hi, axis=1)
        overlap = np.maximum(np.minimum(vhi, cap_hi) - np.maximum(vlo, cap_lo), 0.0) / ext
        total += np.where(ok, sign * np.prod(overlap, axis=1), 0.0)
        binding_lo = members[np.argmax(sub_lo, axis=1)]
        binding_hi = members[np.argmin(sub_hi, axis=1)]
        positive = ok[:, None] & (overlap > 0.0)
        for a in range(3):
            others = np.prod(np.delete(overlap, a, axis=1), axis=1)
            live_lo = positive[:, a] & (cap_lo[:, a] > vlo[:, a])
            live_hi = positive[:, a] & (cap_hi[:, a] < vhi[:, a])
            slopes[rows, binding_lo[:, a], a, 0] += np.where(
                live_lo, -sign * others / ext[:, a], 0.0)
            slopes[rows, binding_hi[:, a], a, 1] += np.where(
                live_hi, sign * others / ext[:, a], 0.0)
    return np.clip(total, 0.0, 1.0), slopes


def _box_overlaps(vlo: np.ndarray, vhi: np.ndarray, lo: np.ndarray,
                  hi: np.ndarray) -> np.ndarray:
    """Per-axis overlap fractions ``(N, B, 3)`` of ``B`` boxes with ``N`` voxels."""
    top = np.minimum(vhi[:, None, :], hi[None, :, :])
    bottom = np.maximum(vlo[:, None, :], lo[None, :, :])
    return np.maximum(top - bottom, 0.0) / (vhi - vlo)[:, None, :]


def _voxels(nodes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Voxel bounds, in cells, of ``(component, i, j, k)`` nodes: the cube of
    side one cell centred on the component's Yee point (uniform mesh)."""
    centre = nodes[:, 1:].astype(float) + _YEE_OFFSETS[nodes[:, 0]]
    return centre - 0.5, centre + 0.5


def _members(nodes: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """Member slots of the same-medium boxes clipping each node's voxel.

    ``lo``, ``hi`` are ``(B, 3)`` box faces in cells. Returns the voxel
    bounds, the member count, whether one box alone fills the voxel, and
    the ``(N, 4)`` box index per slot (``-1`` unused; boxes in index order,
    the first four when more clip)."""
    vlo, vhi = _voxels(nodes)
    count = np.zeros(len(nodes), dtype=int)
    full = np.zeros(len(nodes), dtype=bool)
    slots = np.full((len(nodes), _CLOSED_UNION_MAX), -1, dtype=int)
    for start in range(0, len(nodes), _NODE_BLOCK):
        block = slice(start, start + _NODE_BLOCK)
        overlap = _box_overlaps(vlo[block], vhi[block], lo, hi)
        fill = np.prod(overlap, axis=2)
        clip = fill > 0.0
        count[block] = np.sum(clip, axis=1)
        full[block] = np.any(fill >= 1.0, axis=1)
        order = np.argsort(~clip, axis=1, kind="stable")[:, :_CLOSED_UNION_MAX]
        taken = np.take_along_axis(clip, order, axis=1)
        slots[block, :order.shape[1]] = np.where(taken, order, -1)
    return vlo, vhi, count, full, slots


def union_fill_at_nodes(nodes: np.ndarray, lo: np.ndarray, hi: np.ndarray
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The volume-method fill of each node's voxel and its box-face slopes.

    ``nodes`` is ``(N, 4)`` integers ``(component, i, j, k)``, component 0,
    1, 2 for Ex, Ey, Ez; ``lo`` and ``hi`` are ``(B, 3)`` faces of the
    same-medium boxes, in cells of the uniform mesh from the domain's low
    corner. Returns the fill ``F`` ``(N,)``, the slopes ``(N, B, 3, 2)`` in
    fill per cell, and the member count per node. A voxel that one box fills
    reads 1 with zero slopes, as the engine short-circuits it. Raises
    ``ValueError`` where more than four boxes clip a voxel none fills, where
    the engine leaves the closed form."""
    nodes = np.asarray(nodes, dtype=int).reshape(-1, 4)
    lo = np.asarray(lo, dtype=float).reshape(-1, 3)
    hi = np.asarray(hi, dtype=float).reshape(-1, 3)
    vlo, vhi, count, full, slots = _members(nodes, lo, hi)
    crowded = (count > _CLOSED_UNION_MAX) & ~full
    if np.any(crowded):
        raise ValueError(f"{int(np.sum(crowded))} voxel(s) are clipped by more than "
                         f"{_CLOSED_UNION_MAX} boxes, where the engine samples the union")
    fill, slopes = _slot_fill(vlo, vhi, lo, hi, slots, full)
    out = np.zeros((len(nodes), len(lo), 3, 2))
    used = slots >= 0
    node_index = np.nonzero(used)[0]
    np.add.at(out, (node_index, slots[used]), slopes[used])
    return fill, out, count


def _slot_fill(vlo, vhi, lo, hi, slots, full):
    valid = slots >= 0
    index = np.where(valid, slots, 0)
    fill, slopes = _union_fill(vlo, vhi, lo[index], hi[index], valid)
    fill = np.where(full, 1.0, fill)
    slopes[full] = 0.0
    return fill, slopes


# ---------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------

def _checked_faces(raw, expected: Optional[int] = None) -> np.ndarray:
    faces = np.array(raw, dtype=float)
    if faces.ndim != 3 or faces.shape[1:] != (3, 2) or faces.shape[0] < 1:
        raise ValueError(f"faces(p) must have shape (n_boxes, 3, 2); got {faces.shape}")
    if expected is not None and faces.shape[0] != expected:
        raise ValueError(f"faces(p) returned {faces.shape[0]} boxes; the design has {expected}")
    if not np.all(np.isfinite(faces)):
        raise ValueError("faces(p) must be finite")
    if np.any(faces[:, :, 1] <= faces[:, :, 0]):
        raise ValueError("every box needs lo < hi on every axis (faces[b, a] = (lo, hi), "
                         "microns)")
    return faces


def _region_around(dl_um: float, bounds_um) -> DesignRegion:
    """The smallest design region whose monitor holds every Yee node a face
    within ``bounds_um`` can move: the node's base index lies in
    ``[floor(lo/dl), ceil(hi/dl)]`` on each axis, the cells the monitor of
    :meth:`DesignRegion.monitor` records. A bound within 1e-9 cells of a
    cell plane counts as on it (0.6 / 0.05 is 11.999999999999998)."""
    cells = []
    for lo, hi in bounds_um:
        if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
            raise ValueError(f"bounds_um must be finite with lo < hi on every axis; got {(lo, hi)}")
        cells.append((int(np.floor(lo / dl_um + 1e-9)), int(np.ceil(hi / dl_um - 1e-9))))
    return DesignRegion(dl_um=dl_um, cells=tuple(cells), shape=(1, 1, 1))


class _BoxDesignBase:
    """Shared behaviour of :class:`BoxDesign` and :class:`BoxWidthProfile`."""

    region: DesignRegion
    medium: Medium

    def _check_common(self) -> None:
        if not isinstance(self.region, DesignRegion):
            raise ValueError("region must be a DesignRegion (it places the design monitor)")
        if not isinstance(self.medium, Medium):
            raise ValueError("medium must be a Medium")

    def structures(self, p) -> Tuple[Structure, ...]:
        """One :class:`~photonhub.Box` of the design medium per row of
        :meth:`faces`, in that order; place them last in the simulation."""
        faces = self.faces(p)
        return tuple(Structure(
            geometry=Box(center_um=tuple(float(v) for v in 0.5 * (f[:, 0] + f[:, 1])),
                         size_um=tuple(float(v) for v in f[:, 1] - f[:, 0])),
            medium=self.medium) for f in faces)

    def monitor(self, freq_hz, name: str = "design_region", *,
                simulation: Optional[Simulation] = None):
        """The design monitor, :meth:`DesignRegion.monitor` of :attr:`region`."""
        return self.region.monitor(freq_hz, name, simulation=simulation)


@dataclass(frozen=True)
class BoxDesign(_BoxDesignBase):
    """Axis-aligned boxes of one medium whose faces are functions of ``p``.

    ``face_map(p)`` returns the face coordinates, shape ``(n_boxes, 3, 2)``
    in microns, ``faces[b, a] = (lo, hi)`` of box ``b`` on axis ``a``.
    ``face_jacobian(p)``, optional, returns ``d faces / d p`` with shape
    ``(n_boxes * 6, len(p))`` in ``faces.ravel()`` order, dense or
    ``scipy.sparse``; without it each column is the central difference of
    ``face_map`` at ``fd_step``, in the parameter's own unit, exact for a
    face map that is linear in ``p``. ``region`` places the design monitor
    and must hold every Yee node a moving face reaches; build it with
    :meth:`on_grid`. The boxes are rendered by :meth:`structures`, the
    monitor by :meth:`monitor`; use them with
    :func:`subpixel_value_and_gradient`.
    """

    region: DesignRegion
    medium: Medium
    face_map: Callable[[np.ndarray], np.ndarray]
    face_jacobian: Optional[Callable[[np.ndarray], object]] = None
    fd_step: float = 1e-4

    def __post_init__(self) -> None:
        self._check_common()
        if not callable(self.face_map):
            raise ValueError("face_map must be callable")
        if self.face_jacobian is not None and not callable(self.face_jacobian):
            raise ValueError("face_jacobian must be callable or None")
        if not (np.isfinite(self.fd_step) and self.fd_step > 0):
            raise ValueError("fd_step must be positive and finite")

    @classmethod
    def on_grid(cls, *, dl_um: float, medium: Medium, face_map, bounds_um,
                face_jacobian=None, fd_step: float = 1e-4) -> "BoxDesign":
        """A design whose region holds every node a face inside ``bounds_um``
        (``((xlo, xhi), (ylo, yhi), (zlo, zhi))`` in microns, the largest
        extent any face reaches) can move."""
        return cls(region=_region_around(dl_um, bounds_um), medium=medium,
                   face_map=face_map, face_jacobian=face_jacobian, fd_step=fd_step)

    @property
    def jacobian_method(self) -> str:
        """How :meth:`jacobian` is obtained."""
        if self.face_jacobian is not None:
            return "analytic, supplied by the caller"
        return f"central difference of face_map, fd_step={self.fd_step:g}"

    def faces(self, p) -> np.ndarray:
        """Face coordinates ``(n_boxes, 3, 2)`` in microns at parameters ``p``."""
        return _checked_faces(self.face_map(_parameter_vector(p).copy()))

    def jacobian(self, p):
        """``d faces / d p``, shape ``(n_boxes * 6, len(p))`` in ``faces.ravel()``
        order: the caller's ``face_jacobian`` or central differences."""
        params = _parameter_vector(p)
        if self.face_jacobian is not None:
            return self.face_jacobian(params.copy())
        columns = []
        size = None
        for j in range(params.size):
            ends = []
            for sign in (1, -1):
                q = params.copy()
                q[j] += sign * self.fd_step
                ends.append(_checked_faces(self.face_map(q)).ravel())
            if size is None:
                size = ends[0].size
            if ends[0].size != size or ends[1].size != size:
                raise ValueError("face_map changed its number of boxes within fd_step of p")
            columns.append((ends[0] - ends[1]) / (2.0 * self.fd_step))
        return np.stack(columns, axis=1)


@dataclass(frozen=True)
class BoxWidthProfile(_BoxDesignBase):
    """A guide whose width varies along one axis, drawn as a run of boxes.

    The run spans ``span_um`` along ``axis`` in segments of ``segment_um``
    (one cell by default). Segment ``k`` is a box of ``medium`` whose width
    along ``width_axis`` is ``w(s_k)``, the widths ``p[:len(positions_um)]``
    at ``positions_um`` interpolated linearly to the segment centre ``s_k``
    and held beyond the first and last control, as :class:`WidthProfile`
    interpolates them; the box is centred on ``guide_center_um`` and each
    width face sits ``bias_um`` further out (a normal offset of every width
    face, for fabrication corners: ``bias_um=0.01`` widens every segment by
    20 nm). Along the third axis the boxes span ``thickness_um`` about
    ``thickness_center_um``; with ``vary_thickness`` the last parameter is
    that full thickness instead, shared by every segment. Butt seams between
    segments are fixed, so every face the parameters move is a width face or,
    with ``vary_thickness``, a thickness face.

    Under the volume smoothing every width face is smoothed at its sub-cell
    position (any sub-cell bias moves the smoothed permittivity continuously;
    the subpixel-off staircase changes only when a face crosses a grid sample,
    as a jump), while a sloped outline is a staircase along ``axis``, one
    segment per ``segment_um``, that converges as the segments shrink with
    the mesh. The smoothed permittivity is linear in each face between kinks, the planes
    where a face crosses a half cell, so :meth:`jacobian` is exact and the
    result's ``kink_steps`` bound a central-difference step.

    Build with :meth:`on_grid`, which sizes the design region from the
    largest width and thickness the parameters may reach; the faces must
    stay inside it (the gradient refuses otherwise).
    """

    region: DesignRegion
    medium: Medium
    axis: str
    width_axis: str
    positions_um: Tuple[float, ...]
    guide_center_um: float
    span_um: Tuple[float, float]
    thickness_center_um: float
    thickness_um: float
    segment_um: Optional[float] = None
    bias_um: float = 0.0
    vary_thickness: bool = False

    def __post_init__(self) -> None:
        self._check_common()
        if (self.axis not in ("x", "y", "z") or self.width_axis not in ("x", "y", "z")
                or self.axis == self.width_axis):
            raise ValueError("axis and width_axis must be two different axes among x, y, z")
        positions = np.asarray(self.positions_um, dtype=float)
        if (positions.ndim != 1 or positions.size < 1 or not np.all(np.isfinite(positions))
                or np.any(np.diff(positions) <= 0)):
            raise ValueError("positions_um must be finite and strictly increasing")
        object.__setattr__(self, "positions_um", tuple(float(v) for v in positions))
        s0, s1 = (float(v) for v in self.span_um)
        if not (np.isfinite(s0) and np.isfinite(s1) and s1 > s0):
            raise ValueError("span_um must be finite with span_um[0] < span_um[1]")
        object.__setattr__(self, "span_um", (s0, s1))
        for name in ("guide_center_um", "thickness_center_um", "bias_um"):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not (np.isfinite(self.thickness_um) and self.thickness_um > 0):
            raise ValueError("thickness_um must be positive and finite")
        segment = self.region.dl_um if self.segment_um is None else float(self.segment_um)
        if not (np.isfinite(segment) and segment > 0):
            raise ValueError("segment_um must be positive and finite")
        count = (s1 - s0) / segment
        if abs(count - round(count)) > 1e-9 * max(1.0, count) or round(count) < 1:
            raise ValueError(f"span_um ({s1 - s0:g} um) must be a whole number of "
                             f"segments of {segment:g} um")

    @classmethod
    def on_grid(cls, *, dl_um: float, medium: Medium, axis: str, width_axis: str,
                positions_um: Sequence[float], guide_center_um: float,
                span_um: Tuple[float, float], thickness_center_um: float,
                thickness_um: float, max_width_um: float,
                max_thickness_um: Optional[float] = None,
                segment_um: Optional[float] = None, bias_um: float = 0.0,
                vary_thickness: bool = False) -> "BoxWidthProfile":
        """A profile whose region holds every node its faces reach while each
        width stays below ``max_width_um`` and the thickness below
        ``max_thickness_um`` (``thickness_um`` by default)."""
        if axis not in ("x", "y", "z") or width_axis not in ("x", "y", "z") or axis == width_axis:
            raise ValueError("axis and width_axis must be two different axes among x, y, z")
        if not (np.isfinite(max_width_um) and max_width_um > 0):
            raise ValueError("max_width_um must be positive and finite")
        thickest = thickness_um if max_thickness_um is None else max_thickness_um
        if not (np.isfinite(thickest) and thickest > 0):
            raise ValueError("max_thickness_um must be positive and finite")
        a, w = "xyz".index(axis), "xyz".index(width_axis)
        t = 3 - a - w
        half_width = 0.5 * max_width_um + abs(bias_um)
        bounds = [None, None, None]
        bounds[a] = tuple(span_um)
        bounds[w] = (guide_center_um - half_width, guide_center_um + half_width)
        bounds[t] = (thickness_center_um - 0.5 * thickest, thickness_center_um + 0.5 * thickest)
        return cls(region=_region_around(dl_um, bounds), medium=medium, axis=axis,
                   width_axis=width_axis, positions_um=tuple(positions_um),
                   guide_center_um=guide_center_um, span_um=tuple(span_um),
                   thickness_center_um=thickness_center_um, thickness_um=thickness_um,
                   segment_um=segment_um, bias_um=bias_um, vary_thickness=vary_thickness)

    @property
    def num_widths(self) -> int:
        """Number of width controls."""
        return len(self.positions_um)

    @property
    def num_params(self) -> int:
        """Length of ``p``: the widths, then the thickness with ``vary_thickness``."""
        return self.num_widths + int(self.vary_thickness)

    @property
    def num_segments(self) -> int:
        """Number of boxes along ``axis``."""
        segment = self.region.dl_um if self.segment_um is None else float(self.segment_um)
        return int(round((self.span_um[1] - self.span_um[0]) / segment))

    @property
    def jacobian_method(self) -> str:
        """How :meth:`jacobian` is obtained."""
        return "analytic (BoxWidthProfile)"

    def _segment_bounds(self) -> np.ndarray:
        s0, s1 = self.span_um
        edges = s0 + (s1 - s0) * np.arange(self.num_segments + 1) / self.num_segments
        edges[-1] = s1
        return edges

    def _basis(self) -> np.ndarray:
        """``(num_widths, num_segments)`` interpolation weights of each control."""
        edges = self._segment_bounds()
        centres = 0.5 * (edges[:-1] + edges[1:])
        return np.stack([np.interp(centres, self.positions_um, e)
                         for e in np.eye(self.num_widths)])

    def _split(self, p) -> Tuple[np.ndarray, float]:
        params = _parameter_vector(p)
        if params.size != self.num_params:
            raise ValueError(f"p must hold {self.num_params} values ("
                             f"{self.num_widths} widths"
                             f"{' and the thickness' if self.vary_thickness else ''})")
        widths = params[:self.num_widths]
        thickness = float(params[-1]) if self.vary_thickness else float(self.thickness_um)
        if not thickness > 0:
            raise ValueError("the thickness must be positive")
        return widths, thickness

    def faces(self, p) -> np.ndarray:
        """Face coordinates ``(num_segments, 3, 2)`` in microns at parameters ``p``."""
        widths, thickness = self._split(p)
        half = 0.5 * (widths @ self._basis()) + self.bias_um
        if np.any(half <= 0):
            raise ValueError("every segment needs a positive width (width + 2 bias_um > 0)")
        a, w = "xyz".index(self.axis), "xyz".index(self.width_axis)
        t = 3 - a - w
        edges = self._segment_bounds()
        faces = np.empty((self.num_segments, 3, 2))
        faces[:, a, 0], faces[:, a, 1] = edges[:-1], edges[1:]
        faces[:, w, 0] = self.guide_center_um - half
        faces[:, w, 1] = self.guide_center_um + half
        faces[:, t, 0] = self.thickness_center_um - 0.5 * thickness
        faces[:, t, 1] = self.thickness_center_um + 0.5 * thickness
        return faces

    def jacobian(self, p) -> np.ndarray:
        """Exact ``d faces / d p``, shape ``(num_segments * 6, num_params)`` in
        ``faces(p).ravel()`` order."""
        self._split(p)
        a, w = "xyz".index(self.axis), "xyz".index(self.width_axis)
        t = 3 - a - w
        out = np.zeros((self.num_segments, 3, 2, self.num_params))
        basis = self._basis()
        out[:, w, 0, :self.num_widths] = -0.5 * basis.T
        out[:, w, 1, :self.num_widths] = 0.5 * basis.T
        if self.vary_thickness:
            out[:, t, 0, -1] = -0.5
            out[:, t, 1, -1] = 0.5
        return out.reshape(self.num_segments * 6, self.num_params)


# ---------------------------------------------------------------------------
# The smoothed-permittivity model of one forward simulation, and its guard
# ---------------------------------------------------------------------------

@dataclass
class _VolumeModel:
    nodes: np.ndarray            # (N, 4) component, i, j, k
    slopes: sparse.csr_matrix    # (N, n_boxes * 6) dF/dq in 1/um
    eps_background: float
    eps_design: float
    kink_steps: np.ndarray       # (n_params,)
    dl_um: float


def _engine_reach_box(geometry) -> np.ndarray:
    """``(3, 2)`` microns: the box within which the engine counts a structure
    as reaching a voxel, its conservative bounding box (``structure_aabb``):
    a Box exactly, a Sphere its centre +- radius, every Cylinder (a sector or
    an annulus included) its axial length and its full outer ring, a Polygon
    its slab bounds and its vertex box widened by the sidewall taper band.
    An unknown shape reaches everywhere."""
    if isinstance(geometry, Box):
        c, s = np.asarray(geometry.center_um, float), np.asarray(geometry.size_um, float)
        return np.stack([c - s / 2.0, c + s / 2.0], axis=1)
    if isinstance(geometry, Sphere):
        c = np.asarray(geometry.center_um, float)
        return np.stack([c - geometry.radius_um, c + geometry.radius_um], axis=1)
    if isinstance(geometry, Cylinder):
        a = "xyz".index(geometry.axis)
        c = np.asarray(geometry.center_um, float)
        half = np.full(3, float(geometry.radius_um))
        half[a] = 0.5 * float(geometry.length_um)
        return np.stack([c - half, c + half], axis=1)
    if isinstance(geometry, Polygon):
        a = "xyz".index(geometry.axis)
        u, v = [t for t in range(3) if t != a]
        lo, hi = (float(x) for x in geometry.slab_bounds_um)
        band = abs(np.tan(geometry.sidewall_angle)) * (hi - lo)
        vertices = np.asarray(geometry.vertices_um, float)
        out = np.empty((3, 2))
        out[a] = (lo, hi)
        out[u] = (vertices[:, 0].min() - band, vertices[:, 0].max() + band)
        out[v] = (vertices[:, 1].min() - band, vertices[:, 1].max() + band)
        return out
    return np.array([[-np.inf, np.inf]] * 3)


def _structure_label(index: int, structure: Structure) -> str:
    name = f" {structure.name!r}" if structure.name else ""
    return f"structure {index}{name} ({type(structure.geometry).__name__})"


def _check_medium(medium, what: str) -> None:
    if not isinstance(medium, Medium):
        raise ValueError(f"{what} must be a plain Medium (a materials-library entry is "
                         "resolved by the simulation; pass the resolved Medium)")
    problems = []
    if medium.conductivity_s_per_m:
        problems.append("a conductivity")
    if medium.lorentz is not None or medium.poles or medium.drude:
        problems.append("dispersion poles")
    if medium.permittivity_xyz is not None:
        problems.append("an anisotropic permittivity")
    if medium.permittivity_data is not None:
        problems.append("custom permittivity data")
    if medium.pec:
        problems.append("pec")
    if problems:
        raise ValueError(f"{what} carries {', '.join(problems)}; the volume-smoothed "
                         "gradient needs a real, isotropic, non-dispersive, lossless medium")


def _refuse_device(device: Optional[str], run_kwargs: dict) -> None:
    for value in (device, run_kwargs.get("device")):
        if value is not None and not str(value).lower().startswith("cpu"):
            raise ValueError("the volume-smoothed gradient is CPU only; run it on the "
                             "local CPU solver (device=None or 'cpu')")


def _check_simulation(sim: Simulation, design, objective, monitor_name: str) -> None:
    """Guard items 1, 2, 5 (domain part) and 7, and the design's placement."""
    if not isinstance(sim, Simulation):
        raise ValueError("build_forward must return a Simulation")
    if not sim.subpixel or sim.subpixel_method != "volume":
        raise ValueError(
            "the volume-smoothed gradient needs subpixel=True and "
            "subpixel_method='volume' set on the simulation (the client default "
            f"is contour); got subpixel={sim.subpixel}, "
            f"subpixel_method={sim.subpixel_method!r}")
    if any(sim.symmetry):
        raise ValueError("symmetric gradients are not validated; give the full domain")
    if any(sim.origin_um):
        raise ValueError("inverse-design gradients need a simulation sized by hand "
                         "(size_um and grid); a domain= fit shifts the stored frame")
    if not isinstance(sim.grid, UniformMesh):
        raise ValueError("the volume-smoothed gradient requires a uniform mesh")
    if design.region.dl_um != sim.grid.dl_um:
        raise ValueError("the design region's dl_um must equal the simulation grid dl_um")
    for name in ("x", "y", "z"):
        if getattr(sim.boundaries, name) == "bloch":
            raise ValueError("Bloch boundaries are not validated for adjoint gradients")
    mins = sim._axis_min_cells()
    for a, name in enumerate("xyz"):
        if realized_cells(sim.size_um[a], sim.grid.dl_um, mins[a]) <= 1:
            raise ValueError(f"the {name} axis has one cell; the engine wraps the smoothing "
                             "voxel there (the quasi-2D rule), which this gradient does not model")
    if not isinstance(sim.background, Background):
        raise ValueError("the background must be a plain Background")
    _check_medium(design.medium, "the design medium")
    if design.medium.permittivity == sim.background.permittivity:
        raise ValueError("the design medium equals the background; there is no contrast")
    band = isinstance(objective, _BAND_OBJECTIVES)
    expected = design.region.monitor(
        objective.freqs_hz if band else objective.freq_hz, monitor_name)
    found = [m for m in sim.monitors if m.name == monitor_name]
    freqs = _objective_freqs(objective)
    if (len(found) != 1 or tuple(found[0].center_um) != tuple(expected.center_um)
            or tuple(found[0].size_um) != tuple(expected.size_um)
            or set(found[0].fields) != set(_COMPONENTS)
            or found[0].interval_space not in (None, (1, 1, 1))
            or found[0].apodization is not None
            or any(f not in found[0].freqs_hz for f in freqs)):
        raise ValueError(
            f"build_forward must include design.monitor(...) named {monitor_name!r}, "
            "recording Ex, Ey and Ez at every objective frequency")


def _design_boxes(sim: Simulation, design, params: np.ndarray) -> int:
    expected = design.structures(params)
    actual = tuple(sim.structures[-len(expected):]) if len(sim.structures) >= len(expected) else ()
    if actual != expected:
        raise ValueError("build_forward must place its argument, design.structures(p), "
                         "last in the simulation's structures, unchanged")
    return len(sim.structures) - len(expected)


def _box_faces_cells(structures, dl: float) -> Tuple[np.ndarray, np.ndarray]:
    lo = np.empty((len(structures), 3))
    hi = np.empty((len(structures), 3))
    for b, structure in enumerate(structures):
        c = np.asarray(structure.geometry.center_um, dtype=float)
        s = np.asarray(structure.geometry.size_um, dtype=float)
        lo[b] = (c - s / 2.0) / dl
        hi[b] = (c + s / 2.0) / dl
    return lo, hi


def _candidate_nodes(lo: np.ndarray, hi: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Every ``(component, i, j, k)`` whose voxel holds a moving face inside,
    or on its boundary, and overlaps that face's box across it. A face within
    ``_KINK_TOLERANCE`` of a component's voxel boundary takes both voxels it
    separates, the two one-sided slopes' voxels. ``lo``, ``hi`` are the design
    boxes' faces in cells; ``moving`` is ``(n_boxes, 3, 2)``."""
    chunks = []
    for b, a, side in zip(*np.nonzero(moving)):
        u = (lo if side == 0 else hi)[b, a]
        for c in range(3):
            o = _YEE_OFFSETS[c]
            reach = u - o[a] + 0.5
            nearest = np.round(reach)
            if abs(reach - nearest) < _KINK_TOLERANCE:
                along = np.array([int(nearest) - 1, int(nearest)])   # on a voxel boundary
            else:
                along = np.array([int(np.floor(reach))])
            ranges = []
            for t in range(3):
                if t == a:
                    ranges.append(along)
                    continue
                first = int(np.floor(lo[b, t] - o[t] - 0.5)) + 1
                last = int(np.ceil(hi[b, t] - o[t] + 0.5)) - 1
                ranges.append(np.arange(first, last + 1))
            grid = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
            chunks.append(np.column_stack([np.full(len(grid), c), grid]))
    if not chunks:
        return np.zeros((0, 4), dtype=int)
    return np.unique(np.concatenate(chunks).astype(int), axis=0)


def _layers(sim: Simulation, name: str) -> int:
    kind = getattr(sim.boundaries, name)
    if kind == "pml":
        return int(sim.pml_num_layers)
    if kind == "absorber":
        return int(sim.absorber_num_layers)
    return 0


def _kink_steps(lo: np.ndarray, hi: np.ndarray, design_start: int,
                matrix, dl: float) -> np.ndarray:
    """Per parameter, the largest step that keeps every moving face on one
    side of every kink of the smoothed permittivity: a half-cell plane on its axis, a face of
    another same-medium box on that axis whose box overlaps its own across
    it, and its own box's opposite face. ``lo``, ``hi`` are all same-medium
    boxes in cells; the design boxes start at ``design_start``."""
    dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    n_params = dense.shape[1]
    n_design = dense.shape[0] // 6
    speed = np.zeros((len(lo), 3, 2, n_params))
    speed[design_start:design_start + n_design] = dense.reshape(n_design, 3, 2, n_params) / dl
    coord = np.stack([lo, hi], axis=-1)                  # (B, 3, 2) cells
    steps = np.full(n_params, np.inf)
    moving = np.any(speed != 0, axis=-1)
    plane = _gap(np.abs(2.0 * coord - np.round(2.0 * coord)) / 2.0)
    for b, a, side in zip(*np.nonzero(moving)):
        v = speed[b, a, side]
        live = v != 0
        steps[live] = np.minimum(steps[live], plane[b, a, side] / np.abs(v[live]))
        others = [(c, s) for c in np.nonzero(_overlapping_across(lo, hi, b, a))[0]
                  for s in (0, 1)]
        others.append((b, 1 - side))
        for c, s in others:
            gap = _gap(abs(coord[b, a, side] - coord[c, a, s]))
            rate = np.abs(v - speed[c, a, s])
            live = rate > 0
            steps[live] = np.minimum(steps[live], gap / rate[live])
    return steps


def _gap(cells):
    """A distance in cells, with anything inside ``_KINK_TOLERANCE`` read as 0."""
    cells = np.asarray(cells, dtype=float)
    return np.where(cells < _KINK_TOLERANCE, 0.0, cells)


def _overlapping_across(lo: np.ndarray, hi: np.ndarray, b: int, a: int) -> np.ndarray:
    """The boxes other than ``b`` that overlap it across axis ``a`` by more
    than ``_KINK_TOLERANCE`` on both other axes (butt-joined neighbours do not)."""
    across = [t for t in range(3) if t != a]
    overlap = np.all(np.minimum(hi[:, across], hi[b, across])
                     - np.maximum(lo[:, across], lo[b, across]) > _KINK_TOLERANCE, axis=1)
    overlap[b] = False
    return overlap


def _on_kink(lo: np.ndarray, hi: np.ndarray, design_start: int,
             moving: np.ndarray) -> np.ndarray:
    """Which moving design faces ``(n_design, 3, 2)`` lie within
    ``_KINK_TOLERANCE`` of a kink: a half-cell plane on their axis, or a face on
    that axis of another same-medium box overlapping theirs across it."""
    coord = np.stack([lo, hi], axis=-1)
    out = np.zeros(moving.shape, dtype=bool)
    for b, a, side in zip(*np.nonzero(moving)):
        g = design_start + b
        q = coord[g, a, side]
        if _gap(abs(2.0 * q - np.round(2.0 * q)) / 2.0) == 0:
            out[b, a, side] = True
            continue
        near = coord[_overlapping_across(lo, hi, g, a), a, :]
        out[b, a, side] = bool(np.any(_gap(np.abs(near - q)) == 0))
    return out


def _crowding_error(nodes, crowded):
    where = nodes[np.argmax(crowded)]
    return ValueError(
        f"{int(np.sum(crowded))} voxel(s) near a moving face are clipped by more than "
        f"{_CLOSED_UNION_MAX} same-medium boxes (first: {_COMPONENTS[where[0]]} at cell "
        f"{tuple(int(v) for v in where[1:])}); the engine then samples the union on an "
        "8x8x8 lattice, which is not differentiable. Use fewer, longer boxes there")


def _side_steps(lo: np.ndarray, hi: np.ndarray, box: int, axis: int,
                side: int) -> Tuple[float, float]:
    """How far, in cells, a face on a kink may move up and down without
    reaching another kink: ``_SIDE_STEP``, or half the distance to the next
    kink on that side (a half-cell plane, a face on the same axis of a box
    overlapping this one across it, or the box's opposite face) when closer.
    Kinks within ``_KINK_TOLERANCE`` are the face's own."""
    q = (lo if side == 0 else hi)[box, axis]
    planes = (np.floor(2.0 * q) + np.arange(-1, 3)) / 2.0
    across = _overlapping_across(lo, hi, box, axis)
    faces = np.concatenate([lo[across, axis], hi[across, axis],
                            [(hi if side == 0 else lo)[box, axis]]])
    kinks = np.concatenate([planes, faces]) - q
    up = kinks[kinks > _KINK_TOLERANCE]
    down = -kinks[kinks < -_KINK_TOLERANCE]
    return (min(_SIDE_STEP, 0.5 * float(up.min())) if up.size else _SIDE_STEP,
            min(_SIDE_STEP, 0.5 * float(down.min())) if down.size else _SIDE_STEP)


def _one_sided_mean(nodes: np.ndarray, lo: np.ndarray, hi: np.ndarray, box: int,
                    axis: int, side: int) -> np.ndarray:
    """The slope of each node's fill with respect to one face on a kink: the
    mean of the slopes with the face moved to either side by
    :func:`_side_steps`, short of any other kink, where each is the one-sided
    slope (the fill is linear in the face between kinks). A mirror-symmetric
    design keeps a symmetric gradient, and a central difference straddling
    the kink approximates this mean."""
    total = np.zeros(len(nodes))
    up, down = _side_steps(lo, hi, box, axis, side)
    for sign, step in ((1.0, up), (-1.0, down)):
        moved_lo, moved_hi = lo.copy(), hi.copy()
        (moved_lo if side == 0 else moved_hi)[box, axis] += sign * step
        vlo, vhi, count, full, slots = _members(nodes, moved_lo, moved_hi)
        crowded = (count > _CLOSED_UNION_MAX) & ~full
        if np.any(crowded):
            raise _crowding_error(nodes, crowded)
        _, slopes = _slot_fill(vlo, vhi, moved_lo, moved_hi, slots, full)
        total += np.sum(np.where(slots == box, slopes[:, :, axis, side], 0.0), axis=1)
    return 0.5 * total


def _volume_model(sim: Simulation, design, params: np.ndarray, matrix,
                  objective, monitor_name: str) -> _VolumeModel:
    """Every refusal of the guard, then the affected nodes and ``dF/dq``."""
    _check_simulation(sim, design, objective, monitor_name)
    start = _design_boxes(sim, design, params)
    n_design = len(sim.structures) - start
    dl = sim.grid.dl_um
    region = design.region
    _validate_pml_clear(sim, region, objective)
    same = [i for i, s in enumerate(sim.structures)
            if isinstance(s.geometry, Box) and s.medium == design.medium]
    lo, hi = _box_faces_cells([sim.structures[i] for i in same], dl)
    design_start = len(same) - n_design
    dense = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    moving = np.any(dense != 0, axis=1).reshape(n_design, 3, 2)
    nodes = _candidate_nodes(lo[design_start:], hi[design_start:], moving)
    vlo, vhi, count, full, slots = _members(nodes, lo, hi)
    crowded = (count > _CLOSED_UNION_MAX) & ~full
    if np.any(crowded):
        raise _crowding_error(nodes, crowded)
    fill, slot_slopes = _slot_fill(vlo, vhi, lo, hi, slots, full)
    kinked = _on_kink(lo, hi, design_start, moving)
    # Map slot slopes to design faces; slopes of fixed boxes are not wanted,
    # and a face on a kink takes the mean of its one-sided slopes instead.
    entry_nodes, cols, vals = [], [], []
    for s in range(_CLOSED_UNION_MAX):
        box = slots[:, s] - design_start
        mine = box >= 0
        for a in range(3):
            for side in range(2):
                value = slot_slopes[:, s, a, side]
                keep = (mine & (np.abs(value) > _SLOPE_FLOOR)
                        & moving[np.maximum(box, 0), a, side]
                        & ~kinked[np.maximum(box, 0), a, side])
                entry_nodes.append(nodes[keep])
                cols.append(box[keep] * 6 + a * 2 + side)
                vals.append(value[keep] / dl)
    for b, a, side in zip(*np.nonzero(kinked)):
        one = np.zeros_like(moving)
        one[b, a, side] = True
        near = _candidate_nodes(lo[design_start:], hi[design_start:], one)
        value = _one_sided_mean(near, lo, hi, design_start + b, a, side)
        keep = np.abs(value) > _SLOPE_FLOOR
        entry_nodes.append(near[keep])
        cols.append(np.full(int(np.sum(keep)), b * 6 + a * 2 + side))
        vals.append(value[keep] / dl)
    entry_nodes = np.concatenate(entry_nodes) if entry_nodes else np.zeros((0, 4), dtype=int)
    cols = np.concatenate(cols).astype(int) if cols else np.zeros(0, dtype=int)
    vals = np.concatenate(vals) if vals else np.zeros(0)
    nodes, rows = (np.unique(entry_nodes, axis=0, return_inverse=True) if len(entry_nodes)
                   else (np.zeros((0, 4), dtype=int), np.zeros(0, dtype=int)))
    slopes = sparse.csr_matrix((vals, (np.ravel(rows), cols)),
                               shape=(len(nodes), n_design * 6))
    slopes.sum_duplicates()
    vlo, vhi = _voxels(nodes)
    # Guard item 3: every structure whose engine bounding box comes within one
    # cell of an affected voxel is a same-medium Box (a curved or polygon
    # piece in reach, even with no fill, sends the engine to the sampled
    # union; another medium to the census or the multiphase blend).
    if nodes.size:
        reach_lo = vlo.min(axis=0) - 1.0
        reach_hi = vhi.max(axis=0) + 1.0
        same_set = set(same)
        for index, structure in enumerate(sim.structures):
            if index in same_set:
                continue
            bounds = _engine_reach_box(structure.geometry) / dl
            if np.any(bounds[:, 1] < reach_lo) or np.any(bounds[:, 0] > reach_hi):
                continue
            near = np.all((bounds[None, :, 1] >= vlo - 1.0) & (bounds[None, :, 0] <= vhi + 1.0),
                          axis=1)
            if np.any(near):
                what = ("a Box of another medium" if isinstance(structure.geometry, Box)
                        else "not a Box")
                raise ValueError(
                    f"{_structure_label(index, structure)} is {what}, and its bounding box as "
                    "the solver draws it (for a Cylinder the full ring, whatever its angles; "
                    "for a Polygon the box of its vertices widened by its sidewall slope) "
                    "comes within one cell of a voxel a moving face touches. There the solver "
                    "mixes the materials in a way this gradient does not differentiate. Keep "
                    "that box a cell clear of the design, or draw same-medium pieces as Boxes "
                    "of the design medium")
    # Guard item 5: one cell from every wall and outside the PML or absorber.
    n_cells = [realized_cells(sim.size_um[a], dl, m) for a, m in enumerate(sim._axis_min_cells())]
    for a, name in enumerate("xyz"):
        margin = max(1, _layers(sim, name))
        if nodes.size and (vlo[:, a].min() < margin or vhi[:, a].max() > n_cells[a] - margin):
            raise ValueError(
                f"a voxel a moving face smooths lies within {margin} cell(s) of the {name} wall "
                "(the PML or absorber slab, or the engine's clamp of voxels at a wall); move the "
                "design inward")
    # Guard item 6: every affected node is recorded by the design monitor.
    cells = np.array(region.cells)
    outside = np.any((nodes[:, 1:] < cells[:, 0]) | (nodes[:, 1:] > cells[:, 1]), axis=1)
    if np.any(outside):
        where = nodes[np.argmax(outside)]
        raise ValueError(
            f"{int(np.sum(outside))} node(s) a moving face smooths lie outside the design "
            f"region (first: {_COMPONENTS[where[0]]} at cell {tuple(int(v) for v in where[1:])}, "
            f"region cells {tuple(tuple(c) for c in region.cells)}); enlarge the region "
            "(BoxWidthProfile.on_grid's max_width_um or BoxDesign.on_grid's bounds_um)")
    kinks = _kink_steps(lo, hi, design_start, matrix, dl)
    return _VolumeModel(nodes=nodes, slopes=slopes,
                        eps_background=float(sim.background.permittivity),
                        eps_design=float(design.medium.permittivity),
                        kink_steps=kinks, dl_um=dl)


def _node_values(result, monitor_name: str, freq_hz: float, model: _VolumeModel
                 ) -> np.ndarray:
    """The complex DFT field at every affected node, from the design monitor."""
    da = result[monitor_name].sel(f=freq_hz)
    index = [np.rint(np.asarray(da.coords[key], dtype=float) / model.dl_um).astype(int)
             for key in "xyz"]
    out = np.zeros(len(model.nodes), dtype=complex)
    for c, name in enumerate(_COMPONENTS):
        mine = model.nodes[:, 0] == c
        if not np.any(mine):
            continue
        values = np.asarray(da.sel(component=name).values)
        position = []
        for a in range(3):
            want = model.nodes[mine, a + 1]
            at = np.searchsorted(index[a], want)
            at = np.minimum(at, len(index[a]) - 1)
            if np.any(index[a][at] != want):
                raise RuntimeError(
                    f"the design monitor {monitor_name!r} did not record every node a moving "
                    "face smooths; the gradient would be incomplete")
            position.append(at)
        out[mine] = values[position[2], position[1], position[0]]
    return out


def _assembler(model: _VolumeModel, monitor_name: str):
    contrast = model.eps_design - model.eps_background

    def assemble(forward, adjoint, coeff, freq_hz, factor):
        product = (_node_values(forward, monitor_name, freq_hz, model)
                   * _node_values(adjoint, monitor_name, freq_hz, model))
        return np.real(factor * coeff * (model.slopes.T @ product)) * contrast
    return assemble


def _adjoint_check(forward_sim: Simulation):
    def check(adjoint_sim: Simulation) -> None:
        for name in _RASTER_FIELDS:
            if getattr(adjoint_sim, name) != getattr(forward_sim, name):
                raise RuntimeError(
                    f"the adjoint simulation's {name} differs from the forward run's, so it "
                    "would smooth the permittivity differently and the gradient would not hold")
    return check


# ---------------------------------------------------------------------------
# Public driver
# ---------------------------------------------------------------------------

@dataclass
class SubpixelGradientResult(ParametricGradientResult):
    """Objective and ``dJ/dp`` through the volume-average subpixel smoothing.

    A :class:`ParametricGradientResult` whose ``rho`` holds the box face
    coordinates ``(n_boxes, 3, 2)`` in microns, ``jacobian`` is
    ``d faces / d p`` with shape ``(n_boxes * 6, len(p))`` and
    ``density_gradient.grad`` is ``dJ / d faces`` in ``rho.ravel()`` order
    (per micron), so ``grad = jacobian.T @ density_gradient.grad`` as in the
    parametric path. A face no parameter moves is not assembled and reads 0
    there. ``kink_steps[j]`` is the largest step along parameter ``j`` alone
    that keeps every moving face on one side of every kink of the smoothed
    permittivity (a
    half-cell plane, another same-medium box's face across which the boxes
    overlap, its own box's opposite face); a central difference within it
    sees a permittivity linear in a parameter that moves faces linearly. ``nodes``
    counts the Yee component nodes the moving faces smooth.
    """

    kink_steps: Optional[np.ndarray] = None
    nodes: int = 0


def _face_jacobian(design, params: np.ndarray, n_faces: int):
    raw = design.jacobian(params)
    if sparse.issparse(raw):
        matrix = sparse.csr_matrix(raw, dtype=float)
        finite = np.all(np.isfinite(matrix.data))
    else:
        matrix = np.asarray(raw, dtype=float)
        finite = np.all(np.isfinite(matrix))
    if matrix.shape != (n_faces, params.size):
        raise ValueError(f"the design's jacobian(p) must have shape ({n_faces}, {params.size}) "
                         f"in faces(p).ravel() order; got {matrix.shape}")
    if not finite:
        raise ValueError("the design's jacobian(p) is not finite")
    return matrix, design.jacobian_method


def _labelled(text: str, label: str) -> str:
    """A warning or refusal of a multi-case corner names its case."""
    return f"case {label!r}: {text}" if label else text


def _check_face_jacobian(design, params: np.ndarray, matrix, label: str = "") -> None:
    """Warn when a caller's face Jacobian disagrees with differences of its
    face map, with the parametric path's spot check (no solve)."""
    if design.jacobian_method != "analytic, supplied by the caller":
        return
    check = _spot_check_sparse_jacobian if sparse.issparse(matrix) else _spot_check_jacobian
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check(lambda q: design.faces(q).ravel(), params, getattr(design, "fd_step", 1e-4),
              matrix)
    for caught_warning in caught:
        found = re.search(r"parameter\(s\) (\[[^\]]*\]), by up to (\S+) of the",
                          str(caught_warning.message))
        if found is None:
            warnings.warn(_labelled(str(caught_warning.message), label),
                          caught_warning.category, stacklevel=caller_stacklevel())
            continue
        warnings.warn(_labelled(
            f"face_jacobian(p) disagrees with differences of face_map(p) for parameter(s) "
            f"{found.group(1)}, by up to {found.group(2)} of the largest slope; check its "
            "units, sign and flattening order (n_boxes * 6 rows in faces(p).ravel() order, "
            "box, then axis, then lo and hi) before paying for solves", label),
            UserWarning, stacklevel=caller_stacklevel())


def _prepared(build_forward, design, objective, p, device, run_kwargs, monitor_name,
              label: str = ""):
    params = _parameter_vector(p)
    try:
        _check_medium(design.medium, "the design medium")
        faces = design.faces(params)
        matrix, method = _face_jacobian(design, params, faces.size)
        _check_face_jacobian(design, params, matrix, label)
        options = dict(run_kwargs or {})
        options.setdefault("quiet", True)
        if device is not None:
            options["device"] = device
        _refuse_device(device, options)
        sim = build_forward(design.structures(params))
        model = _volume_model(sim, design, params, matrix, objective, monitor_name)
    except ValueError as exc:
        if not label:
            raise
        raise ValueError(_labelled(str(exc), label)) from exc
    return params, faces, matrix, method, options, sim, model


def subpixel_value_and_gradient(
    build_forward: BuildStructures,
    design: Union[BoxDesign, BoxWidthProfile],
    objective,
    p,
    *,
    device: Optional[str] = None,
    run_kwargs: Optional[dict] = None,
    monitor_name: str = "design_region",
    _case_label: str = "",
) -> SubpixelGradientResult:
    """Return the objective and ``dJ/dp`` with volume-average subpixel
    smoothing on in both solves.

    ``build_forward(structures)`` receives ``design.structures(p)`` and
    returns the forward :class:`~photonhub.Simulation`, with those boxes
    last, ``design.monitor(freq)`` among its monitors (named
    ``monitor_name``; ``design.monitor(objective.freqs_hz)`` for a
    :class:`~photonhub.BroadbandModeTransmission` or
    :class:`~photonhub.MultiPortModeTransmission`), the objective's monitors,
    and ``subpixel=True, subpixel_method="volume"`` set explicitly. One
    forward and one adjoint solve give ``dJ/dq`` for every moving box face
    ``q`` (module docstring), and ``dJ/dp = (dq/dp)^T dJ/dq``. The objective
    is a :class:`~photonhub.ModeTransmission`,
    :class:`~photonhub.BroadbandModeTransmission`,
    :class:`~photonhub.MultiPortModeTransmission`,
    :class:`~photonhub.ModePower` or :class:`~photonhub.PointIntensity`; the
    adjoint sources, the leapfrog coefficient, the broadband taps and the run
    settings, the stop rule included, are those of
    :func:`~photonhub.value_and_gradient`, and the adjoint simulation is the
    forward one with only its sources, monitors and (broadband) run window
    replaced, which is checked before it runs.

    Refused before any solve, each with a ``ValueError`` naming the cause:
    smoothing other than ``subpixel_method="volume"``; a design medium or
    background with a conductivity, poles, anisotropy, custom data or pec;
    any structure other than a Box of the design medium whose bounding box,
    as the solver draws it, comes within one cell of a voxel a moving face
    touches (for a Cylinder that box is the full ring whatever its angles,
    for a Polygon the box of its vertices widened by its sidewall slope;
    there the solver mixes the materials in a way this gradient does not
    differentiate); more than four same-medium boxes clipping such a voxel
    (the limit of the solver's exact union of boxes); such a voxel within one cell of
    a wall or inside a PML or absorber slab, or a one-cell axis; a node a
    moving face smooths outside the design monitor; a graded mesh, symmetry,
    a ``domain=`` fit, Bloch boundaries or a GPU device; and the checks of
    :func:`~photonhub.value_and_gradient` on PML and port placement.

    Kinks. Between kinks the smoothed permittivity is linear in each face.
    A face on a kink (within 1e-9 cell of a half-cell plane, as whole-cell
    widths about a guide centred on a grid node put every width face, or of
    another same-medium box's face across which the boxes overlap) leaves the
    objective with no derivative; the gradient then takes the mean of the two
    one-sided slopes, which keeps a mirror-symmetric design's gradient
    symmetric and is what a central difference straddling the kink
    approximates. A warning names every parameter whose move takes such a
    face across its kink; a tie whose two faces move together under a
    parameter is smooth along it, takes the mean too, and does not warn.
    ``kink_steps`` in the result gives each parameter's distance to its
    nearest kink.

    Port modes. Both runs smooth the port guides too. The objective's port
    modes are readout weights: the gradient is exact for whichever modes it
    holds, and the choice changes only how T relates to the power
    transmission. :class:`~photonhub.ModeTransmission` recommends modes
    solved on the staircase permittivity (``supersample=1``), and warns at
    construction about smoothed ones, for the subpixel-off path; with volume
    smoothing neither the staircase nor the smoothed solve is exactly the
    solver's own guide mode, and that warning does not apply. The record
    below used ``supersample=1`` modes.

    Validation. The fill model reproduces the engine's smoothed permittivity
    to 1e-12 relative on a test scene of butt-joined, overlapping and
    four-fold corner boxes, checked by both test suites. Against central
    differences of real solves with the same smoothing, on a 3D silicon
    junction in oxide whose section is a 22-segment :class:`BoxWidthProfile`
    (nine parameters: eight widths and the thickness; 0.044 um uniform mesh,
    volume subpixel averaging, no dispersion, PML of 6 cells on every axis,
    3000 fixed steps, shutoff 0), the gradient agreed to 4.9e-5 relative L2
    for :class:`~photonhub.ModeTransmission` at the finest of steps 0.008,
    0.004 and 0.002 um, which contract as second-order differences (ratio
    3.91), and to 3.1e-5 for a three-frequency
    :class:`~photonhub.BroadbandModeTransmission`. :class:`~photonhub.ModePower`
    and :class:`~photonhub.PointIntensity` (an electric and a magnetic
    component) were compared with real solves on a smaller strip scene. Keep
    a finite-difference step below the parameter's ``kink_steps`` and above
    the rounding floor of the solves; :func:`subpixel_finite_difference_check`
    runs the comparison.
    """
    return _gradient(_prepared(build_forward, design, objective, p, device, run_kwargs,
                               monitor_name, _case_label), design, objective, monitor_name,
                     _case_label)


def _gradient(prepared, design, objective, monitor_name: str,
              label: str = "") -> SubpixelGradientResult:
    """The two solves and the chain rule, on a scene :func:`_prepared` passed;
    ``label`` names a multi-case corner in its warning."""
    params, faces, matrix, method, options, sim, model = prepared
    if np.any(model.kink_steps == 0):
        warnings.warn(_labelled(
            f"parameter(s) {np.flatnonzero(model.kink_steps == 0).tolist()} move a face that "
            "sits on a kink of the smoothed permittivity (within 1e-9 cell of a half-cell "
            "plane, or of another same-medium box's face across which the boxes overlap). "
            "The objective has no derivative there; the gradient is the mean of the two "
            "one-sided slopes, which a central difference straddling the kink approximates",
            label), UserWarning, stacklevel=caller_stacklevel())
    assemble = _assembler(model, monitor_name)
    check = _adjoint_check(sim)
    if isinstance(objective, _BAND_OBJECTIVES):
        density = _broadband_value_and_gradient(
            sim, design.region, objective, options, monitor_name,
            assemble=assemble, check_adjoint=check)
    else:
        density = _single_frequency_gradient(
            sim, design.region, objective, options, monitor_name,
            assemble=assemble, check_adjoint=check, subpixel_volume=True)
    grad = np.asarray(matrix.T @ np.asarray(density.grad, dtype=float).ravel(),
                      dtype=float).ravel()
    return SubpixelGradientResult(
        value=density.value, grad=grad, params=params, rho=faces, jacobian=matrix,
        jacobian_method=method, density_gradient=density,
        kink_steps=model.kink_steps, nodes=int(len(model.nodes)))


def subpixel_finite_difference_check(
    build_forward: BuildStructures,
    design: Union[BoxDesign, BoxWidthProfile],
    objective,
    p,
    h: float,
    *,
    indices: Optional[Tuple[int, ...]] = None,
    device: Optional[str] = None,
    run_kwargs: Optional[dict] = None,
) -> FiniteDifferenceResult:
    """Compare :func:`subpixel_value_and_gradient` with central differences of
    real volume-smoothed solves.

    Each checked parameter takes two forward solves, at ``p[i] + h`` and
    ``p[i] - h``, re-rendered with ``design.structures`` and built with
    ``build_forward``; every one is put through the same guard before any
    solve, and every one keeps ``subpixel_method="volume"``. ``h`` is in the
    parameter's own unit (microns for widths). It warns when ``h`` reaches a
    checked parameter's ``kink_steps``, where the difference straddles a kink
    of the smoothed permittivity and is not a derivative. The objective value, every plus
    and minus value, every solve length and the face Jacobian are recorded.
    """
    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be positive and finite")
    params = _parameter_vector(p)
    selected = tuple(range(params.size)) if indices is None else tuple(indices)
    if not selected or len(set(selected)) != len(selected) or any(
            i < 0 or i >= params.size for i in selected):
        raise ValueError("indices must be nonempty unique valid parameter indices")
    options = _fd_options(device, run_kwargs)
    _refuse_device(device, options)
    base = _prepared(build_forward, design, objective, params, device, options,
                     "design_region")
    base_model = base[-1]
    legs = {}
    for i in selected:
        for sign in (1, -1):
            perturbed = params.copy()
            perturbed[i] += sign * h
            matrix, _ = _face_jacobian(design, perturbed, design.faces(perturbed).size)
            sim = build_forward(design.structures(perturbed))
            _volume_model(sim, design, perturbed, matrix, objective, "design_region")
            legs[(i, sign)] = sim
    crossing = [i for i in selected if h >= base_model.kink_steps[i]]
    if crossing:
        warnings.warn(
            f"h={h:g} reaches a kink of the smoothed permittivity for parameter(s) {crossing} "
            f"(kink_steps "
            f"{[float(base_model.kink_steps[i]) for i in crossing]}): a moving face crosses a "
            "half-cell plane or another box's face, so the difference is not a derivative",
            UserWarning, stacklevel=caller_stacklevel())
    adj = _gradient(base, design, objective, "design_region")

    def keep_volume(sim):
        if not sim.subpixel or sim.subpixel_method != "volume":
            raise RuntimeError("a finite-difference simulation lost the volume smoothing")
        return sim

    fd, lengths, values = _central_differences(
        lambda sim: sim, objective, selected, h, lambda i, sign: legs[(i, sign)],
        options, prepare=keep_volume)
    return _fd_result(selected, h, adj.grad[list(selected)], fd, lengths, values,
                      adj.density_gradient, jacobian=adj.jacobian)


# ---------------------------------------------------------------------------
# Fabrication corners: one multi-case case per corner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SubpixelCaseEvaluator:
    """The evaluator of a volume-smoothed box case of
    :func:`~photonhub.multi_case_value_and_gradient`, as
    :func:`subpixel_case` builds it.

    Called with the evaluator signature of
    :class:`~photonhub.SimulationCase` (that of
    :func:`~photonhub.parametric_value_and_gradient`), it ignores ``region``,
    ``expand``, ``jacobian`` and ``fd_step`` and returns
    :func:`subpixel_value_and_gradient` of its own ``design``. Its fields are
    what the checkpoint of :func:`~photonhub.optimize_multi_case` reads of it:
    the design (its bias included, so two corners never share a stored
    evaluation), the monitor name and the case's ``label``. The label
    prefixes every warning and refusal this module raises for the case (a
    kink, a face-Jacobian mismatch, a guard refusal), each raised where it
    arises, before the solves, so it names its corner. It supplies the three
    optional methods of :class:`~photonhub.SimulationCase`: the face
    coordinates at ``p`` as the rendering, the scene ``build_forward`` makes
    without the design boxes as the reference scene, and one forward solve
    at each perturbed point of a finite difference, put through the same
    refusals as the gradient's solves.
    """

    design: Union[BoxDesign, BoxWidthProfile]
    monitor_name: str = "design_region"
    label: str = ""

    def __call__(self, build_forward, region, objective, p, expand=None, *, jacobian=None,
                 fd_step=None, device=None, run_kwargs=None, check_jacobian=True):
        """:func:`subpixel_value_and_gradient` of this case's design at ``p``."""
        return subpixel_value_and_gradient(
            build_forward, self.design, objective, p, device=device, run_kwargs=run_kwargs,
            monitor_name=self.monitor_name, _case_label=self.label)

    def case_rendering(self, p) -> np.ndarray:
        """The design's face coordinates at ``p``, ``(n_boxes, 3, 2)`` microns."""
        return self.design.faces(p)

    def case_reference_scenes(self, build_forward) -> Tuple[Simulation, ...]:
        """The scene without the design boxes, ``build_forward(())``: it holds
        everything of the case's scene but the design, which the rendering
        and this evaluator's fields fix. It captures what ``build_forward``
        builds whatever its argument; a ``build_forward`` that derives other
        parts of the scene from the boxes it is given is not captured there
        (only the boxes themselves are, through the rendering), and one that
        needs at least one box cannot be fingerprinted, so a checkpoint
        refuses the case."""
        try:
            scene = build_forward(())
        except Exception as exc:  # noqa: BLE001 - re-raised with the reason
            raise ValueError(_labelled(
                "the checkpoint fingerprints the scene as build_forward of no design boxes, "
                f"build_forward(()), which raised {type(exc).__name__}: {exc}. Let "
                "build_forward accept an empty tuple to checkpoint this case", self.label)
            ) from exc
        return (scene,)

    def case_forward_value(self, build_forward, objective, p, *, device=None,
                           run_kwargs=None) -> Tuple[float, Optional[int]]:
        """The objective at ``p`` from one forward solve with volume
        smoothing, and the solve's length, after the refusals of
        :func:`subpixel_value_and_gradient` (no adjoint solve)."""
        params = _parameter_vector(p)
        try:
            matrix, _ = _face_jacobian(self.design, params, self.design.faces(params).size)
            options = _fd_options(device, run_kwargs)
            _refuse_device(device, options)
            sim = build_forward(self.design.structures(params))
            _volume_model(sim, self.design, params, matrix, objective, self.monitor_name)
        except ValueError as exc:
            if not self.label:
                raise
            raise ValueError(_labelled(str(exc), self.label)) from exc
        with tempfile.TemporaryDirectory(prefix="photonhub-corner-") as directory:
            result = _idz.run_local(sim, **{**options, "output_dir": Path(directory) / "forward"})
            if result.aborted:
                raise RuntimeError(f"forward run aborted: {result.abort_reason}")
            value = float(objective.value(result))
        return value, result.steps_run


def subpixel_case(name: str, build_forward: BuildStructures,
                  design: Union[BoxDesign, BoxWidthProfile], objective, *,
                  weight: float = 1.0, device: Optional[str] = None,
                  run_kwargs: Optional[dict] = None,
                  monitor_name: str = "design_region"):
    """A :class:`~photonhub.SimulationCase` whose value and gradient come from
    :func:`subpixel_value_and_gradient`, for
    :func:`~photonhub.multi_case_value_and_gradient`,
    :func:`~photonhub.multi_case_finite_difference_check` and
    :func:`~photonhub.optimize_multi_case`.

    ``build_forward``, ``design`` and ``objective`` are those of
    :func:`subpixel_value_and_gradient`; ``weight``, ``device`` and
    ``run_kwargs`` are the case's, as in
    :class:`~photonhub.SimulationCase`. Fabrication corners are cases whose
    designs differ only in their bias, each of them
    ``dataclasses.replace(profile, bias_um=dy)`` of one
    :class:`BoxWidthProfile`, whose ``build_forward`` may bias the
    structures outside the design too::

        corners = [ph.subpixel_case(f"bias {dy:+g}", build[dy],
                                    dataclasses.replace(profile, bias_um=dy),
                                    objective[dy])
                   for dy in (-0.011, 0.0, 0.011)]
        result = ph.multi_case_value_and_gradient(corners, p, reduction="softmin")

    Every corner has its own kinks (its faces sit elsewhere), so pick a
    finite-difference step below every corner's ``kink_steps``;
    :func:`~photonhub.multi_case_finite_difference_check` warns, naming the
    corner, when it does not, and reads each perturbed point from one
    forward solve. The
    design region must hold every corner's faces: size it for the widest
    corner (``max_width_um`` of :meth:`BoxWidthProfile.on_grid` with twice
    the largest bias added). The checkpoint of
    :func:`~photonhub.optimize_multi_case` keys a corner by its face
    coordinates at ``p``, its design (bias included), its scene without the
    design and its objective, so two corners never share a stored
    evaluation. That scene is ``build_forward(())``: with a checkpoint,
    ``build_forward`` must accept an empty tuple, and what it derives from
    the boxes it is given, other than the boxes themselves, is not in the
    key.
    """
    from .multi_case import SimulationCase

    if not isinstance(design, _BoxDesignBase):
        raise ValueError("design must be a BoxDesign or a BoxWidthProfile")
    evaluator = SubpixelCaseEvaluator(design=design, monitor_name=monitor_name, label=name)
    return SimulationCase(name=name, build_forward=build_forward, region=design.region,
                          objective=objective, expand=evaluator.case_rendering,
                          weight=weight, device=device, run_kwargs=run_kwargs,
                          evaluator=evaluator)
