"""Compile :class:`~photonhub.components.monitors.FarFieldMonitor`
declarations into the face monitors the solver records, and check them.

Client side only: the faces are ordinary ``field_dft`` monitors, and the
recipe :func:`~photonhub.analysis.far_field` reads them back with (the faces,
their outward normals, the medium they sit in, the declared geometry) is
client state, written beside the run's wire document like declared ports
(:func:`~photonhub.components.frame.client_state`).

How a surface is recorded, on the grid lines ``q`` of each axis (with the
closing node, the mesher's lines as the solver realizes them):

* A face normal to ``a`` sits on the grid line ``k`` nearest its plane and
  is recorded one cell thick, base nodes ``k`` and ``k + 1`` (its region runs
  from the quarter point of cell ``k`` to that of cell ``k + 1``, which every
  component snaps to), so E and H can be brought onto one surface.
* Box faces cover base nodes ``lo - 1 .. hi + 1`` along each in-plane axis,
  one cell past the box, at every cell. A single plane covers the nodes
  nearest its extent (or the PML-free interior) and may take an in-plane
  stride from ``pts_per_wlen``.
* An open box (``exclude``) records the faces kept exactly as the closed box
  would, one cell past the box on the open side too; the recipe keeps the
  declared plane of each face left out, and ``far_field`` cuts the kept
  faces there (not on a grid line, which would move the open edge with the
  mesh).
* A plane's edge window spans the plane's declared extent (its
  ``size_um``, or the PML-free interior), mirrored across a symmetry
  plane.
* With symmetry planes (each at coordinate 0 of the run's frame, the
  domain's first grid line) only the kept part is recorded: along such an
  axis a face starts on the plane (node 0), and the box face on the far side
  is not recorded (``far_field`` reads it as the mirror image of the near
  one). The recipe keeps the planes.
* A closed box whose recorded faces reach an interface of planar layers
  (``Box`` structures spanning the whole domain along two axes) is
  compiled across the stack: its faces are recorded as any box's, every
  cell they record must hold the stack's medium, and the recipe keeps the
  stack (its axis, interfaces and each layer's index per frequency) in
  place of one medium, which ``far_field`` projects through.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..analysis._constants import _TANGENTIAL as FACE_FIELDS
from ..constants import c0 as _C0
from ._bounds import geometry_bounds_um
from .grid import _YEE_OFFSETS_BY_COMPONENT as _YEE_OFFSETS
from .grid import EngineSnap
from .monitors import FarFieldMonitor, ProfileMonitor, far_field_face_name

_AXES = "xyz"

#: The graded-mesh scope the projection's asymmetry is shown for (with
#: SOURCE_CLEARANCE_WAVELENGTHS): every box face at least this many
#: wavelengths (in its medium) from the nearest grid line where the cell
#: size changes, along its normal, on either side, measured from both of the
#: face's recorded sample planes.
FACE_CLEARANCE_WAVELENGTHS = 0.35
#: ... and every source at least this many wavelengths from the nearest
#: grid line where the cell size changes: a point source along each axis, a
#: source plane (a launch sheet, a plane wave, a mode source, a TF/SF face)
#: along its normal. Nearer, the field a source radiates is itself
#: asymmetric: in a vacuum dipole box at 30
#: background cells per wavelength the front/back asymmetry reaches 1.085 %
#: of the peak with the dipole just past the edge of a region refined three
#: times (0.92 % twice), against at most about 0.7 % for sources clear of
#: every change.
SOURCE_CLEARANCE_WAVELENGTHS = 0.1
#: A grid line where the two cells either side differ by more than this
#: fraction is a change of cell size. A grading gentler than this per cell
#: never counts, however far it stretches the cells in total; the graded
#: scope was measured on the SDK mesher's grading of up to 1.4 per cell.
CHANGE_RTOL = 0.01
#: A source or structure this many cells from a face's innermost recorded
#: sample: the readout's error grows sharply within about one cell.
NEAR_CELLS = 2


def _who(mon: FarFieldMonitor) -> str:
    return f"FarFieldMonitor {mon.name!r}"


def _side(axis: str, sign: float) -> str:
    return f"{'+' if sign > 0 else '-'}{axis}"


def _quarter(q: np.ndarray, i: int) -> float:
    """The quarter point of cell ``i``: a region edge there snaps to base node
    ``i`` on every Yee sublattice."""
    return float(q[i] + 0.25 * (q[i + 1] - q[i]))


def _nearest(q: np.ndarray, value: float) -> int:
    """The base node (not the closing one) nearest ``value``."""
    return int(np.argmin(np.abs(q[:-1] - float(value))))


def changes(q: np.ndarray, rtol: float = CHANGE_RTOL) -> np.ndarray:
    """The grid lines of ``q`` (with its closing node) where the cell size
    changes: the cells either side differ by more than ``rtol``."""
    d = np.diff(np.asarray(q, dtype=np.float64))
    if d.size < 2:
        return np.empty(0)
    return np.asarray(q)[np.nonzero(np.abs(d[1:] / d[:-1] - 1.0) > rtol)[0] + 1]


def distance_to_change(q: np.ndarray, lo: float, hi: Optional[float] = None) -> float:
    """The distance (um) from the interval ``lo .. hi`` (a point when ``hi``
    is None) along one axis to the nearest grid line of ``q`` where the cell
    size changes (:func:`changes`); 0 when one lies inside it, ``inf`` when
    the axis has none."""
    ch = changes(q)
    if not ch.size:
        return math.inf
    hi = lo if hi is None else hi
    return float(np.min(np.maximum(0.0, np.maximum(lo - ch, ch - hi))))


def face_clearance(q: np.ndarray, k: int) -> float:
    """A box face's clearance along its normal (um): from its two recorded
    sample planes, ``q[k]`` and ``q[k + 1]``, to the nearest grid line where
    the cell size changes, on either side; ``inf`` when there is none."""
    return min(distance_to_change(q, float(q[k])), distance_to_change(q, float(q[k + 1])))


def _cull(structures, lo, hi):
    """The structures whose outer bounds reach the region ``lo .. hi``."""
    out = []
    for st in structures:
        try:
            b = geometry_bounds_um(st.geometry)
        except (TypeError, ValueError, AttributeError):
            out.append(st)                      # never cull what cannot be bounded
            continue
        if all(b[a][1] >= lo[a] and b[a][0] <= hi[a] for a in range(3)):
            out.append(st)
    return out


class _Face:
    """One face being compiled: its normal axis and outward sign, its normal
    base node ``k`` and its in-plane base-node spans, its stride."""

    def __init__(self, mon: FarFieldMonitor, axis: str, sign: float, k: int,
                 spans: Dict[str, Tuple[int, int]], box: bool):
        self.mon, self.axis, self.sign, self.k, self.spans, self.box = mon, axis, sign, k, spans, box
        self.name = far_field_face_name(mon.name, axis, sign)
        self.stride = {a: 1 for a in _AXES}
        self.n: Optional[np.ndarray] = None
        #: a box face: the box's grid lines per axis, ``(lo, hi)`` base nodes
        #: (along a mirrored axis ``lo`` is the symmetry plane, node 0)
        self.box_nodes: Optional[Dict[str, Tuple[int, int]]] = None

    @property
    def where(self) -> str:
        return f"face {self.name!r} (normal to {_side(self.axis, self.sign)})"

    def node_span(self, a: str) -> Tuple[int, int]:
        return (self.k, self.k + 1) if a == self.axis else self.spans[a]

    def region(self, q) -> Tuple[List[float], List[float]]:
        """The recorded slab, ``lo`` and ``hi`` per axis (um): from the first
        node to the end of the cell of the last (where its half-offset
        components sit)."""
        lo, hi = [], []
        for a in _AXES:
            i0, i1 = self.node_span(a)
            lo.append(float(q[a][i0]))
            hi.append(float(q[a][i1 + 1]))
        return lo, hi

    def innermost(self, q) -> Tuple[int, float]:
        """The base node and coordinate of the sample on the side away from
        the direction the face radiates into."""
        i = self.k if self.sign > 0 else self.k + 1
        return i, float(q[self.axis][i])

    def monitor(self, q) -> ProfileMonitor:
        center, size = [0.0] * 3, [0.0] * 3
        for ia, a in enumerate(_AXES):
            i0, i1 = self.node_span(a)
            e0, e1 = _quarter(q[a], i0), _quarter(q[a], i1)
            center[ia], size[ia] = 0.5 * (e0 + e1), e1 - e0
        stride = tuple(self.stride[a] for a in _AXES)
        return ProfileMonitor(
            name=self.name, center_um=tuple(center), size_um=tuple(size),
            fields=FACE_FIELDS[self.axis], freqs_hz=self.mon.freqs_hz,
            interval_space=None if stride == (1, 1, 1) else stride,
            apodization=self.mon.apodization)


def _lines(sim) -> Dict[str, np.ndarray]:
    """Each axis's grid lines with the closing node: the mesher's lines (a
    graded axis) or the uniform ladder, as the solver realizes them."""
    from ..viz.eps import axis_nodes_um
    return {a: np.asarray(axis_nodes_um(sim, i), dtype=np.float64) for i, a in enumerate(_AXES)}


def _symmetry(sim) -> Tuple[int, int, int]:
    return tuple(int(v) for v in (getattr(sim, "symmetry", None) or (0, 0, 0)))  # type: ignore[return-value]


def _user(sim, i: int, value: float) -> float:
    """A coordinate along axis ``i`` in the user's frame, for a message."""
    return float(value) + float(getattr(sim, "origin_um", (0.0, 0.0, 0.0))[i])


def _kept_end(sim, who: str, q: np.ndarray, i: int, lo_c: float, hi_c: float,
              what: str) -> int:
    """Along axis ``i``, which has a symmetry plane (coordinate 0 of the
    run's frame, its first grid line ``q[0]``), the base node the kept part
    of the extent ``lo_c .. hi_c`` ends on. The run records the kept side
    only and the far side is read as its mirror image, so the extent must
    start on the plane (within half its first cell) or reach across it
    symmetrically (its two ends nearest mirror-image grid lines)."""
    a = _AXES[i]
    tol = 0.5 * float(q[1] - q[0])
    plane = f"the symmetry plane at {a} = {_user(sim, i, 0.0):.6g} um"
    span = f"{a} = {_user(sim, i, lo_c):.6g} .. {_user(sim, i, hi_c):.6g} um"
    if hi_c <= tol:
        raise ValueError(
            f"{who}: {what} ({span}) lies on {plane} or in its mirrored half, which the "
            "run does not model. Place it on the kept side")
    if lo_c > tol:
        raise ValueError(
            f"{who}: {what} ({span}) does not reach {plane}. The sources there have mirror "
            "images on the other side, so a surface that encloses or faces them must reach "
            "across the plane: centre it on the plane, or start it on the plane")
    end = _nearest(q, hi_c)
    if lo_c < -tol and _nearest(q, -lo_c) != end:
        raise ValueError(
            f"{who}: {what} ({span}) crosses {plane} off centre. The run records the kept "
            "side only and the far side is read as its mirror image, so the part across "
            "the plane must mirror the part on the kept side: centre it on the plane, or "
            "start it on the plane")
    return end


def _faces(sim, mon: FarFieldMonitor, q) -> List[_Face]:
    """The faces of ``mon`` on the grid lines ``q``, before any check (the
    faces a box leaves out among them). With symmetry planes, the kept part
    only: along a mirrored axis a face starts on the plane (node 0), and the
    box face on the far side of the plane is not among them."""
    who = _who(mon)
    n_cells = {a: q[a].size - 1 for a in _AXES}
    sym = _symmetry(sim)
    if mon.kind == "box":
        flat = [a for a in _AXES if n_cells[a] == 1]
        if flat:
            raise ValueError(
                f"{who}: axis {flat[0]!r} is one cell deep (a quasi-2-D scene), so a box "
                "around the source cannot close along it; a 2-D near-to-far projection "
                "needs the 2-D Green's function, which far_field does not implement. Use a "
                "full 3-D scene, or a FarFieldMonitor.plane")
        lo, hi = {}, {}
        for i, a in enumerate(_AXES):
            c, s = float(mon.center_um[i]), float(mon.size_um[i])
            if sym[i]:
                # the kept half: from the plane (node 0) to the plus face,
                # which lies past the plane's first half cell, off node 0
                lo[a] = 0
                hi[a] = _kept_end(sim, who, q[a], i, c - 0.5 * s, c + 0.5 * s, "the box")
                if hi[a] + 2 > n_cells[a]:
                    raise ValueError(
                        f"{who}: the box reaches the edge of the domain along {a} "
                        f"({c - 0.5 * s:.6g} to {c + 0.5 * s:.6g} um); its faces need a cell "
                        "past the box on every side inside the domain")
                continue
            lo[a], hi[a] = _nearest(q[a], c - 0.5 * s), _nearest(q[a], c + 0.5 * s)
            if hi[a] - lo[a] < 2:
                raise ValueError(
                    f"{who}: the box spans {hi[a] - lo[a]} cell(s) along {a} on this grid "
                    f"({c - 0.5 * s:.6g} to {c + 0.5 * s:.6g} um); it needs at least 2")
            # one cell past the box in plane (node lo - 1 .. hi + 1, whose
            # half-offset components sit in cell hi + 1), and the plus face's
            # second sample on node hi + 1
            if lo[a] - 1 < 0 or hi[a] + 2 > n_cells[a]:
                raise ValueError(
                    f"{who}: the box reaches the edge of the domain along {a} "
                    f"({c - 0.5 * s:.6g} to {c + 0.5 * s:.6g} um); its faces need a cell "
                    "past the box on every side inside the domain")
        faces = []
        for ia, a in enumerate(_AXES):
            # across a symmetry plane a face starts on it; elsewhere one cell
            # past the box
            spans = {t: (0 if sym[_AXES.index(t)] else lo[t] - 1, hi[t] + 1)
                     for t in _AXES if t != a}
            for kp, sign in ((lo[a], -1.0), (hi[a], 1.0)):
                if sign < 0 and sym[ia]:
                    continue                   # the mirror image of the plus face
                faces.append(_Face(mon, a, sign, kp, spans, box=True))
        for face in faces:
            face.box_nodes = {a: (lo[a], hi[a]) for a in _AXES}
        return faces
    a = mon.axis
    ia = _AXES.index(a)
    k = _nearest(q[a], mon.position_um)
    if sym[ia] and k == 0:
        raise ValueError(
            f"{who}: the plane at {a} = {_user(sim, ia, mon.position_um):.6g} um lies on the "
            f"symmetry plane at {a} = {_user(sim, ia, 0.0):.6g} um or in its mirrored half, "
            "which the run does not model; a plane normal to a symmetry plane must sit on "
            "the kept side, past its first cell")
    if k + 2 > n_cells[a]:
        raise ValueError(
            f"{who}: the plane at {a} = {mon.position_um:.6g} um sits on the last cell of "
            "the domain; it is recorded one cell thick and needs the next cell inside the domain")
    spans = {}
    for i, t in enumerate(_AXES):
        if t == a:
            continue
        if mon.size_um is None:
            open_lo, open_hi, _kind = sim._nonabsorbing_bounds_um(i)
            tol = 1e-9 * max(1.0, abs(open_hi))
            nodes = np.nonzero(q[t][:-1] >= open_lo - tol)[0]
            ends = np.nonzero(q[t][1:] <= open_hi + tol)[0]
            if nodes.size == 0 or ends.size == 0 or ends[-1] < nodes[0]:
                raise ValueError(f"{who}: the domain interior along {t} holds no cell")
            spans[t] = (int(nodes[0]), int(ends[-1]))
        elif sym[i]:
            c, s = float(mon.center_um[i]), float(mon.size_um[i])
            spans[t] = (0, _kept_end(sim, who, q[t], i, c - 0.5 * s, c + 0.5 * s, "the plane"))
        else:
            c, s = float(mon.center_um[i]), float(mon.size_um[i])
            i0, i1 = _nearest(q[t], c - 0.5 * s), _nearest(q[t], c + 0.5 * s)
            if i1 <= i0:
                raise ValueError(
                    f"{who}: the plane spans no cell along {t} on this grid "
                    f"({c - 0.5 * s:.6g} to {c + 0.5 * s:.6g} um)")
            spans[t] = (i0, i1)
    return [_Face(mon, a, 1.0 if mon.direction == "+" else -1.0, k, spans, box=False)]


def _check_layers(sim, face: _Face, q) -> None:
    """Refuse a face that reaches into a PML or absorber layer, or past the
    domain."""
    lo, hi = face.region(q)
    for i, a in enumerate(_AXES):
        open_lo, open_hi, kind = sim._nonabsorbing_bounds_um(i)
        tol = 1e-9 * max(1.0, abs(open_hi))
        if lo[i] < open_lo - tol or hi[i] > open_hi + tol:
            layer = {"pml": "PML", "absorber": "absorber"}.get(kind)
            what = (f"the {layer} layers, which leave {a} = {open_lo:.6g} .. {open_hi:.6g} um"
                    if layer else f"the domain, {a} = {open_lo:.6g} .. {open_hi:.6g} um")
            raise ValueError(
                f"{_who(face.mon)}: {face.where} records {a} = {lo[i]:.6g} .. {hi[i]:.6g} um, "
                f"which reaches past {what}. A face inside an absorbing layer records "
                "fields the layer has already damped; make the surface smaller, or the "
                "domain larger")


def _sample_medium(sim, face: _Face, q, freqs: np.ndarray) -> np.ndarray:
    """The index of the one medium the face's recorded slab sits in, per
    frequency; ``ValueError`` naming the face when the slab crosses a
    structure or a medium boundary, or sits in a medium the projection
    cannot use. The slab's cells (the cells of its two samples along the
    normal, every cell of its extent in plane) are sampled at their centres
    with the sampling ``far_field`` and ``diffraction_orders`` share."""
    from ..analysis.diffraction import _infer_n_medium, _plane_media
    from ..analysis.near_field import _LOSS_TANGENT_MAX, _loss_tangent, _unsupported_medium
    from ..viz import _geometry as _geom

    who = f"{_who(face.mon)}: {face.where}"
    axis = face.axis
    h, v = _geom.in_plane_axes(axis)
    centres = {}
    for t in (h, v):
        i0, i1 = face.node_span(t)
        nodes = q[t][i0:i1 + 2]
        centres[t] = 0.5 * (nodes[:-1] + nodes[1:])
    points = tuple(np.meshgrid(centres[h], centres[v]))
    lo, hi = face.region(q)
    view = SimpleNamespace(background=sim.background,
                           structures=_cull(sim.structures, lo, hi))
    found = []
    for cell in (face.k, face.k + 1):
        pos = 0.5 * float(q[axis][cell] + q[axis][cell + 1])
        try:
            n_s, _ = _infer_n_medium(view, axis, pos, freqs, wording="far_field", points=points)
        except ValueError as exc:
            raise ValueError(
                f"{who} crosses a structure or a medium boundary at {axis} = {pos:.6g} um: "
                f"{exc}. Move the surface into one homogeneous medium") from None
        media = [m for m in _plane_media(view, axis, pos, points) if m is not None]
        for m in media:
            why = _unsupported_medium(m)
            if why:
                raise ValueError(
                    f"{who} sits in {why} medium at {axis} = {pos:.6g} um, and a far-field "
                    "projection needs an isotropic dielectric")
        tan_d = max((_loss_tangent(m, freqs) for m in media), default=0.0)
        if tan_d > _LOSS_TANGENT_MAX:
            raise ValueError(
                f"{who} sits in a lossy medium at {axis} = {pos:.6g} um (Im eps / Re eps up "
                f"to {tan_d:.3g}, above {_LOSS_TANGENT_MAX:g}); the projection ignores the "
                "absorption on the way to the far zone. Move the surface into a lossless medium")
        if not np.all(n_s >= 1.0):
            raise ValueError(f"{who} sits in a medium of index below 1 at {axis} = {pos:.6g} um; "
                             "far_field projects into a dielectric of index >= 1")
        found.append((pos, n_s))
    if not np.allclose(found[0][1], found[1][1], rtol=1e-9, atol=0.0):
        raise ValueError(
            f"{who} crosses a medium boundary along its normal: index "
            f"{_fmt(found[0][1])} at {axis} = {found[0][0]:.6g} um, {_fmt(found[1][1])} at "
            f"{found[1][0]:.6g} um. Move the surface into one homogeneous medium")
    return found[0][1]


def _fmt(n) -> str:
    arr = np.atleast_1d(np.asarray(n, dtype=np.float64))
    if arr.size and np.all(arr == arr[0]):
        return f"{float(arr[0]):.6g}"
    return f"{float(arr.min()):.6g}..{float(arr.max()):.6g}"


# --- planar layers ------------------------------------------------------------
#
# Planar layers are Box structures that span the whole domain along two axes
# (a substrate, a cladding, a film). A closed box whose faces cross their
# interfaces is compiled across the stack and far_field projects it through
# the stack into both outer half spaces; so is a closed box that sits in one
# of the layers, when the stack can be read. The interfaces come from the
# layers' bounds alone: the media are checked only for a stack the
# projection will use, and the whole scene is sampled along the stack, so a
# structure that is not a layer where the stack claims one is found. An
# open box and a plane are compiled as before.

class _Stack:
    """The planar stack a closed box is projected through: its axis (index),
    the interfaces (um, the corner frame, increasing), each layer's index per
    frequency (``n[layer]``, from the ``-axis`` side up), the structures
    that make the layers (indices into ``sim.structures``), whether the
    box's surface crosses an interface, and the projected frequencies."""

    def __init__(self, axis: int, interfaces: List[float], n: List[np.ndarray],
                 structures: frozenset, crossed: bool = True, freqs=()):
        self.axis, self.interfaces, self.n = axis, interfaces, n
        self.structures, self.crossed = structures, crossed
        self.freqs = np.asarray(freqs, dtype=np.float64)

    def layer_of(self, z: float) -> int:
        return int(np.searchsorted(np.asarray(self.interfaces), float(z), side="right"))


class _StackProblem(ValueError):
    """What keeps a projection through planar layers from reading the stack
    (``why``, a phrase without the monitor's name)."""

    def __init__(self, why: str):
        super().__init__(why)
        self.why = why


def _slab_axes(sim, q) -> Dict[int, List[int]]:
    """Per axis index, the structures (indices, in list order) that are planar
    layers normal to it: a ``Box`` that spans the whole domain, absorbing
    layers included, along the two other axes."""
    from .structures import Box

    out: Dict[int, List[int]] = {}
    for i, st in enumerate(sim.structures):
        if not isinstance(st.geometry, Box):
            continue
        b = geometry_bounds_um(st.geometry)
        spans = []
        for a in range(3):
            qa = q[_AXES[a]]
            tol = 1e-9 * max(1.0, abs(float(qa[-1])))
            spans.append(b[a][0] <= float(qa[0]) + tol and b[a][1] >= float(qa[-1]) - tol)
        for a in range(3):
            if all(spans[t] for t in range(3) if t != a):
                out.setdefault(a, []).append(i)
    return out


def _tagged(sim, keep=None):
    """A view of ``sim`` painted with each structure's list index plus one in
    place of its permittivity (the background 0), restricted to ``keep``."""
    return SimpleNamespace(
        background=SimpleNamespace(permittivity=0.0),
        structures=[SimpleNamespace(geometry=s.geometry,
                                    medium=SimpleNamespace(permittivity=float(i + 1),
                                                           permittivity_data=None))
                    for i, s in enumerate(sim.structures) if keep is None or i in keep])


def _layer_owners(sim, ia: int, idx: List[int], q) -> Optional[List[list]]:
    """The layers ``idx`` make along axis ``ia``, from their bounds alone:
    ``[[lo, hi, owner], ...]`` over the whole domain (``owner`` the structure
    index on top there, -1 the background), neighbours of one medium merged;
    None when no interface lies inside the domain. Reads no medium."""
    from ..viz import _geometry as _geom
    from ..viz.eps import eps_at_points

    a = _AXES[ia]
    qa = q[a]
    tol = 1e-9 * max(1.0, abs(float(qa[-1])))
    cuts = set()
    for i in idx:
        lo, hi = geometry_bounds_um(sim.structures[i].geometry)[ia]
        for z in (lo, hi):
            if float(qa[0]) + tol < z < float(qa[-1]) - tol:
                cuts.add(float(z))
    if not cuts:
        return None
    edges = [float(qa[0])] + sorted(cuts) + [float(qa[-1])]
    view = _tagged(sim, set(idx))
    h, v = _geom.in_plane_axes(a)
    hh = np.array([[0.5 * float(q[h][0] + q[h][-1])]])
    vv = np.array([[0.5 * float(q[v][0] + q[v][-1])]])

    def medium(owner):
        return sim.background if owner < 0 else sim.structures[owner].medium

    layers: List[list] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        owner = int(eps_at_points(view, a, hh, vv, 0.5 * (lo + hi))[0, 0]) - 1
        if layers and medium(layers[-1][2]) == medium(owner):
            layers[-1][1] = hi
        else:
            layers.append([lo, hi, owner])
    return layers if len(layers) >= 2 else None


def _layer_name(sim, ia: int, lo: float, hi: float, owner: int, q) -> str:
    """How a message names a layer: its extent and what makes it."""
    a = _AXES[ia]
    qa = q[a]
    what = "the background" if owner < 0 else _structure_label(sim, owner)
    if lo <= float(qa[0]):
        return f"the planar layer below {a} = {_user(sim, ia, hi):.6g} um ({what})"
    if hi >= float(qa[-1]):
        return f"the planar layer above {a} = {_user(sim, ia, lo):.6g} um ({what})"
    return (f"the planar layer at {a} = {_user(sim, ia, lo):.6g} .. {_user(sim, ia, hi):.6g} "
            f"um ({what})")


def _layer_indices(sim, ia: int, layers: List[list], idx: List[int], q,
                   freqs: np.ndarray) -> List[np.ndarray]:
    """Each layer's index per frequency; :class:`_StackProblem` for a layer
    the projection cannot use (anisotropic, custom, PEC, lossy, Re eps <= 0,
    index below 1), naming it."""
    from ..analysis.diffraction import _infer_n_medium, _plane_media
    from ..analysis.near_field import _LOSS_TANGENT_MAX, _loss_tangent, _unsupported_medium
    from ..viz import _geometry as _geom

    a = _AXES[ia]
    view = SimpleNamespace(background=sim.background,
                           structures=[sim.structures[i] for i in idx])
    h, v = _geom.in_plane_axes(a)
    point = (np.array([[0.5 * float(q[h][0] + q[h][-1])]]),
             np.array([[0.5 * float(q[v][0] + q[v][-1])]]))
    out = []
    for lo, hi, owner in layers:
        mid = 0.5 * (lo + hi)
        where = _layer_name(sim, ia, lo, hi, owner, q)
        for m in _plane_media(view, a, mid, point):
            if m is None:
                continue
            why = _unsupported_medium(m)
            if why:
                raise _StackProblem(f"{where} is {why}, and a far-field projection through "
                                    "planar layers needs isotropic dielectric layers")
            tan_d = _loss_tangent(m, freqs)
            if tan_d > _LOSS_TANGENT_MAX:
                raise _StackProblem(
                    f"{where} is lossy (Im eps / Re eps up to {tan_d:.3g}, above "
                    f"{_LOSS_TANGENT_MAX:g}); the projection through planar layers needs "
                    "lossless layers")
        try:
            n_s, _ = _infer_n_medium(view, a, mid, freqs, wording="far_field", points=point)
        except ValueError as exc:
            raise _StackProblem(f"{where}: {exc}") from None
        if not np.all(n_s >= 1.0):
            raise _StackProblem(f"{where} has an index below 1; far_field projects "
                                "through dielectric layers of index >= 1")
        out.append(np.asarray(n_s, dtype=np.float64))
    return out


def _span(faces: Sequence[_Face], q, ia: int) -> Tuple[float, float]:
    """The box's recorded extent along axis ``ia`` (um): its faces reach a
    cell past its surface."""
    return (min(face.region(q)[0][ia] for face in faces),
            max(face.region(q)[1][ia] for face in faces))


def _surface_span(faces: Sequence[_Face], q, ia: int) -> Tuple[float, float]:
    """The box's surface along axis ``ia`` (um), between its grid lines (the
    bounds the projection integrates over). Whether the box crosses an
    interface is judged on it: an interface that only the recorded overhang
    reaches lies outside the box, which then sits in one layer."""
    a = _AXES[ia]
    lo, hi = faces[0].box_nodes[a]
    return float(q[a][lo]), float(q[a][hi])


def _crossing(interfaces, span) -> List[float]:
    lo, hi = span
    tol = 1e-9 * max(1.0, abs(hi))
    return [z for z in interfaces if lo - tol <= z <= hi + tol]


def _planar_stack(sim, mon: FarFieldMonitor, faces: Sequence[_Face], q,
                  freqs: np.ndarray) -> Tuple[Optional[_Stack], Optional[str]]:
    """``(stack, note)`` for a box: the planar stack it is projected through
    (None: one medium, as before) and, for a closed box in one medium beside
    layers it cannot be projected through, the one warning that says so.

    A box whose faces cross an interface must be read through the stack:
    whatever keeps the stack from being read is refused, naming it. A closed
    box in one of the layers is projected through the stack when it can be
    read and into its own medium otherwise, with the warning. An open box,
    and a box with no layer around it, are compiled as before."""
    who = _who(mon)
    found = {}
    for ia, idx in _slab_axes(sim, q).items():
        layers = _layer_owners(sim, ia, idx, q)
        if layers is not None:
            found[ia] = (idx, layers)
    if not found:
        return None, None
    crossing = [ia for ia, (_idx, layers) in found.items()
                if _crossing([lay[0] for lay in layers[1:]], _surface_span(faces, q, ia))]
    if crossing:
        ia = crossing[0]
        a = _AXES[ia]
        idx, layers = found[ia]
        crossed = _crossing([lay[0] for lay in layers[1:]], _surface_span(faces, q, ia))
        span = ", ".join(f"{a} = {_user(sim, ia, z):.6g} um" for z in crossed)
        if mon.exclude:
            raise ValueError(
                f"{who}: the box, open on {', '.join(mon.exclude)}, reaches the interface of the "
                f"planar layers at {span}. An open box projects into one medium, so its faces "
                "must stay clear of the interface; a closed box (exclude nothing) may cross it "
                "and projects through the layers")
        if len(found) > 1:
            raise ValueError(
                f"{who}: the box crosses planar layers normal to {a}, and there are planar "
                f"layers along {' and '.join(sorted(_AXES[t] for t in found))}; a projection "
                "through planar layers needs them all normal to one axis")
        try:
            stack = _read_stack(sim, ia, idx, layers, faces, q, freqs)
        except _StackProblem as exc:
            raise ValueError(f"{who}: {exc.why}") from None
        if stack is None:
            return None, None
        if not stack.crossed:                 # its interfaces merged away
            return _in_one_layer(sim, who, faces, q, stack)
        # a structure across a face is named as such before the scene's
        # sampling finds it outside the box
        _check_faces_in_stack(sim, who, faces, q, stack)
        try:
            _check_scene(sim, stack, faces, q)
        except _StackProblem as exc:
            raise ValueError(f"{who}: {exc.why}") from None
        return stack, None
    if mon.kind != "box" or mon.exclude:
        return None, None
    if len(found) > 1:
        return None, (_IN_LAYER_LEAD.format(who=who) + "there are planar layers along "
                      + " and ".join(sorted(_AXES[t] for t in found))
                      + ", and a projection through planar layers needs them all normal to "
                        "one axis" + _IN_LAYER_TAIL)
    (ia, (idx, layers)), = found.items()
    try:
        stack = _read_stack(sim, ia, idx, layers, faces, q, freqs)
    except _StackProblem as exc:
        return None, _IN_LAYER_LEAD.format(who=who) + exc.why + _IN_LAYER_TAIL
    if stack is None:
        return None, None
    return _in_one_layer(sim, who, faces, q, stack)


#: The one warning of a closed box in one layer that is projected into its
#: own medium because its stack cannot be read.
_IN_LAYER_LEAD = ("{who}: the box sits in one medium beside planar layers (Box structures "
                  "that span the domain along two axes), but ")
_IN_LAYER_TAIL = ("; the box is projected into its own medium as if that filled all space, "
                  "which ignores the layers: their reflections and the half space beyond them "
                  "are not in the far field")


def _in_one_layer(sim, who: str, faces: Sequence[_Face], q, stack: _Stack
                  ) -> Tuple[Optional[_Stack], Optional[str]]:
    """``(stack, note)`` for a closed box in one layer of ``stack``: through
    the stack, with a warning for a face near an interface; or, when the
    scene outside the box is not the stack's, into its own medium with the
    warning that says so."""
    try:
        _check_scene(sim, stack, faces, q)
    except _StackProblem as exc:
        return None, _IN_LAYER_LEAD.format(who=who) + exc.why + _IN_LAYER_TAIL
    return stack, _near_interface_note(sim, who, faces, q, stack)


def projects_through_layers(sim, name: str, rec) -> bool:
    """Whether this SDK compiles the closed box of the recipe ``rec`` (one
    recorded with one medium, no stack) in ``sim`` through planar layers:
    an earlier SDK projected a box in one layer into its own medium, and
    such a result reloaded here still carries that recipe. The build's own
    decision (:func:`_projection_medium`) answers it, so a recipe this SDK
    wrote never does: it holds the stack exactly when the answer is yes.
    Only a closed box is asked: an open box and a plane project into one
    medium either way."""
    if rec.get("kind") != "box" or rec.get("exclude") or rec.get("stack") is not None:
        return False
    if not getattr(sim, "structures", None):
        return False
    import warnings

    try:
        freqs = tuple(float(f) for f in rec["freqs_hz"])
        mon = FarFieldMonitor.box(name, center_um=tuple(float(v) for v in rec["center_um"]),
                                  size_um=tuple(float(v) for v in rec["size_um"]),
                                  freqs_hz=freqs)
        q = _lines(sim)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stack, _note, _n = _projection_medium(sim, mon, _faces(sim, mon, q), q,
                                                  np.asarray(freqs, dtype=np.float64))
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
    return stack is not None


def _check_scene(sim, stack: _Stack, faces: Sequence[_Face], q) -> None:
    """:class:`_StackProblem` naming a structure that is not a layer where
    the stack claims one, outside the box (:func:`_scene_mismatch`)."""
    bad = _scene_mismatch(sim, stack, faces, q)
    if bad is not None:
        owner, point = bad
        raise _StackProblem(
            f"{_structure_label(sim, owner)} is not a planar layer (a Box spanning the whole "
            "domain along the two other axes), yet it fills part of the stack outside the box "
            f"(at {_point_label(sim, point)}) with another medium; the projection through the "
            "layers would read the layers' medium there instead")


def _read_stack(sim, ia: int, idx: List[int], layers: List[list], faces: Sequence[_Face], q,
                freqs: np.ndarray) -> Optional[_Stack]:
    """The stack along axis ``ia`` the projection reads, or None when the
    layers all have one index at the projected frequencies; raises
    :class:`_StackProblem` for what keeps it from being read: a layer the
    projection cannot use, a symmetry plane normal to the layers, closed
    boundaries along them and an interface inside the absorbing layers. The
    scene outside the box is checked apart (:func:`_check_scene`)."""
    a = _AXES[ia]
    n = _layer_indices(sim, ia, layers, idx, q, freqs)
    merged: List[list] = []
    for (lo, hi, owner), n_s in zip(layers, n):
        if merged and np.allclose(n_s, merged[-1][3], rtol=1e-12, atol=0.0):
            merged[-1][1] = hi
        else:
            merged.append([lo, hi, owner, n_s])
    if len(merged) < 2:
        return None
    interfaces = [float(lay[0]) for lay in merged[1:]]
    if _symmetry(sim)[ia]:
        raise _StackProblem(
            f"the run has a symmetry plane normal to {a}, the axis of the planar layers, and "
            "the stack is not symmetric about it (drop the symmetry plane along "
            f"{a})")
    for t in range(3):
        if t == ia:
            continue
        kind = getattr(sim.boundaries, _AXES[t])
        if kind not in ("pml", "absorber"):
            raise _StackProblem(
                f"the boundaries along {_AXES[t]} are {kind!r}, and the projection through "
                f"planar layers normal to {a} needs open (PML or absorber) boundaries along "
                f"{_AXES[t]}, where the layers run out of the domain")
    open_lo, open_hi, kind = sim._nonabsorbing_bounds_um(ia)
    tol = 1e-9 * max(1.0, abs(open_hi))
    for z in interfaces:
        if z < open_lo - tol or z > open_hi + tol:
            raise _StackProblem(
                f"the planar layers have an interface at {a} = {_user(sim, ia, z):.6g} um, "
                f"inside the { {'pml': 'PML'}.get(kind, kind)} layers along {a} ({a} = "
                f"{_user(sim, ia, open_lo):.6g} .. {_user(sim, ia, open_hi):.6g} um is outside "
                "them); the projection reads each outer half space as the medium at the "
                "domain's ends (end the layer outside the absorbing layers, or carry it "
                "through them)")
    return _Stack(ia, interfaces, [lay[3] for lay in merged], frozenset(idx),
                  crossed=bool(_crossing(interfaces, _surface_span(faces, q, ia))),
                  freqs=freqs)


def _medium_key(m, freqs: np.ndarray):
    """What medium ``m`` (a structure's, or the background) is at the
    projected frequencies, for comparing two of them: its complex
    permittivity per frequency, or the medium itself where that does not
    describe it (PEC, anisotropic, custom)."""
    from ..analysis.near_field import _complex_eps, _unsupported_medium

    if not hasattr(m, "all_lorentz_poles"):                    # the background
        return np.full(freqs.size, complex(float(m.permittivity)))
    if _unsupported_medium(m):
        return m
    return np.array([_complex_eps(m, float(f)) for f in freqs])


def _same_medium(a, b) -> bool:
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return bool(np.allclose(a, b, rtol=1e-9, atol=0.0))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return False
    return a == b


class _Media:
    """Each owner's medium key (structure index, -1 the background), read
    once."""

    def __init__(self, sim, freqs: np.ndarray):
        self.sim, self.freqs, self.keys = sim, freqs, {}

    def __call__(self, owner: int):
        if owner not in self.keys:
            m = self.sim.background if owner < 0 else self.sim.structures[owner].medium
            self.keys[owner] = _medium_key(m, self.freqs)
        return self.keys[owner]

    def differ(self, got: np.ndarray, want: np.ndarray) -> np.ndarray:
        """Where the full scene's owners ``got`` (tags) hold another medium
        than the layers' ``want``."""
        out = np.zeros(got.shape, dtype=bool)
        for k in np.flatnonzero(got != want):
            out.flat[k] = not _same_medium(self(int(got.flat[k]) - 1),
                                           self(int(want.flat[k]) - 1))
        return out


def _scene_mismatch(sim, stack: _Stack, faces: Sequence[_Face], q
                    ) -> Optional[Tuple[int, List[float]]]:
    """The first structure that is not one of the stack's layers and holds,
    outside the box, a point where the medium differs from the stack's:
    ``(structure index, point)``, or None. The whole scene is sampled along
    the stack axis, out to the absorbing layers, five points across each
    layer, in columns at the box's centre, on a ring two cells outside its
    faces and on a 5 x 5 grid over the domain's interior; and each such
    structure on its own bounding box (clipped to the interior), a 3 x 3
    grid of columns at three heights in each layer it reaches. Inside the
    box anything may sit; a structure of a layer's own medium is no
    mismatch."""
    from ..viz import _geometry as _geom
    from ..viz.eps import eps_at_points

    ia = stack.axis
    a = _AXES[ia]
    h, v = _geom.in_plane_axes(a)
    ih, iv = _AXES.index(h), _AXES.index(v)
    full, layers = _tagged(sim), _tagged(sim, stack.structures)
    media = _Media(sim, stack.freqs)
    box_lo = [min(face.region(q)[0][t] for face in faces) for t in range(3)]
    box_hi = [max(face.region(q)[1][t] for face in faces) for t in range(3)]
    open_ = [sim._nonabsorbing_bounds_um(t)[:2] for t in range(3)]
    pts = []
    for x in np.linspace(open_[ih][0], open_[ih][1], 7)[1:-1]:
        for y in np.linspace(open_[iv][0], open_[iv][1], 7)[1:-1]:
            pts.append((x, y))
    pts.append((0.5 * (box_lo[ih] + box_hi[ih]), 0.5 * (box_lo[iv] + box_hi[iv])))
    dh = float(np.max(np.diff(q[h])))
    dv = float(np.max(np.diff(q[v])))
    rh = (max(box_lo[ih] - 2 * dh, open_[ih][0]), min(box_hi[ih] + 2 * dh, open_[ih][1]))
    rv = (max(box_lo[iv] - 2 * dv, open_[iv][0]), min(box_hi[iv] + 2 * dv, open_[iv][1]))
    nh = max(3, int(np.ceil((rh[1] - rh[0]) / (2 * dh))) + 1)
    nv = max(3, int(np.ceil((rv[1] - rv[0]) / (2 * dv))) + 1)
    for x in np.linspace(rh[0], rh[1], nh):
        pts += [(x, rv[0]), (x, rv[1])]
    for y in np.linspace(rv[0], rv[1], nv):
        pts += [(rh[0], y), (rh[1], y)]
    edges = ([open_[ia][0]] + [z for z in stack.interfaces if open_[ia][0] < z < open_[ia][1]]
             + [open_[ia][1]])
    zs = [lo + f * (hi - lo) for lo, hi in zip(edges[:-1], edges[1:])
          for f in (0.1, 0.3, 0.5, 0.7, 0.9)]
    checks = [(np.asarray(pts, dtype=np.float64), zs)]
    for i, st in enumerate(sim.structures):
        if i in stack.structures:
            continue
        try:
            b = geometry_bounds_um(st.geometry)
        except (TypeError, ValueError, AttributeError):
            continue
        lo = [max(float(b[t][0]), open_[t][0]) for t in range(3)]
        hi = [min(float(b[t][1]), open_[t][1]) for t in range(3)]
        if any(hi[t] < lo[t] for t in range(3)):
            continue
        frac = (0.1, 0.5, 0.9)
        cols = [(lo[ih] + fx * (hi[ih] - lo[ih]), lo[iv] + fy * (hi[iv] - lo[iv]))
                for fx in frac for fy in frac]
        heights = []
        for z0, z1 in zip(edges[:-1], edges[1:]):
            l, u = max(z0, lo[ia]), min(z1, hi[ia])
            if u >= l:
                heights += [l + f * (u - l) for f in frac]
        checks.append((np.asarray(cols, dtype=np.float64), heights))
    for cols, heights in checks:
        for z in heights:
            inside = ((box_lo[ia] <= z <= box_hi[ia])
                      & (cols[:, 0] >= box_lo[ih]) & (cols[:, 0] <= box_hi[ih])
                      & (cols[:, 1] >= box_lo[iv]) & (cols[:, 1] <= box_hi[iv]))
            keep = cols[~inside]
            if not keep.size:
                continue
            hh, vv = keep[:, 0][None, :], keep[:, 1][None, :]
            got = eps_at_points(full, a, hh, vv, z)[0]
            want = eps_at_points(layers, a, hh, vv, z)[0]
            bad = np.flatnonzero(media.differ(got, want))
            if bad.size:
                k = int(bad[0])
                point = [0.0, 0.0, 0.0]
                point[ih], point[iv], point[ia] = float(keep[k, 0]), float(keep[k, 1]), float(z)
                return int(got[k]) - 1, point
    return None


def _near_interface_note(sim, who: str, faces: Sequence[_Face], q,
                         stack: _Stack) -> Optional[str]:
    """For a box in one layer: a warning when a face normal to the layers
    lies within :data:`NEAR_CELLS` cells of an interface outside it (the
    readout's error grows next to an interface, where a crossing box is
    refused)."""
    try:
        _check_faces_in_stack(sim, who, faces, q, stack, owners=False)
    except ValueError as exc:
        return str(exc).replace("must keep at least that far from every interface. Move the face",
                                "is read less accurately there. Move the face")
    return None


def _check_faces_in_stack(sim, who: str, faces: Sequence[_Face], q, stack: _Stack,
                          owners: bool = True) -> None:
    """Every cell a face records holds the stack's medium (no structure of
    another medium than the layers' crosses it; ``owners``), each layer the
    box's surface cuts through holds two cells, and a face normal to the
    stack keeps :data:`NEAR_CELLS` cells from every interface, from both of
    its samples."""
    from ..viz import _geometry as _geom
    from ..viz.eps import eps_at_points

    full, layers = _tagged(sim), _tagged(sim, stack.structures)
    media = _Media(sim, stack.freqs)
    a = _AXES[stack.axis]
    # each layer the box's surface cuts through holds two cells, so
    # every component has samples in it to integrate from
    qa = q[a]
    centres = 0.5 * (qa[:-1] + qa[1:])
    lo, hi = _surface_span(faces, q, stack.axis)
    edges = [-math.inf] + list(stack.interfaces) + [math.inf]
    for j in range(1, len(edges) - 2):
        z0, z1 = edges[j], edges[j + 1]
        if z1 <= lo or z0 >= hi:
            continue
        cells = int(np.count_nonzero((centres > z0) & (centres < z1)))
        if cells < NEAR_CELLS:
            raise ValueError(
                f"{who}: the box crosses the planar layer at {a} = "
                f"{_user(sim, stack.axis, z0):.6g} .. {_user(sim, stack.axis, z1):.6g} um, which "
                f"holds {cells} cell(s) of the grid along {a}; the faces across it need at least "
                f"{NEAR_CELLS} to integrate the field inside it. Refine the mesh there")
    for face in faces:
        if owners:
            h, v = _geom.in_plane_axes(face.axis)
            centres = {}
            for t in (h, v):
                i0, i1 = face.node_span(t)
                nodes = q[t][i0:i1 + 2]
                centres[t] = 0.5 * (nodes[:-1] + nodes[1:])
            HH, VV = np.meshgrid(centres[h], centres[v])
            for cell in (face.k, face.k + 1):
                pos = 0.5 * float(q[face.axis][cell] + q[face.axis][cell + 1])
                got = eps_at_points(full, face.axis, HH, VV, pos)
                want = eps_at_points(layers, face.axis, HH, VV, pos)
                bad = media.differ(got, want)
                if np.any(bad):
                    owner = int(got[bad][0]) - 1
                    raise ValueError(
                        f"{who}: {face.where} crosses {_structure_label(sim, owner)}, which is "
                        f"not one of the planar layers normal to {a} the box straddles (a Box "
                        "spanning the whole domain along the two other axes). Move the surface "
                        "clear of it")
        if face.axis != a:
            continue
        for node in (face.k, face.k + 1):
            s = float(qa[node])
            for z in stack.interfaces:
                far = qa[min(node + NEAR_CELLS, qa.size - 1)] if z >= s else \
                    qa[max(node - NEAR_CELLS, 0)]
                tol = 1e-6 * float(qa[node + 1] - qa[node])
                near = (z < float(far) - tol) if z >= s else (z > float(far) + tol)
                if near:
                    raise ValueError(
                        f"{who}: {face.where} records the plane {a} = "
                        f"{_user(sim, stack.axis, s):.6g} um, {abs(z - s):.3g} um from the "
                        f"interface of the planar layers at {a} = "
                        f"{_user(sim, stack.axis, z):.6g} um, within {NEAR_CELLS} cells; a face "
                        "normal to the layers must keep at least that far from every interface. "
                        "Move the face")


def _stride(face: _Face, q, wlen_um: float) -> None:
    """A plane's in-plane stride: the largest whole number of cells that
    keeps ``pts_per_wlen`` samples per wavelength ``wlen_um`` (its medium's,
    the shortest projected) across the largest cell of its extent."""
    ppw = face.mon.pts_per_wlen
    if ppw is None:
        return
    for t in _AXES:
        if t == face.axis:
            continue
        i0, i1 = face.node_span(t)
        widest = float(np.max(np.diff(q[t][i0:i1 + 2])))
        face.stride[t] = max(1, int(math.floor(wlen_um / (ppw * widest) + 1e-9)))


def _point_label(sim, c) -> str:
    """A point in the user's frame, for a message."""
    o = getattr(sim, "origin_um", (0.0, 0.0, 0.0))
    return "(" + ", ".join(f"{float(v) + float(o[a]):.4g}" for a, v in enumerate(c)) + ") um"


def _snapped_label(origin, declared, snapped) -> str:
    """Where the solver runs a source, for a message: the coordinates
    ``snapped`` (um, the corner frame; ``origin`` shifts each into the
    user's) to 4 decimals, more where needed until they differ from
    ``declared`` printed the same way, so the label never repeats the
    declared position."""
    o = [float(v) for v in origin]

    def fixed(c, d):
        return ", ".join(f"{float(v) + o[a]:.{d}f}" for a, v in enumerate(c))

    d = 4
    while d < 12 and fixed(snapped, d) == fixed(declared, d):
        d += 1
    return fixed(snapped, d)


def _yee_point(sim, q, snap: EngineSnap, k: int) -> List[float]:
    """Where the engine runs point dipole ``k`` (um, the corner frame): the
    node of its component's Yee sublattice it snaps to along each axis,
    on the grid lines ``q``."""
    src = sim.sources[k]
    off = _YEE_OFFSETS[src.polarization]
    out = []
    for a in range(3):
        qa = q[_AXES[a]]
        i = snap.node(a, src.center_um[a], off[a])
        out.append(float(qa[i] + off[a] * (qa[i + 1] - qa[i])))
    return out


def _plane_span(q, axis: str, k0: int, before: bool) -> Tuple[float, float]:
    """Along its normal, where a TF/SF plane injects (um): its E row on grid
    line ``k0`` and the H row of its correction half a cell before it
    (``before``: the side below ``k0``; else above)."""
    qa = q[axis]
    k0 = min(max(int(k0), 1), qa.size - 2)       # validate refuses a plane outside
    if before:
        return float(qa[k0 - 1] + 0.5 * (qa[k0] - qa[k0 - 1])), float(qa[k0])
    return float(qa[k0]), float(qa[k0] + 0.5 * (qa[k0 + 1] - qa[k0]))


def _source_regions(sim, q) -> List[Tuple[str, List[float], List[float], Tuple[int, ...]]]:
    """``(label, lo, hi, axes)`` of where each source injects (um, the
    corner frame), with the axes along which its position is checked
    against a change of cell size: a point dipole (all three axes); a sheet
    of dipoles, the wire form of a port's or a beam's launch (the axis it is
    thin along); a plane wave's or mode source's plane (its normal; unbounded
    in it); each face of a TF/SF box (its normal). Every source the
    simulation runs is seen, the launches that ``ports=`` and ``source=``
    add included. Labels name a source by kind and place, not by index.

    Measured where the solver puts each source on the grid lines ``q``
    (:class:`~photonhub.components.grid.EngineSnap`, the indices the
    solver runs at), not where it is declared: each dipole at
    the node of its component's Yee sublattice nearest its centre, ties
    half away from zero (a dipole declared on a grid node two cells from a
    sample runs half a cell nearer it along its polarization); a plane
    wave's or mode source's plane, and each face of a TF/SF box, on its
    snapped grid line with the H row half a cell before it on the side the
    corrections take."""
    snap = EngineSnap(sim)
    origin = getattr(sim, "origin_um", (0.0, 0.0, 0.0))
    out = []
    for first, last in sim._dipole_groups():
        pts = [_yee_point(sim, q, snap, k) for k in range(first, last + 1)]
        lo = [min(p[a] for p in pts) for a in range(3)]
        hi = [max(p[a] for p in pts) for a in range(3)]
        if first == last:
            declared = [float(v) for v in sim.sources[first].center_um]
            label = f"the point dipole at {_point_label(sim, declared)}"
            if any(abs(lo[a] - declared[a]) > 1e-9 for a in range(3)):
                label += (f" (run at ({_snapped_label(origin, declared, lo)}) um, the nearest "
                          f"{sim.sources[first].polarization} point of the grid)")
            out.append((label, lo, hi, (0, 1, 2)))
            continue
        widths = [(hi[a] - lo[a]) / sim._coarsest_cell_um(a) for a in range(3)]
        thin = int(np.argmin(widths))
        out.append((f"the {sim._dipole_group_label(first, last)}", lo, hi, (thin,)))
    for src in sim.sources:
        kind = getattr(src, "type", type(src).__name__)
        if kind in ("plane_wave", "mode_source"):
            a = _AXES.index(src.axis)
            k0 = snap.plane(a, src.position_um)
            lo, hi = [-math.inf] * 3, [math.inf] * 3
            # the TF side lies past k0 in the direction of travel; the H
            # correction half a cell before it
            lo[a], hi[a] = _plane_span(q, src.axis, k0, before=src.direction == "+")
            where = float(src.position_um) + float(origin[a])
            label = f"the {kind.replace('_', ' ')} at {src.axis} = {where:.4g} um"
            plane = float(q[src.axis][min(max(k0, 0), q[src.axis].size - 1)])
            if abs(plane - float(src.position_um)) > 1e-9:
                line = _snapped_label([origin[a]], [float(src.position_um)], [plane])
                label += f" (injected on the grid line {src.axis} = {line} um)"
            out.append((label, lo, hi, (a,)))
        elif kind == "tfsf_box":
            klo, khi = snap.tfsf_planes(src.center_um, src.size_um)
            for a in range(3):
                for sg in (-1.0, 1.0):
                    lo = [float(q[_AXES[j]][min(max(klo[j], 0), q[_AXES[j]].size - 1)])
                          for j in range(3)]
                    hi = [float(q[_AXES[j]][min(max(khi[j], 0), q[_AXES[j]].size - 1)])
                          for j in range(3)]
                    # the face's E row on its plane, the H row half a cell
                    # outside the box
                    k = klo[a] if sg < 0 else khi[a]
                    lo[a], hi[a] = _plane_span(q, _AXES[a], k, before=sg < 0)
                    out.append((f"the TF/SF box's {_side(_AXES[a], sg)} face", lo, hi, (a,)))
    return out


def _structure_label(sim, i: int) -> str:
    st = sim.structures[i]
    return f"structure {i}" + (f" ({st.name!r})" if getattr(st, "name", None) else "")


def _box_gap(lo1, hi1, lo2, hi2) -> float:
    """Distance between two axis-aligned boxes (0 when they touch or
    overlap)."""
    return float(math.sqrt(sum(max(0.0, lo2[a] - hi1[a], lo1[a] - hi2[a]) ** 2 for a in range(3))))


def _advice(sim, faces: Sequence[_Face], q, wlen_um: float, sources,
            skip: frozenset = frozenset()) -> List[str]:
    """The build warnings of one far-field surface (messages). The
    structures ``skip`` (the planar layers a box across a stack projects
    through) are background, not structures near a face."""
    mon = faces[0].mon
    who = _who(mon)
    out: List[str] = []
    bounds = []
    for i, st in enumerate(sim.structures):
        if i in skip:
            continue
        try:
            b = geometry_bounds_um(st.geometry)
        except (TypeError, ValueError, AttributeError):
            continue
        bounds.append((i, [b[a][0] for a in range(3)], [b[a][1] for a in range(3)]))
    half = 0.5 * wlen_um
    for face in faces:
        a = _AXES.index(face.axis)
        lo, hi = face.region(q)
        k_in, s_in = face.innermost(q)
        qa = q[face.axis]
        above = float(qa[min(k_in + NEAR_CELLS, qa.size - 1)] - s_in)
        below = float(s_in - qa[max(k_in - NEAR_CELLS, 0)])
        near = []
        # in plane: within the face's extent widened by two of its cells
        wide_lo, wide_hi = list(lo), list(hi)
        for t in range(3):
            if t == a:
                continue
            qt = q[_AXES[t]]
            i0, i1 = face.node_span(_AXES[t])
            wide_lo[t] = float(qt[max(i0 - NEAR_CELLS, 0)])
            wide_hi[t] = float(qt[min(i1 + 1 + NEAR_CELLS, qt.size - 1)])

        def gap_along(slo, shi):
            if any(shi[t] < wide_lo[t] or slo[t] > wide_hi[t] for t in range(3) if t != a):
                return None
            if slo[a] > s_in:
                return float(slo[a] - s_in), above
            if shi[a] < s_in:
                return float(s_in - shi[a]), below
            return 0.0, above

        for label, slo, shi, _axes in sources:
            g = gap_along(slo, shi)
            if g is not None and g[0] < g[1]:
                near.append(f"{label} at {g[0]:.3g} um")
        for i, blo, bhi in bounds:
            inside = all(blo[t] <= lo[t] and bhi[t] >= hi[t] for t in range(3))
            if inside:
                continue                         # the face sits within it (its medium)
            g = gap_along(blo, bhi)
            if g is not None and g[0] < g[1]:
                near.append(f"{_structure_label(sim, i)} at {g[0]:.3g} um")
        if near:
            out.append(
                f"{who}: {face.where} has {', '.join(near)} from its innermost sample "
                f"({face.axis} = {s_in + float(getattr(sim, 'origin_um', (0, 0, 0))[a]):.6g} um), "
                f"within {NEAR_CELLS} cells; the projection's "
                "error grows sharply with a source or a structure that close to a recorded "
                "sample. Move the surface away from it")
            continue
        closest = None
        for i, blo, bhi in bounds:
            if all(blo[t] <= lo[t] and bhi[t] >= hi[t] for t in range(3)):
                # the face inside a structure (its medium): to that structure's boundary
                d = min(min(lo[t] - blo[t], bhi[t] - hi[t]) for t in range(3))
            else:
                d = _box_gap(lo, hi, blo, bhi)
            if d < half and (closest is None or d < closest[0]):
                closest = (d, i)
        if closest is not None:
            out.append(
                f"{who}: {face.where} is {closest[0]:.3g} um from {_structure_label(sim, closest[1])} "
                f"(its bounding box), closer than half a wavelength in the face's medium "
                f"({half:.3g} um): the evanescent near field there is not radiation, and the "
                "projection reads it as if it were. Move the surface away from the structure")
    # graded meshes: changes of cell size near a box face's normal samples,
    # or near a source
    clear = FACE_CLEARANCE_WAVELENGTHS * wlen_um
    for face in faces:
        if not face.box:
            continue
        d = face_clearance(q[face.axis], face.k)
        if d < clear * (1.0 - 1e-9):        # at the threshold itself: covered
            out.append(
                f"{who}: {face.where} is {d:.3g} um ({d / wlen_um:.3g} wavelengths in its "
                f"medium) from a grid line where the cell size changes, along {face.axis}. "
                f"{_COVERED} A box face is covered when it is at least "
                f"{FACE_CLEARANCE_WAVELENGTHS:g} wavelengths ({clear:.3g} um) from such a change, "
                "measured along its normal from both of its recorded samples, on either "
                "side: end a refinement inside the box with that room to spare, or carry it "
                "that far past every face")
    near_change = SOURCE_CLEARANCE_WAVELENGTHS * wlen_um
    for label, slo, shi, axes in sources:
        hits = []
        for i in axes:
            if not (math.isfinite(slo[i]) and math.isfinite(shi[i])):
                continue
            d = distance_to_change(q[_AXES[i]], slo[i], shi[i])
            if d < near_change * (1.0 - 1e-9):
                hits.append(f"{d:.3g} um along {_AXES[i]}")
        if hits:
            rule = (f"A point source is covered when it is at least "
                    f"{SOURCE_CLEARANCE_WAVELENGTHS:g} wavelengths from every such change, "
                    "along each axis" if len(axes) == 3 else
                    "A source plane (a launch, a plane wave, a mode source, a TF/SF face) is "
                    f"covered when it is at least {SOURCE_CLEARANCE_WAVELENGTHS:g} wavelengths "
                    "from every such change along its normal")
            out.append(
                f"{who}: a source is {', '.join(hits)} from a grid line where the cell size "
                f"changes ({label}), nearer than {SOURCE_CLEARANCE_WAVELENGTHS:g} wavelengths "
                f"in the surface's medium ({near_change:.3g} um). {_COVERED} {rule}; nearer, "
                "the field it radiates is itself asymmetric, which no projection removes "
                f"(measured just past the edge of a refined region: {_EDGE_MEASURED}). Keep "
                "sources that far clear of where a refinement ends")
    return out


#: The covered range the graded-mesh warnings mark the edge of.
_COVERED = ("On a graded mesh the projection's front/back asymmetry is shown to stay "
            "within 2 % of the peak (measured up to 0.93 %) at 30 background cells per "
            "wavelength, for refinements 2 and 3 times as fine as the background, only in "
            "the covered range.")
#: What was measured just outside it, sources beside a change of cell size.
_EDGE_MEASURED = ("up to 1.085 % at three times as fine and 0.92 % at twice as fine, at "
                  "30 background cells per wavelength")


def far_field_advice(sim, surfaces) -> Tuple[str, ...]:
    """The build warnings of the compiled far-field surfaces
    (``surfaces`` from :func:`compile_far_field_monitors`), as messages,
    judged against every source ``sim`` runs: called once its sources are
    final, the launches of ``ports=`` / ``source=`` included."""
    if not surfaces:
        return ()
    q = _lines(sim)
    sources = _source_regions(sim, q)
    advice: List[str] = []
    for faces, wl_max, *rest in surfaces:
        if len(rest) > 1 and rest[1]:
            advice.append(rest[1])
        advice.extend(_advice(sim, faces, q, wl_max, sources,
                              rest[0] if rest else frozenset()))
    return tuple(dict.fromkeys(advice))


def _projection_medium(sim, mon: FarFieldMonitor, faces: Sequence[_Face], q,
                       freqs: np.ndarray
                       ) -> Tuple[Optional[_Stack], Optional[str], Optional[np.ndarray]]:
    """``(stack, note, n_f)``: what a far-field surface projects into, the
    one decision the build and the reload check
    (:func:`projects_through_layers`) share. A closed box across or in
    planar layers projects through ``stack`` (``n_f`` None); any other box
    or plane, and a box in one layer whose stack cannot be read or whose
    faces sit in another medium than its layer, into its one medium
    ``n_f`` (per frequency), with the build's ``note`` where that ignores
    layers. Sets each face's ``n`` for the one-medium case; raises
    ``ValueError`` for what is refused."""
    who = _who(mon)
    # a closed box across or beside planar layers projects through them;
    # any other box or plane sits in one medium
    stack, note = (_planar_stack(sim, mon, faces, q, freqs) if mon.kind == "box"
                   else (None, None))
    n_f = None
    if stack is None or not stack.crossed:
        n_by_face = []
        for face in faces:
            _check_layers(sim, face, q)
            face.n = _sample_medium(sim, face, q, freqs)
            n_by_face.append(face.n)
        if any(not np.allclose(n, n_by_face[0], rtol=1e-9, atol=0.0)
               for n in n_by_face[1:]):
            listing = "; ".join(f"{f.where}: index {_fmt(f.n)}" for f in faces)
            raise ValueError(
                f"{who}: the faces sit in different media ({listing}). A box across an "
                "interface projects through it only when the interface belongs to planar "
                "layers (Box structures that span the whole domain along the two other "
                "axes); otherwise enclose the source in one medium")
        n_f = n_by_face[0]
        if stack is not None:
            layer = stack.n[stack.layer_of(0.5 * sum(_surface_span(faces, q, stack.axis)))]
            if not np.allclose(n_f, layer, rtol=1e-9, atol=0.0):
                note = (f"{who}: the box sits in a medium of index {_fmt(n_f)}, not in the "
                        f"planar layer around it (index {_fmt(layer)}); it is projected "
                        "into its own medium as if that filled all space, which ignores "
                        "the layers: their reflections and the half space beyond them are "
                        "not in the far field")
                stack = None
    if stack is not None:
        if stack.crossed:
            for face in faces:
                _check_layers(sim, face, q)
        n_f = None
    return stack, note, n_f


def compile_far_field_monitors(sim) -> Tuple[tuple, Dict[str, dict], list]:
    """``(monitors, recipes, surfaces)``: ``sim.monitors`` with each
    :class:`FarFieldMonitor` replaced by its face monitors (in place, in
    order), the recipe of each by name, and the compiled surfaces that
    :func:`far_field_advice` judges once the sources are final. Raises
    ``ValueError`` naming the face for what the projection cannot read."""
    q = _lines(sim)
    mons = list(sim.monitors)
    taken = {}
    for m in mons:
        if not isinstance(m, FarFieldMonitor):
            taken[m.name.lower()] = m.name
    out, recipes, surfaces = [], {}, []
    for m in mons:
        if not isinstance(m, FarFieldMonitor):
            out.append(m)
            continue
        who = _who(m)
        if m.name.lower() in taken:
            raise ValueError(f"{who}: another monitor is named {taken[m.name.lower()]!r}; "
                             "far_field(data, name) reads a far-field surface by its name")
        sym = _symmetry(sim)
        for side in m.exclude:
            i = _AXES.index(side[1])
            if sym[i]:
                raise ValueError(
                    f"{who}: exclude leaves out the {side} face, which is normal to the "
                    f"symmetry plane at {side[1]} = {_user(sim, i, 0.0):.6g} um. The run "
                    f"records the +{side[1]} face only and the -{side[1]} face is read as its "
                    "mirror image, so the box is open on both sides of the plane or on "
                    "neither: keep both faces, or drop the symmetry plane")
        freqs = np.asarray(m.freqs_hz, dtype=np.float64)
        faces = _faces(sim, m, q)
        faces = [f for f in faces if _side(f.axis, f.sign) not in m.exclude]
        stack, note, n_f = _projection_medium(sim, m, faces, q, freqs)
        n_min = n_f
        if stack is not None:
            a = stack.axis
            lo = min(face.region(q)[0][a] for face in faces)
            hi = max(face.region(q)[1][a] for face in faces)
            spanned = range(stack.layer_of(lo), stack.layer_of(hi) + 1)
            n_min = np.min(np.stack([stack.n[j] for j in spanned]), axis=0)
            for face in faces:
                if _AXES.index(face.axis) == a:
                    face.n = stack.n[stack.layer_of(face.region(q)[0][a])]
        # the medium wavelength: the shortest sets a plane's stride, the
        # longest every distance the warnings judge (across planar layers,
        # the lowest index among the layers the box spans)
        wl = _C0 / (freqs * n_min) * 1e6
        for face in faces:
            _stride(face, q, float(np.min(wl)))
        for face in faces:
            if face.name.lower() in taken:
                raise ValueError(f"{who}: its {face.where} is named like the monitor "
                                 f"{taken[face.name.lower()]!r}; rename one of them")
            taken[face.name.lower()] = face.name
        taken[m.name.lower()] = m.name
        out.extend(face.monitor(q) for face in faces)
        surfaces.append((faces, float(np.max(wl)),
                         stack.structures if stack is not None else frozenset(), note))
        window = _window_extent(sim, m, sym) if m.kind == "plane" and m.window else None
        recipes[m.name] = recipe(m, faces, n_f, symmetry=sym, window=window, stack=stack)
    return tuple(out), recipes, surfaces


def _declared_plane(mon: FarFieldMonitor, axis: str, sign: float) -> float:
    """The plane a box face is declared on, along its normal (um, the wire
    frame): the box's centre plus or minus half its size."""
    i = _AXES.index(axis)
    return float(mon.center_um[i]) + (0.5 if sign > 0 else -0.5) * float(mon.size_um[i])


def _window_extent(sim, mon: FarFieldMonitor, sym) -> List[list]:
    """``[[axis, fraction, lo_um, hi_um], ...]`` of a plane's edge window,
    one per in-plane axis in xyz order, over the plane's declared extent
    along it (its ``size_um``, or the PML-free interior; across a symmetry
    plane, the mirrored extent), not the recorded samples, which snap to
    the grid and differ between a run with symmetry planes and the full
    run."""
    out = []
    for t, frac in zip((a for a in _AXES if a != mon.axis), mon.window):
        i = _AXES.index(t)
        if mon.size_um is None:
            lo, hi, _kind = sim._nonabsorbing_bounds_um(i)
        else:
            c, size = float(mon.center_um[i]), float(mon.size_um[i])
            lo, hi = c - 0.5 * size, c + 0.5 * size
        lo, hi = float(lo), float(hi)
        if sym[i]:
            lo = -hi
        out.append([t, float(frac), lo, hi])
    return out


def recipe(mon: FarFieldMonitor, faces: Sequence[_Face], n_f: Optional[np.ndarray], *,
           symmetry=(0, 0, 0), window=None, stack: Optional[_Stack] = None) -> dict:
    """The client-state record of one far-field surface (JSON-ready):
    ``far_field`` reads its faces and medium; the geometry is in the wire
    frame, as declared. Only when they apply: ``symmetry``, the run's
    symmetry planes, which ``far_field`` mirrors the faces through;
    ``exclude`` and ``open`` (``[axis, outward sign, plane_um]``, the
    declared plane of each face left out), where ``far_field`` cuts an open
    box's kept faces; ``window`` (``[axis, fraction, lo_um, hi_um]`` per
    in-plane axis), the plane's edge window over its declared extent;
    ``stack`` (``{"axis", "interfaces_um", "n_medium"}``, the interfaces in
    the wire frame and each layer's index per frequency from the ``-axis``
    side up) for a closed box projected through planar layers, whose
    ``n_medium`` is then ``None``. An SDK that does not know the stack (0.1.7
    and earlier) does not refuse such a result: it warns and restores none
    of the run's client state (the user frame, declared ports, the symmetry
    fold and the far-field recipes alike), finds the box's faces by their
    names, and projects them into vacuum, ignoring the layers."""
    out = {"kind": mon.kind,
           "faces": [[f.name, f.axis, float(f.sign)] for f in faces],
           "freqs_hz": [float(f) for f in mon.freqs_hz],
           "n_medium": (None if n_f is None
                        else [float(v) for v in np.atleast_1d(n_f)])}
    if stack is not None:
        out["stack"] = {"axis": _AXES[stack.axis],
                        "interfaces_um": [float(z) for z in stack.interfaces],
                        "n_medium": [[float(v) for v in np.atleast_1d(n)] for n in stack.n]}
    if mon.kind == "box":
        out["center_um"] = [float(v) for v in mon.center_um]
        out["size_um"] = [float(v) for v in mon.size_um]
    else:
        out.update(axis=mon.axis, position_um=float(mon.position_um), direction=mon.direction)
    if any(symmetry):
        out["symmetry"] = [int(v) for v in symmetry]
    if mon.kind == "box" and mon.exclude:
        out["exclude"] = list(mon.exclude)
        out["open"] = [[side[1], 1.0 if side[0] == "+" else -1.0,
                        _declared_plane(mon, side[1], 1.0 if side[0] == "+" else -1.0)]
                       for side in mon.exclude]
    if window is not None:
        out["window"] = window
    return out
