"""The grid a heat problem is solved on, and the regions painted on it.

Inside the simulation the grid is the cross-section's own cells, the optical
mesh lines, so a temperature lands on the optics without being
interpolated. A cell that a bound of the window cuts is cut there. Beyond
the simulation, out to the window, each cell is ``GROWTH`` times the last,
from the outermost optical spacing, at most ``CAP_CELLS`` of that spacing,
and an edge lands on each bound of every painted structure that reaches the
plane: the two ends of its extent along the axis, so a face of a box there
is a cell face, while a slanted or curved face (a polygon's, a cylinder's)
is not, and cuts cells as a face does inside the simulation. Inside the
simulation the edges are the optical mesh lines alone. The cap scales with
the optical cell, so a mesh ladder refines the whole grid.

Regions are painted with the cross-section's own paint
(``CrossSection._paint_cells``), ``supersample`` points per cell and axis,
last structure wins, as its masks are. A cell that one region fills takes
that region's conductivity. A cell that a material face cuts takes the
layered rule on its paint, per axis: along an axis, each line of paint
points that crosses the cell is a series of conductances (their harmonic
mean), and the lines lie side by side (the arithmetic mean of theirs). So a
face across the heat flow is read in series and a face along it in
parallel. The paint puts a face on its own sub-grid, the multiples of
``1 / supersample`` of a cell: a face parallel to a cell face that sits on
that sub-grid is read exactly, and one that does not is read where the paint
puts it, at most half a sub-cell away. The gain over the fill-fraction mean
of the conductivities, which reads a cut layer in parallel both ways, holds
for faces parallel to the axes; on a curved face the rule is first order, and
there the plain harmonic mean is closer. ``CUT_CELL_RULE`` names the rule in
a problem's record and settings.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass

import numpy as np

# each graded cell this many times the last, at most this many optical cells
GROWTH = 1.15
CAP_CELLS = 25
# the rule a cell that a material face cuts takes, named in a problem's
# record and settings (see the module text)
CUT_CELL_RULE = "layered"
# a coordinate this close to another is the same coordinate (microns)
_SAME_UM = 1e-9

_LAYOUTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@dataclass(frozen=True, eq=False)
class HeatLayout:
    """The heat grid of a cross-section: ``edges_um`` and ``centres_um`` per
    in-plane axis in the user's frame, ``fractions`` (each region's fill
    fraction per cell, ``[h, v]``), ``centre_region`` (the index into
    ``names`` of the region painted at each cell centre) and the optical
    spacing at each end of each axis. ``pure_region`` is the region that
    fills a cell, -1 for a cell that a face cuts; ``cut`` holds those cells,
    ``(h indices, v indices, paint)``, the paint ``[cell, h point, v
    point]``. ``supersample`` is the number of paint points per cell and
    axis."""

    edges_um: tuple
    centres_um: tuple
    fractions: dict
    centre_region: np.ndarray
    names: tuple
    end_spacing_um: tuple
    pure_region: np.ndarray
    cut: tuple
    supersample: int

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(len(c) for c in self.centres_um)

    def area_m2(self) -> np.ndarray:
        h, v = (np.diff(e) * 1e-6 for e in self.edges_um)
        return np.outer(h, v)


def _faces_along(xs, letter: str) -> list:
    """The user-frame coordinates along ``letter`` of the faces of every
    painted structure that reaches the section's plane."""
    position = xs.grid.axes.index(letter)
    found = []
    for _region, bounds, at_plane in xs._structure_bounds():
        if at_plane:
            found += [bounds[position][0], bounds[position][1]]
    return found


def _graded(start: float, stop: float, spacing: float, breaks) -> list:
    """Edges from ``start`` to ``stop`` (either way round), the first cell
    ``GROWTH`` times ``spacing``, each next one ``GROWTH`` times the last,
    at most ``CAP_CELLS * spacing``, landing on every break between the two.
    A cell that would leave less than half a cell before a break or the end
    reaches it instead. ``start`` is not returned."""
    sign = 1.0 if stop > start else -1.0
    span = abs(stop - start)
    targets = sorted({abs(b - start) for b in breaks if _SAME_UM < abs(b - start) < span - _SAME_UM
                      and (b - start) * sign > 0.0})
    targets.append(span)
    cap = CAP_CELLS * spacing
    edges, at, size = [], 0.0, spacing
    for target in targets:
        while at < target - _SAME_UM:
            size = min(size * GROWTH, cap)
            at = target if at + 1.5 * size >= target else at + size
            edges.append(start + sign * at)
    return edges


def _axis_edges(lines: np.ndarray, low: float, high: float, breaks) -> tuple:
    """The heat grid's edges along one axis: the optical ``lines`` inside the
    window ``low`` to ``high``, then graded cells out to the window's bounds.
    Returns ``(edges, spacing below, spacing above)``.

    Every optical line inside the window and every face line is an edge.
    Where the window cuts an optical cell, or ends just beyond the
    simulation or just beyond a face, the cell at its bound is thin: it is
    kept, not joined to its neighbour, which would make a cell that
    straddles an optical line or a face. (A graded cell is never thin: the
    last one before a line or the bound is more than half a cell.)"""
    inner = lines[(lines > low + _SAME_UM) & (lines < high - _SAME_UM)]
    if len(inner) == 0:
        raise ValueError("the cross-section's window holds no optical mesh line inside it")
    below_spacing = float(lines[1] - lines[0])
    above_spacing = float(lines[-1] - lines[-2])
    below = _graded(float(inner[0]), low, below_spacing, breaks)[::-1]
    above = _graded(float(inner[-1]), high, above_spacing, breaks)
    edges = np.array([*below, *inner, *above], dtype=np.float64)
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("the heat grid's edges are not increasing")
    return edges, below_spacing, above_spacing


def layout(xs) -> HeatLayout:
    """The heat grid of ``xs``, made once per cross-section. The regions are
    the section's own paint on these cells (``CrossSection._paint_cells``)."""
    held = _LAYOUTS.get(xs)
    if held is not None:
        return held
    window = xs.window_um
    edges, spacings = [], []
    for position, letter in enumerate(xs.grid.axes):
        low, high = window[position]
        lines = np.asarray(xs.optical_grid.edges_um[position], dtype=np.float64)
        axis_edges, below, above = _axis_edges(lines, float(low), float(high), _faces_along(xs, letter))
        edges.append(axis_edges)
        spacings.append((below, above))
    centres = tuple(0.5 * (e[:-1] + e[1:]) for e in edges)
    names = tuple(xs.names)
    centre_region = xs._regions_at(centres[0], centres[1])
    paint = xs._paint_cells(edges, cut=True)
    fractions = {name: paint.counts[number] / float(paint.samples) for number, name in enumerate(names)}
    made = HeatLayout(edges_um=tuple(edges), centres_um=centres, fractions=fractions,
                      centre_region=centre_region, names=names, end_spacing_um=tuple(spacings),
                      pure_region=paint.pure, cut=paint.cut, supersample=paint.per_axis)
    _LAYOUTS[xs] = made
    return made


def conductivity(made: HeatLayout, by_region: np.ndarray) -> np.ndarray:
    """The conductivity of every cell along each in-plane axis, ``[h, v,
    axis]``, from ``by_region`` (one value per region, in the order of
    ``names``): a region's own value in a cell it fills, the layered rule in
    a cell a face cuts (see the module text)."""
    by_region = np.asarray(by_region, dtype=np.float64)
    pure = made.pure_region
    filled = np.where(pure >= 0, by_region[np.maximum(pure, 0)], np.nan)
    result = np.repeat(filled[..., None], 2, axis=-1)
    h_index, v_index, paint = made.cut
    if len(h_index):
        values = by_region[paint]                                   # [cell, h point, v point]
        # along h: each line of constant v is a series along h, the lines in parallel
        result[h_index, v_index, 0] = np.mean(1.0 / np.mean(1.0 / values, axis=1), axis=1)
        # along v: each line of constant h is a series along v, the lines in parallel
        result[h_index, v_index, 1] = np.mean(1.0 / np.mean(1.0 / values, axis=2), axis=1)
    return result


def describe(made: HeatLayout) -> str:
    """One line on the grid, for a check's detail."""
    shape = made.shape
    spans = ", ".join(f"{e[0]:.6g} to {e[-1]:.6g} um" for e in made.edges_um)
    smallest = min(float(np.min(np.diff(e))) for e in made.edges_um)
    largest = max(float(np.max(np.diff(e))) for e in made.edges_um)
    return (f"{shape[0]} x {shape[1]} cells over {spans}, cells {smallest * 1e3:.4g} nm to "
            f"{largest:.4g} um (graded {GROWTH} per cell beyond the simulation, at most {CAP_CELLS} optical cells)"
            if math.isfinite(largest) else "")
