"""Consumers of an index change.

``mode_shift`` turns a change of the optical index into the complex change of
a mode's effective index: its real part is the phase, its imaginary part the
loss (time convention ``exp(-i omega t)``, so a positive imaginary part
absorbs).

Both methods read one discrete problem, the mode solver's own. The solver
samples the section's permittivity at the three E components' own points of
its staggered grid, with its own subpixel averaging: each sample is an
average over a cell around its point, taken sub-sample by sub-sample, and a
region counts at the sub-samples it owns. A change of one region's
permittivity enters that average the same way, as a medium given on nodes
does: it is read at the sub-samples the region owns, linear between the nodes
of the change's own grid, the samples of the field the change came from. The
shipped route (``ph.mapped_medium``) hands the solver a map's nodes the
same way.

Which nodes are read depends on the kind of field a term came from. The
coupling that made the term decides it and the term carries it; nothing is
guessed from the numbers.

- A field that is continuous across the faces of a region, a temperature:
  every node holds data, inside the region and outside it, and the term is
  read between all its nodes. None is discarded.
- A field that lives in its region only, free carriers: the term is read
  from the region's own nodes, those in the region or on a face of it, so
  what it holds at the nodes of another region never enters. A node within
  ``_ON_A_FACE_UM`` of the region is on its face, at every face alike, so
  that round-off does not decide; a node farther out is not the region's
  own, however close. Past its own nodes the term continues on its own line,
  the line through its last two own nodes, for one node and holds its
  nearest value beyond; when that node is more than three times their
  spacing away, the last value is held there too. So a profile that
  changes within one node spacing of a face is read from that line when no
  node lies on the face (``mode_shift`` says what that costs). A term built
  by hand is of this kind, and so is a term whose array lost the record of
  its kind.

Every term is read on the grid it was given on, the terms of a sum too:
nothing is put on a common grid before the reading. The permittivity change
holds the square of the summed index change; it is formed on the nodes of
all the terms together with the mode window's mesh lines between them, so
the square is never read linear across more than a cell. What the change
adds to the solver's samples is read by a central difference of that
sampling.

A change may be on any grid that covers the regions it changes inside the
mode window; it need not be a grid of the domain.

- ``method="first_order"`` sums ``E* . d_eps . E`` over those samples, all
  three E components, each with the area its sample stands for, and divides
  by four times the modal power: ``d_n_eff = c0 eps0 / (4 P) * sum``. For a
  lossless section this is the exact derivative of the solver's eigenvalue,
  so it takes a complex change.
- ``method="solve"`` adds the same change to the solver's samples and solves
  again; the result is the difference of the two effective indices. The
  solver is real, so the change must be real.

All coordinates of a change are in the user's frame; the solver works in the
simulation's own frame, which the domain's ``frame_origin_um`` relates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..analysis import yee_mode as _yee_mode
from ..analysis._paint import paint_structure_indices
from ..components.structures import Box, Medium, PermittivityArray, Structure
from ..constants import c0, eps0
from ..viz import _geometry as _geom
from ._errors import MultiphysicsError
from .fields import SampleGrid, _interpolate_along
from .index_change import IndexChange

__all__ = ["mode_shift"]

_METHODS = ("first_order", "solve")
_AXES = "xyz"
# The relative step of the central difference that reads how the solver's
# permittivity samples follow one region's permittivity. The arithmetic mean
# is linear in it, so the step only matters where the harmonic mean enters
# (cells cut by an interface), and there the error of the difference is of
# the order of the step squared.
_DERIVATIVE_STEP = 1e-4
# Half the distance between the two nodes that stand for an axis a change
# does not vary along: the solver's node lookup takes two nodes per axis, and
# with equal values their placement is immaterial.
_INVARIANT_HALF_SPAN_UM = 0.5
# The size of the box that stands for the background where the solver's
# sampling needs a structure to carry a change: larger than any simulation.
_EVERYWHERE_UM = 1e9
# A tensor counts as symmetric when its two halves agree to this part of its
# largest entry: round-off of a tensor built by a rotation, not a tolerance.
_SYMMETRY_ROUND_OFF = 1e-12
# How far past a region's own nodes its change continues on its own line: to a
# node no farther from the nearest own node than this many times the spacing
# of the own nodes that give the line's slope. A node farther out holds the
# nearest own value. A line drawn over a short spacing is not carried over a
# long one: on a map whose nodes are 2 pm apart at a step and 1.6 um apart
# beside it, the line through the step would read a hundred thousand times
# the map's value at the next node. Three covers the cells of a graded mesh,
# whose neighbours differ by less than that. The spacings are those of the
# term's own nodes: the continuation is taken on them, before the mode
# window's mesh lines come between them. Taken after, a node and a mesh line
# a fraction of a nanometre apart gave the slope, and the next node of a map
# on nodes 40 nm apart looked too far for the line.
_CONTINUE_WITHIN = 3.0
# A sub-sample this far beyond a change's outermost node is still covered, and
# a change given this far from the section's plane is on it: round-off, as in
# SampleGrid.same_as.
_ROUND_OFF_UM = 1e-9
# A node this close to a region, along either in-plane axis, is the region's
# own: a node on a face, as a map with a node on the face gives it, whichever
# way round-off puts it. Ten picometres. A stored face was measured 2.4e-8 um
# from the user's coordinate of it, four hundred times less; the nodes of a
# map lie nanometres apart, hundreds of times more.
_ON_A_FACE_UM = 1e-5


class _SimulationView:
    """A simulation as the permittivity sampler reads it, with other
    structures and another background. Everything else is the simulation's
    own. The simulation itself is never changed."""

    # every structure whose permittivity is moved is keyed on its own medium
    _medium_aliases = None

    def __init__(self, sim, structures, background):
        self._sim = sim
        self.structures = structures
        self.background = background

    def __getattr__(self, name):
        if name == "_sim":
            raise AttributeError(name)
        return getattr(self._sim, name)


@dataclass(frozen=True)
class _Section:
    """The unperturbed mode of a section, with what the sums over it need."""

    sim: object
    params: dict
    wlen_um: float
    freq_hz: float
    geom: object              # the solver's window: its node lines, spacings and boundary rules
    vectors: tuple            # the solver's three permittivity samples, flat
    mode: object              # the unperturbed mode
    areas_um2: tuple          # the area each sample of the three E components stands for, flat


def _flat(array) -> np.ndarray:
    """A mode array ``[iv, ih]`` in the solver's flat order ``[ih * nv + iv]``."""
    return np.asarray(array).T.ravel()


def _samples(sim, params: dict, freq_hz: float, anchors=None):
    """The solver's three permittivity samples on the mode window of
    ``params`` and the window itself. ``anchors`` gives a permittivity to
    media by ``id()``, in place of their own."""
    # the in-plane order is the stored one, whatever view the caller draws
    with _geom.displayed_transposed(False):
        sample, geom = _yee_mode.staggered_eps_sampler(
            sim, params["axis"], params["plane_value_um"], h_center=params["h_center_um"],
            v_center=params["v_center_um"], half_w=params["half_w_um"], half_v=params["half_v_um"],
            dl=params["dl_um"], supersample=params["supersample"], eps_of_medium=anchors)
        return sample(freq_hz), geom


def _sampling_derivative(sim, params: dict, freq_hz: float, positions: tuple, nodes_um: tuple,
                         change: np.ndarray) -> tuple:
    """What a change of one region's permittivity adds to the solver's three
    permittivity samples, to first order: the region is the structures at
    ``positions`` of ``sim.structures``, or the background when there are
    none. Three flat arrays, one per E component: along the window's first
    axis, along its second, along the guide.

    ``change`` is real, not zero everywhere, and given on the nodes
    ``nodes_um``, one array per axis x, y, z in the simulation's own frame.
    The solver reads it as it reads a medium given on nodes: at every
    sub-sample the region owns, linear between the nodes, the outermost value
    beyond them. The result is the central difference of the solver's
    samples along the change.

    The region's structures get one medium object of their own in a view of
    the simulation, so a medium object that another region shares stays as it
    is. The background has no structure to hold a medium on nodes: in its
    view a box that holds everything is painted first, under every structure
    of the simulation."""
    structures = tuple(sim.structures)
    if positions:
        medium = structures[positions[0]].medium
        value = float(medium.permittivity_at_hz(freq_hz))
    else:
        value = float(sim.background.permittivity)
        medium = Medium(permittivity=value)
        everywhere = Structure(geometry=Box(center_um=(0.0, 0.0, 0.0), size_um=(_EVERYWHERE_UM,) * 3),
                               medium=medium)
    size = float(np.max(np.abs(change)))
    unit = np.asarray(change, dtype=float) / size
    step = _DERIVATIVE_STEP * max(abs(value), 1.0)

    def sampled(sign: float):
        # built without the checks of a medium on the wire: a view for the sampler, never a simulation
        on_nodes = PermittivityArray.model_construct(shape=unit.shape, values=(value + sign * step * unit).ravel(),
                                                     coords_um=tuple(nodes_um), conductivity_s_per_m=None)
        own = medium.model_copy(update={"permittivity_data": on_nodes})
        if positions:
            changed = list(structures)
            for position in positions:
                changed[position] = structures[position].model_copy(update={"medium": own})
        else:
            changed = [everywhere.model_copy(update={"medium": own}), *structures]
        return _samples(_SimulationView(sim, tuple(changed), sim.background), params, freq_hz)[0]

    above, below = sampled(1.0), sampled(-1.0)
    return tuple(size * (up - down) / (2.0 * step) for up, down in zip(above, below))


def _permittivity_derivative(sim, params: dict, freq_hz: float, positions: tuple) -> tuple:
    """The derivative of the solver's three permittivity samples with respect
    to the permittivity of one region, changed alike everywhere: the
    structures at ``positions`` of ``sim.structures``, or the background when
    there are none. Three flat arrays, as :func:`_sampling_derivative` gives
    them. For the component along the guide it is the share of the region in
    the cell around each point."""
    nodes = tuple(np.array([-_INVARIANT_HALF_SPAN_UM, _INVARIANT_HALF_SPAN_UM]) for _ in _AXES)
    return _sampling_derivative(sim, params, freq_hz, positions, nodes, np.ones((2, 2, 2)))


def _own_nodes(sim, params: dict, positions: tuple, h_nodes: np.ndarray, v_nodes: np.ndarray,
               within_um: tuple | None = None) -> np.ndarray:
    """Which nodes ``[h, v]`` of the section's plane are a region's own: the
    structures at ``positions`` of ``sim.structures``, or the background
    when there are none. The nodes are in the simulation's own frame, along
    the window's two axes.

    A node is the region's own when it lies in the region, on one of its
    faces, or within ``within_um`` of the region along the two axes
    (``_ON_A_FACE_UM`` unless given). So a node that a map puts on a face
    is the region's own whichever way round-off puts it, at every face
    alike, and it is the own node of both regions the face parts. The paint
    is the solver's own, the last structure that holds a point; the node is
    asked there and at the eight points ``within_um`` around it."""
    axis = params["axis"]
    if within_um is None:
        within_um = (_ON_A_FACE_UM, _ON_A_FACE_UM)
    own = None
    for h_off in ((-within_um[0], 0.0, within_um[0]) if within_um[0] else (0.0,)):
        for v_off in ((-within_um[1], 0.0, within_um[1]) if within_um[1] else (0.0,)):
            painted = paint_structure_indices(sim.structures, axis, params["plane_value_um"], h_nodes + h_off,
                                              v_nodes + v_off, in_plane=_geom.physical_in_plane_axes(axis)).T
            held = np.isin(painted, positions) if positions else painted == -1
            own = held if own is None else own | held
    return own


def _slope_between_own_nodes(values: np.ndarray, own: np.ndarray, nodes: np.ndarray, axis: int) -> tuple:
    """``(slope, apart)`` along ``axis`` at every node, from its own
    neighbours only. The slope of ``values`` is the mean of the two
    one-sided slopes towards neighbours that are ``own`` too, the one there
    is where there is one, zero where there is none. ``apart`` is the
    distance to the farther of those neighbours, the spacing the slope was
    taken over; zero where there is none."""
    held, inside = np.moveaxis(values, axis, 0), np.moveaxis(own, axis, 0)
    spacing = np.diff(nodes).reshape((-1,) + (1,) * (held.ndim - 1))
    rise = (held[1:] - held[:-1]) / spacing
    both = inside[1:] & inside[:-1]
    total, count, apart = np.zeros(held.shape), np.zeros(held.shape), np.zeros(held.shape)
    for side in (slice(None, -1), slice(1, None)):          # the neighbour above, the neighbour below
        total[side] += np.where(both, rise, 0.0)
        count[side] += both
        apart[side] = np.maximum(apart[side], np.where(both, spacing, 0.0))
    slope = np.divide(total, count, out=np.zeros(held.shape), where=count > 0)
    return np.moveaxis(slope, 0, axis), np.moveaxis(apart, 0, axis)


def _continued(values: np.ndarray, own: np.ndarray, nodes: tuple) -> np.ndarray:
    """``values`` on the nodes ``[h, v]`` with every node outside the region
    given the region's own continuation, so that reading between nodes takes
    nothing from outside: a node next to an ``own`` one continues the line
    through the nearest own node, with the slope the own nodes around that
    one have; a node farther out holds the nearest own value. So does a node
    next to an own one that lies farther from it, along an axis, than
    ``_CONTINUE_WITHIN`` times the spacing that slope was taken over: along
    that axis it holds. A region that owns no node, or every node, leaves
    the values as they are."""
    if own.all() or not own.any():
        return values
    from scipy import ndimage

    nearest = tuple(ndimage.distance_transform_edt(~own, return_distances=False, return_indices=True))
    next_to_own = ndimage.binary_dilation(own, structure=np.ones((3, 3), dtype=bool)) & ~own
    out = np.where(own, values, values[nearest])
    for axis, points in enumerate(nodes):
        shape = [1, 1]
        shape[axis] = len(points)
        away = np.reshape(points, shape) - points[nearest[axis]]
        slope, apart = (found[nearest] for found in _slope_between_own_nodes(values, own, points, axis))
        on_the_line = next_to_own & (np.abs(away) <= _CONTINUE_WITHIN * apart)
        out = out + np.where(on_the_line, slope * away, 0.0)
    return out


def _window(params: dict):
    """The mode solver's window for ``params``: its node lines, spacings and
    boundary rules, as the solver's own sampler builds them."""
    dl = params["dl_um"]
    with _geom.displayed_transposed(False):
        return _yee_mode._WindowGeom(*_yee_mode.window_nodes(
            params["sim"], params["axis"], h_center=params["h_center_um"], half_w=params["half_w_um"],
            v_center=params["v_center_um"], half_v=params["half_v_um"], dl=dl), dl=dl)


def _own_on(sim, params: dict, geom, positions: tuple, sampled: tuple, h_nodes: np.ndarray,
            v_nodes: np.ndarray) -> np.ndarray:
    """Which nodes ``[h, v]`` of a term's grid are a region's own.
    ``sampled`` says which of the two in-plane axes the grid samples. A node
    of a grid that samples both is the region's own when it lies in the
    region or on a face of it (:func:`_own_nodes`). A node of a grid that
    lacks an in-plane axis stands for the line across the window along that
    axis, and is the region's own when the region holds any of the solver's
    sub-samples on that line; along the axis the grid does sample, a node on
    a face is the region's own as before."""
    count = int(params["supersample"])
    lines = []
    for has, nodes, ladder, spacing, period in ((sampled[0], h_nodes, geom.h_nodes, geom.h_dq, geom.h_period),
                                                (sampled[1], v_nodes, geom.v_nodes, geom.v_dq, geom.v_period)):
        if not has:
            nodes = _yee_mode._fine_centers_graded(ladder, spacing, geom.dl, 0.5, count)
            nodes = nodes if period is None else np.mod(nodes, period)
        lines.append(nodes)
    own = _own_nodes(sim, params, positions, lines[0], lines[1],
                     tuple(_ON_A_FACE_UM if has else 0.0 for has in sampled))
    for index, has in enumerate(sampled):
        if not has:
            own = own.any(axis=index, keepdims=True)
    return own


def _prepared(domain, change: IndexChange, params: dict) -> IndexChange:
    """The change as the readout takes it: every term read onto one grid of
    the section's plane, term by term, each from the grid it was given on
    and by the kind of its field. Nothing is put on a common grid before
    that reading, so a term of a sum is never read at the nodes of another
    term.

    Per term, on the term's own nodes:

    - A grid that samples the axis of the guide is read at the section's
      plane, linear between its nodes there.
    - A term whose field is continuous across the faces of a region is left
      as it is: every node holds data and none is discarded.
    - A term whose field lives in its region only is continued past the
      region's own nodes (:func:`_own_on`, :func:`_continued`), so nothing
      it holds at the nodes of another region is read into its region.

    Then the term is read, multilinear between its nodes, onto the grid the
    readout works on: the nodes of every term together with the mode
    window's mesh lines between them. A term's own nodes are nodes of that
    grid, so this changes nothing of the term between them. The
    permittivity change, which holds the square of the summed index change,
    is formed on that grid, at nodes no farther apart than a cell: formed at
    the nodes of a coarse field alone and read linear between them, the
    square of a temperature given on two nodes 6 um apart was 2.4e-4 of the
    shift off.

    The result has no band and no provenance, and its terms are read as they
    are, with no continuation left to do; its grid is in the user's frame
    and samples the in-plane axes any term's grid samples."""
    axis = params["axis"]
    letters = _geom.physical_in_plane_axes(axis)
    origin = domain.frame_origin_um
    shifts = [origin[_AXES.index(letter)] for letter in letters]
    geom = _window(params)
    centres = (float(params["h_center_um"]), float(params["v_center_um"]))
    plane = np.array([float(params["plane_value_um"]) + origin[_AXES.index(axis)]])

    read, own = [], {}                                # each term on its own nodes [h, v], continued
    for region, kind, values, grid, continuous in change._given_terms():
        if axis in grid.axes:
            position = grid.axes.index(axis)
            values = np.take(_interpolate_along(values, position, grid.coords_um[position], plane), 0, axis=position)
        sampled = tuple(letter in grid.axes for letter in letters)
        # the term's nodes along the two in-plane axes, in the simulation's own frame; one node, at the
        # window's centre, along an axis its grid does not sample
        nodes = tuple(np.asarray(grid.coords_um[grid.axes.index(letter)], dtype=float) - shift
                      if has else np.array([centre])
                      for letter, has, shift, centre in zip(letters, sampled, shifts, centres))
        components = values.shape[sum(sampled):]
        values = np.array(values.reshape((len(nodes[0]), len(nodes[1])) + components))
        if not continuous and any(sampled):
            key = (region, id(grid))
            if key not in own:
                own[key] = _own_on(params["sim"], params, geom, domain.structures_of(region), sampled, *nodes)
            for index in np.ndindex(*components):
                part = values[(..., *index)]
                if np.iscomplexobj(part):
                    part = _continued(part.real, own[key], nodes) + 1j * _continued(part.imag, own[key], nodes)
                else:
                    part = _continued(part, own[key], nodes)
                values[(..., *index)] = part
        read.append((region, kind, values, nodes, sampled))

    # the grid the readout works on: the nodes of every term, with the window's mesh lines between them
    any_samples = [any(sampled[index] for *_term, sampled in read) for index in (0, 1)]
    if not any(any_samples):
        any_samples[0] = True                         # changes along the guide alone: one node across
    held = []
    for index, (ladder, spacing) in enumerate(((geom.h_nodes, geom.h_dq), (geom.v_nodes, geom.v_dq))):
        points = np.unique(np.concatenate([nodes[index] for *_term, nodes, sampled in read if sampled[index]]
                                          or [np.array([centres[index]])]))
        lines = np.append(ladder, ladder[-1] + (geom.dl if spacing is None else spacing[-1]))
        every = np.unique(np.concatenate([points, lines[(lines > points[0]) & (lines < points[-1])]]))
        held.append(every[np.concatenate(([True], np.diff(every) > _ROUND_OFF_UM))])
    keep = tuple(slice(None) if has else 0 for has in any_samples)
    terms = []
    for region, kind, values, nodes, _sampled in read:
        for index in (0, 1):                          # along an axis it has one node on, a term does not vary
            values = _interpolate_along(values, index, nodes[index], held[index])
        terms.append((region, kind, values[keep]))
    in_user_frame = SampleGrid(tuple(letter for letter, has in zip(letters, any_samples) if has),
                               tuple(points + shift for points, shift, has in zip(held, shifts, any_samples) if has))
    return IndexChange(in_user_frame, tuple(terms))


def _sub_samples(params: dict) -> tuple:
    """The mode solver's sub-samples of the window of ``params``, laid out
    as the solver's own sampler lays them out: ``((h points, v points,
    structure index [h, v]), ...)``, one entry for the cells of each of the
    three E components, in the simulation's own frame; the index is -1 for
    the background."""
    sim, axis, dl, count = params["sim"], params["axis"], params["dl_um"], int(params["supersample"])
    geom = _window(params)
    found = []
    for off_h, off_v in ((0.5, 0.0), (0.0, 0.5), (0.0, 0.0)):
        if geom.graded:
            h_points = _yee_mode._fine_centers_graded(geom.h_nodes, geom.h_dq, dl, off_h, count)
            v_points = _yee_mode._fine_centers_graded(geom.v_nodes, geom.v_dq, dl, off_v, count)
        else:
            h_points, v_points = _yee_mode._fine_centers(geom.h_lo, geom.v_lo, geom.nh, geom.nv, dl,
                                                         off_h, off_v, count)
        if geom.h_period is not None:
            h_points = np.mod(h_points, geom.h_period)
        if geom.v_period is not None:
            v_points = np.mod(v_points, geom.v_period)
        painted = paint_structure_indices(sim.structures, axis, params["plane_value_um"], h_points, v_points,
                                          in_plane=_geom.physical_in_plane_axes(axis)).T
        found.append((h_points, v_points, painted))
    return tuple(found)


def _check_plane(domain, grids, params: dict) -> None:
    """Refuse a change whose grid does not fit the section along the guide:
    one given on another plane, or one that varies along the guide and does
    not reach the section's plane. ``grids`` are the grids the change's
    terms were given on."""
    axis = params["axis"]
    plane = float(params["plane_value_um"]) + domain.frame_origin_um[_AXES.index(axis)]
    for grid in grids:
        if axis in grid.fixed_um and abs(grid.fixed_um[axis] - plane) > _ROUND_OFF_UM:
            raise MultiphysicsError(
                "multiphysics-grid-mismatch",
                f"the index change is given on the plane {axis} = {grid.fixed_um[axis]:.6g} um, on the grid "
                f"{grid._describe()}; the section is the plane {axis} = {plane:.6g} um",
                "Build the change from a field on this section's plane. A grid that neither samples nor "
                f"fixes {axis} does not vary along it and fits every plane.")
        if axis in grid.axes:
            nodes = grid.coords_um[grid.axes.index(axis)]
            if len(nodes) > 1 and not nodes[0] - _ROUND_OFF_UM <= plane <= nodes[-1] + _ROUND_OFF_UM:
                raise MultiphysicsError(
                    "multiphysics-grid-mismatch",
                    f"the index change varies along {axis}, the axis of the guide, and is given from {axis} = "
                    f"{nodes[0]:.6g} to {nodes[-1]:.6g} um, on the grid {grid._describe()}; the section is "
                    f"the plane {axis} = {plane:.6g} um, which that grid does not reach",
                    "Give the field on a grid that reaches the section's plane.")


def _span(grid: SampleGrid, letter: str):
    """Where ``grid`` holds a change along the axis ``letter``, in the
    user's frame: ``(low, high)``, or ``None`` where the change does not
    vary. A grid with cell edges holds it within its outermost cells, a grid
    of nodes between its outermost nodes, and a grid that fixes the axis at
    that one position. An axis the grid neither samples nor fixes, or
    samples once without a cell, does not vary."""
    if letter in grid.fixed_um:
        return grid.fixed_um[letter], grid.fixed_um[letter]
    if letter not in grid.axes:
        return None
    position = grid.axes.index(letter)
    if grid.edges_um is not None:
        return float(grid.edges_um[position][0]), float(grid.edges_um[position][-1])
    nodes = grid.coords_um[position]
    return None if len(nodes) == 1 else (float(nodes[0]), float(nodes[-1]))


def _holds(span, low: float, high: float) -> bool:
    """Whether ``span`` of :func:`_span` holds everything from ``low`` to
    ``high``, to round-off."""
    return span is None or (span[0] <= low + _ROUND_OFF_UM and span[1] >= high - _ROUND_OFF_UM)


def _reach(sub_samples: tuple, positions: tuple, window: tuple) -> list:
    """Where a region reaches inside ``window`` along the two in-plane axes:
    ``[(low, high), (low, high)]`` over the mode solver's sub-samples that
    the region owns there, in the simulation's own frame; ``None`` for both
    when it owns none. The region is the structures at ``positions``, or the
    background when there are none."""
    low, high = [math.inf, math.inf], [-math.inf, -math.inf]
    for h_points, v_points, painted in sub_samples:
        own = np.isin(painted, positions) if positions else painted == -1
        for index, (points, (first, last)) in enumerate(zip((h_points, v_points), window)):
            inside = (points >= first - _ROUND_OFF_UM) & (points <= last + _ROUND_OFF_UM)
            own = own & (inside[:, None] if index == 0 else inside[None, :])
        for index, points in enumerate((h_points, v_points)):
            held = points[own.any(axis=1 - index)]
            if held.size:
                low[index], high[index] = min(low[index], float(held.min())), max(high[index], float(held.max()))
    return [None if a > b else (a, b) for a, b in zip(low, high)]


def _check_cover(domain, change: IndexChange, params: dict) -> None:
    """Refuse a change that does not cover a region it changes.

    A term covers its region when every sub-sample of the mode solver that
    the region owns inside the mode window lies where the grid the term was
    given on holds the change (:func:`_span`), along both in-plane axes. The
    mode window is the one asked for, the centre and the half-widths of the
    domain's mode solve. The solver widens it to whole cells, and what it
    reads there, beyond the window asked for, is the change's outermost
    value."""
    letters = _geom.physical_in_plane_axes(params["axis"])
    origin = [domain.frame_origin_um[_AXES.index(letter)] for letter in letters]
    # the window asked for, in the user's frame
    window = tuple((centre - half + shift, centre + half + shift) for centre, half, shift in
                   zip((params["h_center_um"], params["v_center_um"]),
                       (params["half_w_um"], params["half_v_um"]), origin))
    # each term's region with the grid the term was given on, each pair once
    given = tuple(dict.fromkeys(zip((region for region, _kind, _values in change.terms),
                                    change._term_grids())))
    if all(_holds(_span(grid, letter), low, high)
           for _region, grid in given for letter, (low, high) in zip(letters, window)):
        return                                        # every grid holds the whole window: nothing to paint

    sub_samples = _sub_samples(params)
    stored_window = tuple((low - shift, high - shift) for (low, high), shift in zip(window, origin))
    reach = {}
    for region, grid in given:
        if region not in reach:
            reach[region] = _reach(sub_samples, domain.structures_of(region), stored_window)
        for letter, shift, reached in zip(letters, origin, reach[region]):
            span = _span(grid, letter)
            if reached is None or _holds(span, reached[0] + shift, reached[1] + shift):
                continue
            if letter in grid.fixed_um:
                is_given = f"is given at one position along {letter}, {letter} = {span[0]:.6g} um"
            else:
                is_given = f"is given along {letter} from {span[0]:.6g} to {span[1]:.6g} um"
            asked = " and ".join(f"{name} from {low:.6g} to {high:.6g} um"
                                 for name, (low, high) in zip(letters, window))
            raise MultiphysicsError(
                "multiphysics-grid-mismatch",
                f"the index change of region {region!r} {is_given}, on the grid {grid._describe()}; inside "
                f"the mode window the region reaches along {letter} from {reached[0] + shift:.6g} to "
                f"{reached[1] + shift:.6g} um, so the change does not cover it",
                f"Give the field on a grid that covers the region inside the mode window ({asked}), or "
                "leave the region out of the change: a coupling takes regions=[...].")


def _areas_um2(geom) -> tuple:
    """The area each sample stands for, per E component, flat. A component
    sits half a step along its own axis, where the cell's own width counts,
    and on the node lines of the other axis, where the width between the two
    neighbouring cell centres counts. On a uniform mesh every area is one
    cell's."""

    def widths(spacing, count, rule):
        if spacing is None:
            uniform = np.full(count, float(geom.dl))
            return uniform, uniform
        spacing = np.asarray(spacing, dtype=float)
        return spacing, _yee_mode.dual_spacings(spacing, periodic=(rule == "periodic"))

    h_cell, h_node = widths(geom.h_dq, geom.nh, geom.h_bc)
    v_cell, v_node = widths(geom.v_dq, geom.nv, geom.v_bc)
    return (np.outer(h_cell, v_node).ravel(), np.outer(h_node, v_cell).ravel(), np.outer(h_node, v_node).ravel())


def _modal_power(mode, areas_um2: tuple) -> float:
    """The power the mode carries along the guide, in watts: half the real
    part of ``Ex Hy* - Ey Hx*`` summed with each sample's own area. On a
    uniform window this is ``VectorMode.modal_power()``; on a graded one that
    method takes one cell area for every sample, and this does not."""
    flux = (np.real(_flat(mode.ex) * np.conj(_flat(mode.hy))) * areas_um2[0]
            - np.real(_flat(mode.ey) * np.conj(_flat(mode.hx))) * areas_um2[1])
    return 0.5 * float(np.sum(flux)) * 1e-12


def _eigen_modes(geom, vectors, params: dict, wlen_um: float) -> list:
    """The solver's modes for three permittivity vectors on the window
    ``geom``, as many trial modes as the section's own solve asks for."""
    count = params["num_modes"] or max(6, params["mode_index"] + 3)
    return _yee_mode._solve_yee_eig(*vectors, geom.nh, geom.nv, wlen_um, params["dl_um"], count,
                                    h_min_bc=geom.h_bc, v_min_bc=geom.v_bc, dq_h=geom.h_dq, dq_v=geom.v_dq)


def _solve_section(domain, mode: str | None, wlen_um: float) -> _Section:
    """Solve the unperturbed mode of the domain's section, the mode the
    domain's own solve returns, on the solver's own samples."""
    params = domain.solve_params(mode)
    sim = params["sim"]
    freq_hz = c0 / (wlen_um * 1e-6)
    vectors, geom = _samples(sim, params, freq_hz)
    cut = [name for name, rule in (("first", geom.h_bc), ("second", geom.v_bc)) if rule in ("pec", "pmc")]
    if cut:
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            "the mode window reaches a symmetry plane of the simulation on its "
            f"{' and its '.join(cut)} in-plane axis, so the solver works on a part of the section; "
            "mode_shift sums over a whole section",
            "Build the simulation without the symmetry plane for this readout.")
    modes = _eigen_modes(geom, vectors, params, wlen_um)
    chosen = _yee_mode._pick_yee(modes, params["pol"], params["mode_index"], params["axis"],
                                 params["plane_value_um"])
    _yee_mode._warn_tight_window(chosen, geom, params["axis"], params["plane_value_um"])
    return _Section(sim=sim, params=params, wlen_um=wlen_um, freq_hz=freq_hz, geom=geom, vectors=vectors,
                    mode=chosen, areas_um2=_areas_um2(geom))


def _checked_arguments(change, wlen_um, method: str) -> float:
    """The refusals that need neither the domain nor a solve."""
    if method not in _METHODS:
        raise ValueError(f"method must be one of {list(_METHODS)}, got {method!r}")
    if not isinstance(change, IndexChange):
        raise TypeError("mode_shift takes an IndexChange, the result of a coupling such as thermo_optic")
    wlen_um = float(wlen_um)
    if not (math.isfinite(wlen_um) and wlen_um > 0.0):
        raise ValueError(f"wlen_um must be a positive, finite wavelength in microns, got {wlen_um}")
    change._check_band(wlen_um)
    if method == "solve" and not change.is_real:
        raise MultiphysicsError(
            "multiphysics-complex-input",
            "the index change is not real: it carries an absorption change or an imaginary permittivity "
            "change, and mode_shift(method='solve') solves a real section",
            "Use mode_shift(..., method='first_order'), which takes a complex change.")
    return wlen_um


def _region_changes(domain, change: IndexChange, wlen_um: float, method: str) -> tuple:
    """``({region: permittivity change}, grid)``: the permittivity change of
    every region the change touches, in the x, y, z axes, on the grid the
    readout takes the change on (:func:`_prepared`), with the refusals that
    need the domain and no solve: a region the domain does not know or the
    simulation does not hold, a grid that does not fit the section, by its
    plane (:func:`_check_plane`) or because a term does not cover its region
    (:func:`_check_cover`), and a change the methods do not take."""
    names = tuple(domain.names)
    for region in change.regions:
        if region not in names:
            raise MultiphysicsError(
                "multiphysics-unknown-structure",
                f"the index change names the region {region!r}; the regions are {list(names)}")
    if not change.terms:
        return {}, change.grid
    params = domain.solve_params()
    _check_plane(domain, change._term_grids(), params)
    held = len(params["sim"].structures)              # how many structures the simulation holds
    for region in change.regions:
        positions = domain.structures_of(region)
        if any(position >= held for position in positions):
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"the index change names the region {region!r}, which holds an extra structure of the "
                "cross-section; the simulation does not hold that structure, so the mode solver does not "
                "see it and has no permittivity of it to change",
                "Add the structure to the simulation, or leave the region out of the change: a coupling "
                "takes regions=[...].")
    _check_cover(domain, change, params)
    change = _prepared(domain, change, params)
    plain = len(change.grid.shape)
    changes = {}
    for region in change.regions:
        eps_base = domain.property_of(region, "optical_permittivity", wlen_um=wlen_um)
        if isinstance(eps_base, tuple):
            if any(kind != "deps" for name, kind, _values in change.terms if name == region):
                raise MultiphysicsError(
                    "multiphysics-unsupported-input",
                    f"region {region!r} holds a diagonal medium (permittivity_xyz), which has no single "
                    "index for an index or an absorption change to act on",
                    "Give the change of this region as a permittivity change, a 'deps' term.")
            eps_base = 1.0                            # no index term reads it
        d_eps = change.delta_eps(region, eps_base, wlen_um)
        if d_eps.ndim == plain + 2:
            mirrored = np.swapaxes(d_eps, -1, -2)
            if np.max(np.abs(d_eps - mirrored)) > _SYMMETRY_ROUND_OFF * np.max(np.abs(d_eps)):
                raise MultiphysicsError(
                    "multiphysics-unsupported-input",
                    f"the permittivity change of region {region!r} is a tensor that is not symmetric; "
                    "mode_shift takes a symmetric tensor",
                    "Give a tensor equal to its transpose.")
            d_eps = 0.5 * (d_eps + mirrored)
        if method == "solve":
            if np.iscomplexobj(d_eps):
                raise MultiphysicsError(
                    "multiphysics-complex-input",
                    f"the permittivity change of region {region!r} is not real at {wlen_um:g} um: the "
                    f"region's own permittivity is complex ({complex(eps_base):.6g}), so a change of its "
                    "index changes its loss, and mode_shift(method='solve') solves a real section",
                    "Use mode_shift(..., method='first_order'), which takes a complex change.")
            if d_eps.ndim == plain + 2 and np.any(d_eps * (1.0 - np.eye(3))):
                raise MultiphysicsError(
                    "multiphysics-unsupported-input",
                    f"the permittivity change of region {region!r} has off-diagonal parts, and "
                    "mode_shift(method='solve') solves a section with a diagonal permittivity",
                    "Use mode_shift(..., method='first_order'), which takes a symmetric tensor.")
        changes[region] = d_eps
    return changes, change.grid


def _perturbation(domain, section: _Section, changes: dict, grid: SampleGrid) -> tuple:
    """What the region changes add to the solver's samples.

    ``(delta, cross)``: ``delta`` holds three flat arrays, the change of the
    permittivity each E component sees at its own points; ``cross`` holds the
    off-diagonal parts at the node points, for the component pairs (first,
    second), (first, guide), (second, guide), or ``None`` without a full
    tensor.

    ``changes`` and ``grid`` are what :func:`_region_changes` gives: each
    region's permittivity change on the grid the readout works on, every
    term already read there by its own kind (:func:`_prepared`). It is read
    as it is, linear between the nodes of ``grid``, at the sub-samples of
    the solver that the region owns (:func:`_sampling_derivative`)."""
    params, geom = section.params, section.geom
    axis = params["axis"]
    h_letter, v_letter = _geom.physical_in_plane_axes(axis)
    along, across_h, across_v = (_AXES.index(a) for a in (axis, h_letter, v_letter))
    origin = domain.frame_origin_um

    def nodes_along(letter, index, centre) -> np.ndarray:
        # the nodes of the change's grid, moved into the simulation's own frame; a change does not
        # vary along an axis its grid does not sample, and has one node there, at the window's centre
        if letter not in grid.axes:
            return np.array([float(centre)])
        return np.asarray(grid.coords_um[grid.axes.index(letter)], dtype=float) - origin[index]


    def two_or_more(points) -> np.ndarray:
        # the solver's node lookup takes two nodes or more per axis
        return points if len(points) > 1 else points[0] + np.array([-1.0, 1.0]) * _INVARIANT_HALF_SPAN_UM

    h_nodes = nodes_along(h_letter, across_h, params["h_center_um"])
    v_nodes = nodes_along(v_letter, across_v, params["v_center_um"])
    lookup = [None, None, None]
    lookup[across_h], lookup[across_v] = two_or_more(h_nodes), two_or_more(v_nodes)
    lookup[along] = two_or_more(np.array([float(params["plane_value_um"])]))

    def for_the_lookup(values) -> np.ndarray:
        # [h, v] as an array on the lookup's nodes, in x, y, z order
        for position, points in enumerate((h_nodes, v_nodes)):
            if len(points) == 1:
                values = np.repeat(values, 2, axis=position)
        return np.repeat(np.expand_dims(values, along), 2, axis=along)

    def added(positions, values):
        """What a change of one region adds to the solver's three samples:
        ``values`` on the grid, real or complex. ``None`` for a change that
        is zero everywhere."""
        values = np.reshape(values, (len(h_nodes), len(v_nodes)))
        parts = ((values.real, 1.0), (values.imag, 1.0j)) if np.iscomplexobj(values) else ((values, 1.0),)
        total = None
        for part, factor in parts:
            on_nodes = for_the_lookup(part)
            if not np.any(on_nodes):
                continue
            samples = _sampling_derivative(section.sim, params, section.freq_hz, positions, lookup, on_nodes)
            total = ([factor * s for s in samples] if total is None
                     else [t + factor * s for t, s in zip(total, samples)])
        return total

    # each E component reads the diagonal part along its own axis: across the window's first axis, across
    # its second, along the guide
    component_axes = (across_h, across_v, along)
    pairs = ((across_h, across_v), (across_h, along), (across_v, along))
    plain = len(grid.shape)
    delta = [np.zeros(geom.nh * geom.nv) for _ in range(3)]
    cross = None
    for region, d_eps in changes.items():
        positions = domain.structures_of(region)
        extra = d_eps.ndim - plain
        if extra == 0:
            samples = added(positions, d_eps)
            if samples is not None:
                delta = [d + s for d, s in zip(delta, samples)]
        else:
            for c, index in enumerate(component_axes):
                samples = added(positions, d_eps[..., index] if extra == 1 else d_eps[..., index, index])
                if samples is not None:
                    delta[c] = delta[c] + samples[c]
        if extra == 2:
            if cross is None:
                cross = [np.zeros(geom.nh * geom.nv) for _ in range(3)]
            for p, (i, j) in enumerate(pairs):
                # the sample around a node is the arithmetic mean over its cell, so what the change adds
                # to it is the mean of the off-diagonal part over the region's share of that cell
                samples = added(positions, d_eps[..., i, j])
                if samples is not None:
                    cross[p] = cross[p] + samples[2]
    return tuple(delta), None if cross is None else tuple(cross)


def _on_nodes(component: np.ndarray, spacing, count: int, rule, axis: int) -> np.ndarray:
    """A component that sits half a step along ``axis``, read on the node
    lines of that axis: linear between its two neighbours. Before the first
    node the neighbour is the last sample on a periodic axis, and zero
    otherwise, as the solver takes it."""
    width = np.full(count, 1.0) if spacing is None else np.asarray(spacing, dtype=float)
    before = np.roll(width, 1)
    if rule != "periodic":
        before[0] = width[0]
    shifted = np.roll(component, 1, axis=axis)
    if rule != "periodic":
        index = [slice(None)] * component.ndim
        index[axis] = 0
        shifted[tuple(index)] = 0.0
    shape = [1] * component.ndim
    shape[axis] = count
    low = (width / (before + width)).reshape(shape)
    return low * shifted + (1.0 - low) * component


def _parts(section: _Section, delta: tuple, cross) -> tuple:
    """The first-order shift in four parts: the E component along the
    window's first axis, along its second, along the guide, and the
    off-diagonal part."""
    mode, geom = section.mode, section.geom
    fields = (_flat(mode.ex), _flat(mode.ey), _flat(mode.ez))
    scale = c0 * eps0 * 1e-12 / (4.0 * _modal_power(mode, section.areas_um2))
    parts = [complex(scale * np.sum(np.abs(e) ** 2 * d * area))
             for e, d, area in zip(fields, delta, section.areas_um2)]
    off = 0.0 + 0.0j
    if cross is not None:
        shape = (geom.nh, geom.nv)
        on_nodes = (_on_nodes(fields[0].reshape(shape), geom.h_dq, geom.nh, geom.h_bc, 0).ravel(),
                    _on_nodes(fields[1].reshape(shape), geom.v_dq, geom.nv, geom.v_bc, 1).ravel(),
                    fields[2])
        for (a, b), d in zip(((0, 1), (0, 2), (1, 2)), cross):
            # E* . d_eps . E for a symmetric tensor: twice the real part of the product of the two components
            off += complex(scale * np.sum(2.0 * np.real(np.conj(on_nodes[a]) * on_nodes[b]) * d
                                          * section.areas_um2[2]))
    return (*parts, off)


def _first_order_parts(domain, change: IndexChange, *, wlen_um: float, mode: str | None = None) -> tuple:
    """The four parts of the first-order shift; their sum is
    ``mode_shift(..., method="first_order")``."""
    wlen_um = _checked_arguments(change, wlen_um, "first_order")
    changes, grid = _region_changes(domain, change, wlen_um, "first_order")
    section = _solve_section(domain, mode, wlen_um)
    return _parts(section, *_perturbation(domain, section, changes, grid))


def _solved_shift(section: _Section, delta: tuple) -> complex:
    """Solve the section with ``delta`` added to the solver's samples and
    return the change of the effective index of the same mode: the one whose
    transverse field is closest to the unperturbed mode's. A change that
    leaves no mode close enough is refused: the change is the caller's
    input."""
    modes = _eigen_modes(section.geom, tuple(base + d for base, d in zip(section.vectors, delta)),
                         section.params, section.wlen_um)
    reference = np.concatenate([_flat(section.mode.ex), _flat(section.mode.ey)])

    def likeness(candidate) -> float:
        return abs(np.vdot(reference, np.concatenate([_flat(candidate.ex), _flat(candidate.ey)])))

    best = max(modes, key=likeness, default=None)
    if best is None or likeness(best) < math.sqrt(0.5):
        closest = "it found no mode" if best is None else f"the closest mode's overlap with it is {likeness(best):.2f}"
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            "mode_shift(method='solve'): the changed section has no mode like the unchanged one "
            f"({closest}, under {math.sqrt(0.5):.2f}); the change is too large for the two to be one mode",
            "Give a smaller change, or read this one with mode_shift(..., method='first_order'), which solves "
            "no changed section.")
    return complex(float(best.n_eff) - float(section.mode.n_eff), float(best.k_eff) - float(section.mode.k_eff))


def mode_shift(domain, change: IndexChange, *, wlen_um: float, mode: str | None = None,
               method: str = "first_order") -> complex:
    """The complex change of a mode's effective index under ``change``.

    ``method="first_order"`` integrates the change over the unperturbed mode
    and takes a complex change. ``method="solve"`` solves the perturbed
    section, as a witness; it takes a real change only. The first-order
    reading follows the mode solver's own sampling of the section, so its
    accuracy for a thin layer depends on the cell size and on the
    sub-sampling of the section.

    ``domain`` is the cross-section whose mode is read and ``mode`` a
    label such as ``"TE0"``; without one the section's own mode is used. A
    label means what the port's own mode solve means by it on that section.
    The real part of the result is the change of the phase index; its imaginary
    part is the change of the loss, ``2 k0`` times it being the power
    absorption per metre. Only the change is read: a loss the unchanged media
    already have is not in the result.

    The change may be on any grid: a coupling leaves it on the grid of its
    field, and it is read there, linear between the grid's nodes, at the
    sub-samples of the mode solver that the region owns. Which nodes count
    depends on the kind of field a term came from; the coupling that made
    the term decides it, the term carries it, and nothing is guessed from
    the numbers.

    - A field that is continuous across the faces of a region, the
      temperature of ``thermo_optic``. Every node holds data, inside the
      region and outside it, and the term is read between all its nodes,
      as the mode solver reads a medium that ``ph.mapped_medium`` gives
      on the same nodes.
    - A field that lives in its region only, the carriers of
      ``carrier_plasma``. A term built by hand is of this kind too, and so
      is a copy of a coupling's term that lost its kind (see
      :class:`IndexChange`). The term is read from the region's own nodes:
      those in the region or on a face of it. A node within 1e-5 um of a
      face is on it, at every face alike, and is the own node of both
      regions the face parts. A node farther outside a region is not its
      own and what the term holds there is not read, so a map that is zero
      outside the region it changes, as a carrier map is outside the
      silicon, reads the same as one that continues there, when both hold
      the same values at the nodes on the faces. With a node on every face
      of the region nothing more is needed, and the reading is the mode
      solver's reading of the same map given through
      ``ph.mapped_medium``.

      Where the region reaches past its own nodes, its value at the face is
      continued from its own nodes: on the line through its last two own
      nodes, as far as the next node; when that node is more than three
      times their spacing away, the last value is held. The line stands for
      the field there, so a profile that bends between its last node and
      the face is read off by what the bend is worth. For a smooth profile,
      a carrier patch in a silicon half rib (TE0 at 1.55 um, meshes fitted
      to the faces at 12 to 32 cells per wavelength), that is about 1e-3 of
      the shift on nodes 40 nm apart and 1e-4 on nodes 20 nm apart, and
      1.6e-3 and 2.5e-4 for the same maps slid along their nodes. These are
      the patch's figures, not a bound for other profiles.

      A profile that changes within one node spacing of a face, given with
      no node on that face, reads off by much more, up to tens of percent,
      and nothing is refused. An accumulation layer that falls off as
      ``exp(-depth / 5 nm)`` from a face of that rib, on nodes 5 nm apart,
      reads what ``ph.mapped_medium`` reads, to 5e-5, with its node on
      the face;
      with the map moved 11 pm out of the core, that node is no longer the
      core's own, the line through the two nodes behind it stands for the
      face, and the layer reads 13 % low (12 cells per wavelength). The way
      out is a map with a node on every face of the region it changes.

      Where the region holds a single line of the term's nodes, there is
      no line to continue across it and the term is read level there: a
      map that coarse is not read as ``ph.mapped_medium`` reads it (6 %
      apart for the patch on one line of nodes through the rib's
      thickness, at 12 cells per wavelength). A region that holds no node
      of the term is read from the nodes around it.

    A feature of the field is read as its nodes hold it: a layer thinner
    than an optical cell is read where the nodes put it, and what the nodes
    do not resolve is not recovered. A layer thinner than the spacing of
    the mode solver's sub-samples can fall between them and read nothing.

    The nodes of a grid with cell edges are its cell centres. A change does
    not vary along an axis its grid neither samples nor fixes, and a grid
    that samples the axis of the guide is read at the section's plane. The
    index and the absorption change are read linear between the nodes; the
    permittivity change, which holds their square, is formed on the nodes
    of all the terms together with the mode window's mesh lines between
    them, so a field on a few nodes far apart is squared where it is read
    and not at its nodes alone.

    The grid must cover every region it changes: each sub-sample the region
    owns inside the mode window (the centre and half-widths of the domain's
    mode solve) lies between the grid's outermost nodes, or within its
    outermost cells. A sum of changes is read term by term, each term on
    the grid it was given on and by its own kind, and is refused when one
    of its terms does not cover its region there. A copy of a sum, and a
    change built again from the sum's grid and terms, read as the sum
    does.

    A permittivity change may be a scalar, a diagonal or a symmetric tensor
    in the x, y, z axes. The off-diagonal parts of a tensor are summed on the
    node points, with the in-plane E components averaged onto them; the
    solver takes a diagonal permittivity, so ``method="solve"`` refuses them.

    Refused before any solve: a wavelength outside the change's band; a
    change that is not real with ``method="solve"``; a tensor that is not
    symmetric; an index term on a region with a diagonal medium; a change on
    a region that holds an extra structure of the cross-section, which the
    simulation and so the mode solver do not hold; a change whose grid does
    not fit the section (``multiphysics-grid-mismatch``: it is given on
    another plane, it varies along the guide and does not reach the
    section's plane, or it does not cover a region it changes; the message
    says which, with the region and the two extents); a section cut by a
    symmetry plane of the simulation. Refused by ``method="solve"`` after
    its solve: a change so large that the changed section holds no mode
    like the unchanged one (``multiphysics-unsupported-input``)."""
    wlen_um = _checked_arguments(change, wlen_um, method)
    changes, grid = _region_changes(domain, change, wlen_um, method)
    section = _solve_section(domain, mode, wlen_um)
    delta, cross = _perturbation(domain, section, changes, grid)
    if method == "solve":
        return _solved_shift(section, delta)
    return sum(_parts(section, delta, cross), 0.0 + 0.0j)
