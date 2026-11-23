"""A change of the optical index, per region, on the grid of the field it
came from.

A coupling returns an :class:`IndexChange` and a consumer reads it. A term is
``(region, kind, values)``, the values on the nodes of the change's grid: the
samples of the field a coupling was given, where the coupling applied its
model. A consumer reads a region's change between those nodes: between all
of them when the field is continuous across the faces of a region, from the
region's own nodes when the field lives in its region only (see
:class:`IndexChange`). The kinds:
``"dn"``, a real index change;
``"dalpha_per_m"``, a change of the power absorption coefficient in 1/m;
``"deps"``, a permittivity change given directly, scalar, diagonal or a full
tensor. The consumer forms the permittivity change at its own wavelength,
because an index change needs the base permittivity there. Changes add; the
square is taken once, over the sum.

Time convention ``exp(-i omega t)``: a positive imaginary part of a
permittivity absorbs.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from ._errors import MultiphysicsError
from .fields import Provenance, SampleGrid, _interpolate_along

__all__ = ["IndexChange"]

_AXES = ("x", "y", "z")
_KINDS = ("dn", "dalpha_per_m", "deps")
# the kinds that are real by definition: an index change and an absorption change
_REAL_KINDS = ("dn", "dalpha_per_m")
# Two nodes of two grids this close are one node of their sum's grid, and two
# planes this close are one plane: round-off, as in SampleGrid.same_as.
_ROUND_OFF_UM = 1e-9


class _TermValues(np.ndarray):
    """The values of one term as an :class:`IndexChange` holds them: a
    read-only array, with what the term's maker recorded of it and the
    numbers do not say.

    ``_continuous`` is the kind of field the term came from. ``True``: a
    field that is continuous across the faces of a region, a temperature,
    say; every node holds data and a consumer reads the term between all of
    them. ``False``: a field that lives in its region only, free carriers in
    a semiconductor, say; what the nodes outside the region hold is not
    data, and a consumer reads the term from the region's own nodes. A
    coupling says which (:func:`_across_faces`); a term built by hand is of
    the second kind.

    ``_given`` is ``None``, or for a term of a sum of changes on two grids
    ``(grid, values, summed_on)``: the grid and the values the term was
    given on, and the sum's grid, on which the array itself is the term read
    between its own nodes.

    The record stays with the array through ``copy.copy``,
    ``copy.deepcopy`` and a pickle, and an :class:`IndexChange` built from
    the array keeps it. Other copies lose it: ``ndarray.copy`` and a slice
    give an array of this type with the class's defaults (the second kind,
    no ``_given``), and arithmetic, ``np.asarray`` and ``np.array`` give a
    plain array. A term made of either is read as a term built by hand,
    from the region's own nodes. For a temperature on coarse nodes that is
    far off: a hot spot over a silicon strip, read so on nodes 200 nm
    apart, shifted its TE0 mode at 1.55 um 11.9 % less than read between
    all its nodes, about 12 %."""

    _continuous = False
    _given = None

    def __array_wrap__(self, array, context=None, return_scalar=False):
        # what is computed from a term's values is a plain array: the record is of these values only
        array = np.asarray(array)
        return array[()] if return_scalar else array

    def __copy__(self):
        return _held(np.array(self), self._continuous, self._given)

    def __deepcopy__(self, memo):
        return _held(np.array(self), self._continuous, copy.deepcopy(self._given, memo))

    def __reduce__(self):
        rebuild, arguments, state = super().__reduce__()
        return rebuild, arguments, (state, self._continuous, self._given)

    def __setstate__(self, state):
        array_state, self._continuous, self._given = state
        super().__setstate__(array_state)
        self.setflags(write=False)


def _held(array: np.ndarray, continuous: bool, given) -> _TermValues:
    """``array`` as the read-only values of a term, with its record."""
    array.setflags(write=False)
    held = array.view(_TermValues)
    held._continuous, held._given = bool(continuous), given
    return held


def _across_faces(values) -> np.ndarray:
    """``values`` as the values of a term whose field is continuous across
    the faces of a region: every node holds data, inside the region and
    outside it. For a coupling to say so of its result; nothing is guessed
    from the numbers."""
    return _held(np.array(values), True, None)


def _term_values(kind: str, values, shape: tuple, where: str) -> np.ndarray:
    """``values`` of one term as a finite, read-only array of the shape its
    kind takes on a grid of ``shape``, with the record the values came with
    (:class:`_TermValues`)."""
    record = (values._continuous, values._given) if isinstance(values, _TermValues) else (False, None)
    try:
        given = np.asarray(values)
        array = np.array(given, dtype=np.complex128 if np.iscomplexobj(given) else np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: the values must be an array of numbers") from None
    if kind == "deps":
        allowed = (shape, shape + (3,), shape + (3, 3))
        expected = f"{shape} for a scalar, {shape + (3,)} for a diagonal or {shape + (3, 3)} for a full tensor"
    else:
        allowed = (shape,)
        expected = f"{shape}, the shape of the grid"
    if array.shape not in allowed:
        raise ValueError(f"{where}: the values have shape {array.shape}; a {kind!r} term has shape {expected}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{where}: the values must be finite")
    if kind in _REAL_KINDS and np.iscomplexobj(array):
        if np.any(array.imag):
            raise ValueError(f"{where}: a {kind!r} term is real; give absorption as a 'dalpha_per_m' term "
                             "and a complex permittivity change as a 'deps' term")
        array = np.array(array.real)
    return _held(array, *record)


def _grid_of_both(first: SampleGrid, second: SampleGrid) -> SampleGrid:
    """The grid that holds the nodes of two grids: every axis either samples,
    with the nodes of both along it, in order, and the positions either
    fixes. It has no cell edges. Two grids that cannot be one are refused: an
    axis both fix at two positions, or one that one grid samples and the
    other fixes."""
    def refuse(why: str):
        return MultiphysicsError(
            "multiphysics-grid-mismatch",
            f"the two index changes are on grids that have no common grid: {first._describe()} and "
            f"{second._describe()}; {why}",
            "Add changes whose fields lie on one plane: a grid that neither samples nor fixes an axis "
            "does not vary along it.")

    fixed = dict(first.fixed_um)
    for axis, position in second.fixed_um.items():
        if axis in fixed and abs(fixed[axis] - position) > _ROUND_OFF_UM:
            raise refuse(f"one is given at {axis} = {fixed[axis]:.6g} um and the other at {axis} = "
                         f"{position:.6g} um")
        fixed.setdefault(axis, position)
    axes = tuple(axis for axis in _AXES if axis in first.axes or axis in second.axes)
    coords = []
    for axis in axes:
        if axis in fixed:
            raise refuse(f"one varies along {axis} and the other is given at {axis} = {fixed[axis]:.6g} um")
        nodes = np.unique(np.concatenate([grid.coords_um[grid.axes.index(axis)]
                                          for grid in (first, second) if axis in grid.axes]))
        coords.append(nodes[np.concatenate(([True], np.diff(nodes) > _ROUND_OFF_UM))])
    return SampleGrid(axes, tuple(coords), fixed)


def _on_grid(values: np.ndarray, source: SampleGrid, target: SampleGrid) -> np.ndarray:
    """The values of one term on ``source``, read on ``target``, a grid that
    holds the nodes of ``source``: multilinear between the nodes, which
    changes nothing between them, and the outermost value beyond. An axis
    ``source`` lacks does not vary."""
    for position, (axis, nodes) in enumerate(zip(target.axes, target.coords_um)):
        if axis in source.axes:
            values = _interpolate_along(values, position, source.coords_um[source.axes.index(axis)], nodes)
        else:
            values = np.repeat(np.expand_dims(values, position), len(nodes), axis=position)
    return values


def _band(value) -> tuple[float, float] | None:
    """``wlen_range_um`` as ``(low, high)`` floats, or ``None``."""
    if value is None:
        return None
    problem = "IndexChange.wlen_range_um must be None or two wavelengths in microns, (low, high), 0 < low <= high"
    try:
        low, high = (float(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{problem}; got {value!r}") from None
    if not (math.isfinite(low) and math.isfinite(high) and 0.0 < low <= high):
        raise ValueError(f"{problem}; got {value!r}")
    return (low, high)


def _model_of(provenance: Provenance | None) -> str | None:
    """The carrier model a coupling recorded in ``provenance``, if any."""
    model = provenance.settings.get("model") if provenance is not None else None
    return model if isinstance(model, str) else None


def _band_owner(change: IndexChange) -> str:
    model = _model_of(change.provenance)
    return f"the carrier model {model!r}" if model else "an index change"


@dataclass(frozen=True, eq=False)
class IndexChange:
    """Index and absorption changes per region on ``grid``.
    ``wlen_range_um`` is the band the change is valid in, when a fit limits
    it.

    ``grid`` is the grid of the field the change came from: a coupling
    applies its model at the field's own samples and resamples nothing. A
    change built by hand is on the grid it is given. The values belong to
    the grid's nodes (the cell centres of a grid with cell edges), and a
    consumer reads a region's change between them. The grid need not be a
    domain's own: ``mode_shift`` takes a change on any grid that covers the
    regions it changes. For the sum of two changes on two grids, ``grid``
    holds the nodes of both, and each term keeps the grid it was given on
    (see ``+``).

    A term is of one of two kinds, by the field it came from. The coupling
    that made it decides which, the term carries it inside its values, and
    nothing is guessed from the numbers. A field that is continuous across
    the faces of a region, a temperature, say: every node holds data, and a
    consumer reads the term between all its nodes. A field that lives in its
    region only, free carriers in a semiconductor, say: what the nodes
    outside the region hold is not data, and a consumer reads the term from
    the region's own nodes, continued from them to the region's faces.
    ``thermo_optic`` makes terms of the first kind and ``carrier_plasma`` of
    the second. A term built by hand is of the second kind, and so is one
    whose values were computed from another term's.

    The kind travels with the array a coupling returns, not with the
    numbers. ``copy.copy``, ``copy.deepcopy`` and a pickle of that array
    keep it, and so does a change built from the array itself. An array
    made from it otherwise does not keep it: ``ndarray.copy``, a slice,
    arithmetic and ``np.asarray``. A term made of such an array is read as
    the second kind, from the region's own nodes, and for a temperature on
    coarse nodes that is far off: a hot spot over a silicon strip read so
    on nodes 200 nm apart shifted the strip's TE0 mode at 1.55 um 11.9 %
    less than read between all its nodes, about 12 %. Hand ``mode_shift``
    the coupling's own terms, or copy them with ``copy.copy``.

    ``terms`` holds ``(region, kind, values)`` entries. ``"dn"`` and
    ``"dalpha_per_m"`` values have the grid's shape; ``"deps"`` values have
    the grid's shape, or three more components for a diagonal (xx, yy, zz) or
    three by three for a full tensor, in the x, y, z axes. Values are copied
    and stored read-only, and must be finite. ``==`` is identity, as for any
    object that holds arrays."""

    grid: SampleGrid
    terms: tuple[tuple[str, str, np.ndarray], ...]
    wlen_range_um: tuple[float, float] | None = None
    provenance: Provenance | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.grid, SampleGrid):
            raise TypeError("IndexChange.grid must be a SampleGrid")
        shape = self.grid.shape
        terms = []
        for position, term in enumerate(self.terms):
            where = f"IndexChange.terms[{position}]"
            try:
                region, kind, values = term
            except (TypeError, ValueError):
                raise ValueError(f"{where} must hold three items: (region, kind, values)") from None
            if not isinstance(region, str) or not region:
                raise ValueError(f"{where}: the region must be a non-empty name, got {region!r}")
            if kind not in _KINDS:
                raise ValueError(f"{where}: unknown kind {kind!r}; the kinds are {list(_KINDS)}")
            held = _term_values(kind, values, shape, f"{where} ({region!r}, {kind!r})")
            if held._given is not None and not self.grid.same_as(held._given[2]):
                raise ValueError(
                    f"{where} ({region!r}, {kind!r}): the values are a term of a sum of changes on two grids, "
                    f"read on the sum's grid {held._given[2]._describe()}, and they keep the grid the term "
                    f"was given on, {held._given[0]._describe()}; they cannot be put on another grid, "
                    f"{self.grid._describe()}. Give the sum's own grid, or add the changes again.")
            terms.append((region, kind, held))
        if self.provenance is not None and not isinstance(self.provenance, Provenance):
            raise TypeError("IndexChange.provenance must be a Provenance or None")
        object.__setattr__(self, "terms", tuple(terms))
        object.__setattr__(self, "wlen_range_um", _band(self.wlen_range_um))

    def __add__(self, other: IndexChange) -> IndexChange:
        """The two changes together: the terms of both. The band is the
        overlap of the two bands. The sum carries a provenance only when both
        operands carry the same one.

        Two changes on one grid keep that grid and their values. Two changes
        on two grids, a thermal and a carrier change from two fields, say,
        add on the grid that holds the nodes of both: every axis either grid
        samples, with the nodes of both along it, and no cell edges. That
        grid is the sum's ``grid``, and the values of a term in ``terms``
        are the term read there between all its own nodes, which changes
        nothing of it between them: the nodes of its own grid are nodes of
        the sum's. Beyond its own grid a term holds its outermost value,
        and an axis its grid lacks it does not vary along. So the sum's
        ``grid`` is wider than either operand's where the other reaches
        farther, and ``delta_eps`` takes the square over the sum at the
        nodes of the sum's grid.

        Each term also keeps, inside its values, the grid and the values it
        was given on, and the kind of its field. A consumer reads a term
        from those: ``mode_shift`` reads every term of a sum on the term's
        own grid, by the term's own kind, and refuses the sum when one of
        its terms did not cover its region there. A copy, a deep copy, a
        pickle, ``dataclasses.replace`` and a change built again from the
        sum's ``grid`` and ``terms`` (all of them or some) keep that, so
        each reads the number the sum reads or is refused as the sum is.
        Values computed from a term's values are a new term built by hand,
        on the grid they are given with.

        Refused: two grids that one grid cannot hold, an axis both fix at
        two positions or one that one samples and the other fixes."""
        if not isinstance(other, IndexChange):
            return NotImplemented
        if self.grid.same_as(other.grid):
            grid, terms = self.grid, self.terms + other.terms
        else:
            grid = _grid_of_both(self.grid, other.grid)
            terms = []
            for change in (self, other):
                for region, kind, values in change.terms:
                    # the grid and the values the term was given on, also when it is a term of a sum already
                    given_on, given = (values._given[:2] if values._given is not None
                                       else (change.grid, np.asarray(values)))
                    terms.append((region, kind, _held(_on_grid(given, given_on, grid), values._continuous,
                                                      (given_on, given, grid))))
            terms = tuple(terms)
        band = self.wlen_range_um
        if band is None:
            band = other.wlen_range_um
        elif other.wlen_range_um is not None:
            low, high = max(band[0], other.wlen_range_um[0]), min(band[1], other.wlen_range_um[1])
            if low > high:
                raise MultiphysicsError(
                    "multiphysics-carrier-model-band",
                    f"the two index changes share no wavelength: {_band_owner(self)} is valid from "
                    f"{band[0]:g} to {band[1]:g} um and {_band_owner(other)} from "
                    f"{other.wlen_range_um[0]:g} to {other.wlen_range_um[1]:g} um",
                    "Add changes whose bands overlap: use models fitted at one wavelength.")
            band = (low, high)
        shared = self.provenance if self.provenance is not None and self.provenance == other.provenance else None
        return IndexChange(grid, terms, band, shared)

    def _term_grids(self) -> tuple[SampleGrid, ...]:
        """The grid each term was given on, one per term: this change's own
        grid, or for a term of a sum on two grids the grid of the change it
        came from, which the term's values keep."""
        return tuple(self.grid if values._given is None else values._given[0]
                     for _region, _kind, values in self.terms)

    def _given_terms(self) -> tuple:
        """Every term as it was given: ``((region, kind, values, grid,
        continuous), ...)``, the values on ``grid``, the grid the term was
        given on, and ``continuous`` the kind of its field
        (:class:`_TermValues`). What a consumer reads."""
        return tuple((region, kind, np.asarray(values) if values._given is None else values._given[1],
                      self.grid if values._given is None else values._given[0], values._continuous)
                     for region, kind, values in self.terms)

    @property
    def regions(self) -> tuple[str, ...]:
        """The regions the change touches, in order of first appearance."""
        return tuple(dict.fromkeys(region for region, _kind, _values in self.terms))

    @property
    def is_real(self) -> bool:
        """True when the change carries no absorption and no imaginary
        permittivity."""
        for _region, kind, values in self.terms:
            if kind == "dalpha_per_m" and np.any(values):
                return False
            if kind == "deps" and np.iscomplexobj(values) and np.any(values.imag):
                return False
        return True

    def _check_band(self, wlen_um: float) -> None:
        """Refuse a wavelength outside the band the change is valid in."""
        band = self.wlen_range_um
        if band is None or band[0] <= wlen_um <= band[1]:
            return
        raise MultiphysicsError(
            "multiphysics-carrier-model-band",
            f"{_band_owner(self)} is valid from {band[0]:g} to {band[1]:g} um; the wavelength "
            f"{wlen_um:g} um lies outside that band")

    def delta_eps(self, region: str, eps_base: complex, wlen_um: float) -> np.ndarray:
        """The permittivity change of ``region`` at ``wlen_um``, on a base
        permittivity ``eps_base``.

        With ``n = sqrt(eps_base)``, ``d_n`` the sum of the region's index
        terms and ``d_kappa`` the sum of its absorption terms over ``2 k0``,
        it is ``(n + d_n + 1j * d_kappa)**2 - n**2`` plus the region's
        permittivity terms, with nothing dropped. The result has the grid's
        shape; with a diagonal or a full tensor term it has three or three by
        three more components, and the scalar part sits on the diagonal. It
        is a real array when no imaginary part arises and a complex one
        otherwise. A region the change does not touch gives zeros. A
        wavelength outside ``wlen_range_um`` is refused."""
        wlen_um = float(wlen_um)
        if not (math.isfinite(wlen_um) and wlen_um > 0.0):
            raise ValueError(f"wlen_um must be a positive, finite wavelength in microns, got {wlen_um}")
        self._check_band(wlen_um)
        base = complex(eps_base)
        if not (math.isfinite(base.real) and math.isfinite(base.imag)):
            raise ValueError(f"eps_base must be finite, got {eps_base!r}")
        shape = self.grid.shape
        d_n = np.zeros(shape)
        d_alpha = np.zeros(shape)
        direct = np.zeros(shape, dtype=np.complex128)
        diagonal = tensor = None
        for name, kind, values in self.terms:
            if name != region:
                continue
            if kind == "dn":
                d_n = d_n + values
            elif kind == "dalpha_per_m":
                d_alpha = d_alpha + values
            elif values.ndim == len(shape):
                direct = direct + values
            elif values.ndim == len(shape) + 1:
                diagonal = values if diagonal is None else diagonal + values
            else:
                tensor = values if tensor is None else tensor + values
        n = np.sqrt(base)
        k0_per_m = 2.0 * math.pi / (wlen_um * 1e-6)
        # (n + d)**2 - n**2 written as d * (2 n + d): the same number, without
        # the cancellation of two squares that differ in their last digits
        d = d_n + 1j * (d_alpha / (2.0 * k0_per_m))
        change = d * (2.0 * n + d) + direct
        if tensor is not None:
            change = change[..., None, None] * np.eye(3) + tensor
            if diagonal is not None:
                for i in range(3):
                    change[..., i, i] += diagonal[..., i]
        elif diagonal is not None:
            change = change[..., None] + diagonal
        if not np.any(change.imag):
            change = np.array(change.real)
        return change
