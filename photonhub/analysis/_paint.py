"""Which structure owns each point of a plane.

The geometry paint the mode solvers use, for any ordered list of structures:
the last structure that contains a point wins, as on the engine's mesh. It
paints structure indices, not permittivity values, so a caller samples the
geometry once and maps material values afterwards.
"""
from __future__ import annotations

import numpy as np

from ..viz import _geometry as _geom
from ..viz import eps as _veps

__all__ = ["paint_structure_indices"]

_AXES = "xyz"


def paint_structure_indices(structures, axis: str, plane_value_um: float,
                            h_centers: np.ndarray, v_centers: np.ndarray, *,
                            in_plane: tuple[str, str]) -> np.ndarray:
    """Last-structure-wins GEOMETRY paint on an arbitrary ``(v, h)`` center grid
    of the plane ``axis = plane_value_um``: ``idx[iv, ih]`` with ``-1`` =
    background and ``i`` = ``structures[i]``.

    ``in_plane`` names the axis of ``h_centers`` and the axis of
    ``v_centers``, in that order. All coordinates are in the frame the
    structures are stored in. Painting indices (not eps values) lets a
    per-frequency consumer sample the geometry on the mesh ONCE and re-map
    material values per frequency (dispersive media,
    :meth:`Medium.permittivity_at_hz`)."""
    a = _geom.axis_index(axis)
    h_letter, v_letter = in_plane
    h_idx, v_idx = _AXES.index(h_letter), _AXES.index(v_letter)
    HH, VV = np.meshgrid(h_centers, v_centers)  # (n_v, n_h)
    idx = np.full(HH.shape, -1, dtype=np.int32)
    for si, s in enumerate(structures):
        g = s.geometry
        gt = getattr(g, "type", None)
        if gt == "box":
            c, sz = g.center_um, g.size_um
            if abs(plane_value_um - c[a]) > sz[a] / 2.0:
                continue
            inside = ((np.abs(HH - c[h_idx]) <= sz[h_idx] / 2.0)
                      & (np.abs(VV - c[v_idx]) <= sz[v_idx] / 2.0))
            idx[inside] = si
        elif gt == "polyslab":
            inside = _veps._polyslab_inside(g, axis, plane_value_um, HH, VV, h_idx, v_idx)
            if inside is not None:
                idx[inside] = si
        elif gt == "cylinder":
            inside = _veps._cylinder_inside(g, axis, plane_value_um, HH, VV, h_idx, v_idx)
            if inside is not None:
                idx[inside] = si
        elif gt == "sphere":
            c, r = g.center_um, g.radius_um
            d_axis = plane_value_um - c[a]
            if abs(d_axis) >= r:
                continue
            inside = ((HH - c[h_idx]) ** 2 + (VV - c[v_idx]) ** 2 + d_axis ** 2) <= r * r
            idx[inside] = si
    return idx
