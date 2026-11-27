"""Import source, launch a user-supplied field profile as a Huygens source plane.

Any transverse field map, from another solver, an analytic model, a
measurement, or a previous run, becomes an excitation by
resampling it onto the simulation's Yee injection plane and stamping the
per-cell source plane
(:func:`~photonhub.analysis.eq_current_source.equivalence_current_source`,
``J = n̂ × H``, ``M = -n̂ × E``), the same machinery behind
:func:`~photonhub.analysis.mode_devices.mode_launch` and
:func:`~photonhub.analysis.gaussian_beam.gaussian_beam_source`.

Two layers, mirroring the Gaussian-beam plugin:

* :func:`import_field`, resample the user arrays onto the plane's true Yee
  sample locations and package them as a ``yee_staggered``
  :class:`~photonhub.analysis.vector_modes.VectorMode` (also usable as a
  monitor/overlap reference);
* :func:`import_source`, that plus the source plane, returning the ``PointDipole``
  list for ``Simulation.sources``.

Field conventions
=================
Arrays are indexed ``[iv, ih]`` over the plane's natural in-plane axes
``(h, v)`` (x-cut -> (y, z), y-cut -> (x, z), z-cut -> (x, y)), on the
caller's own rectilinear grid ``coords_h_um`` x ``coords_v_um`` measured
RELATIVE to ``center_um`` (so a profile exported centred on 0 drops in
unchanged). Values are complex phasors in the engine's ``e^{-i w t}``
convention, the one monitor data is recorded in (a field tilted toward +h
carries ``e^{+i k_h h}``); points outside the supplied grid are taken as 0.
:func:`import_field` returns the mode in that same convention, so it is
directly an overlap or mode-monitor reference; :func:`import_source`
conjugates it for the source plane, which stamps ``e^{+i w t}``
phasors.

All four arrays are the field's own components along the two in-plane axes,
the same on every cut: on a y-normal cut ``e_h``, ``e_v``, ``h_h``, ``h_v``
are ``Ex``, ``Ez``, ``Hx``, ``Hz``, as a monitor on that plane records them.
They describe the wave travelling toward ``+axis``. ``direction`` is applied
by the source plane, which for ``"-"`` reverses its electric currents and
keeps its magnetic ones: it launches the mirror image of that wave toward
``-axis`` with ``E`` and ``H`` of the opposite sign, a shift of half a cycle
that leaves the power as it is. To launch a wave that already travels toward
``-axis``, pass its ``E`` with the sign reversed, its own ``H`` and
``direction="-"``: the pair is then minus its mirror image toward ``+axis``,
and the launch is the wave itself, in phase. Its own ``E`` with its ``H``
reversed gives the same power half a cycle shifted, which matters only for
phases, such as a launch coherent with another source or an S-parameter
phase, and is unchanged from 0.1.8 (where a y-normal plane gave it from the
wave's own ``E`` and ``H``). Passed with its own
``E`` and ``H``, such a pair warns: ``"-"`` would send it toward ``+axis``,
and ``"+"`` toward ``-axis`` with too much power and part of it the other
way.

``H`` is optional: when only ``e_h``/``e_v`` are given, the paired magnetic
field is filled in the forward quasi-plane-wave limit, ``H = (n / eta0)
a x E`` with ``a`` the unit vector along ``+axis``: exact for a
normal-incidence plane wave, the scalar limit otherwise (same approximation
the scalar mode stack uses). Supply all four components for
tilted/structured fields where the true E/H relation matters.

**The mode frame.** The returned :class:`VectorMode` holds ``hx``/``hy`` in
the frame every mode in this package uses, the one in which the wave
travelling toward ``+axis`` carries ``Re(ex hy* - ey hx*) > 0``. On x- and
z-normal cuts the in-plane pair ``(h, v)`` is right-handed about ``+axis``
and those are the field's own ``(h_h, h_v)``. On a y-normal cut ``(x, z)``
is left-handed about ``+y`` (``x cross z = -y``): a plane wave travelling
toward ``+y`` with ``E`` along x has ``Hz = -n Ex / eta0`` in a medium of
index ``n``, and the mode holds
``(hx, hy) = (-h_h, -h_v)``. The conversion is made here, so the caller
never applies it; the automatic fill above is written in the mode frame,
``(hx, hy) = (n / eta0) (-e_v, +e_h)`` on every cut.

The transverse-E pair is jointly L2-normalized (all components scaled
together, keeping E/H a consistent Huygens pair); absolute launch strength is
set by ``power_watts`` at :func:`import_source` (``None`` keeps the imported
units).

What's not handled
==================
* **Broadband profile mode mappings**, one profile, phased at the pulse centre. For
  a per-frequency profile mode mapping call ``equivalence_current_source`` directly
  with ``modes_by_freq={freq: conjugate_fields(import_field(...))}``
  (``from photonhub.analysis.gaussian_beam import conjugate_fields``: the source plane stamps ``e^{+i w t}`` phasors).
* **Recorded-monitor import**, a ``field_dft`` plane stores its four
  tangential components on ONE base-index coordinate set while each
  component physically sits half a cell off it, and its ``H`` half a cell
  past ``E`` along the normal; feeding those arrays here treats them as
  co-located. Read the plane through
  :func:`~photonhub.analysis.colocated.colocated_fields` first, recorded one
  cell thick along its normal, so that ``E`` and ``H`` share points, and
  transpose its ``(h, v)`` planes to ``[iv, ih]``. A
  stagger-exact ``from_monitor`` importer is a follow-up.
"""

from __future__ import annotations

import math
import warnings
from typing import List, Optional, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..components.sources import PointDipole
from ..viz import _geometry as _geom
from .eq_current_source import _in_plane_hand
from .gaussian_beam import (_default_center, _modeled_watts, _plane_grids,
                            _resolve_index, _resolve_wavelength, conjugate_fields)
from .mode_overlap import ETA0
from .vector_modes import VectorMode
from .yee_mode import _window_center_offset
from .._compat import caller_stacklevel, legacy_keywords

__all__ = ["import_field", "import_source"]

_AXES = ("x", "y", "z")

# A supplied E and H warn as a backward pair when their net power along +axis
# is below -_BACKWARD_PAIR_TOL times the most the same samples could carry,
# sum |ex hy| + |ey hx|. That ratio is +1 for a wave travelling toward +axis
# whose E and H are in phase (0.94 to 0.995 in size on a plane recorded by a
# monitor, whose H sits half a cell past E), -1 toward -axis, and 0 for a
# standing or evanescent field, whose E and H are in quadrature. A recorded
# standing wave stays in quadrature: the DFT samples H at its true half-step
# times, so the time stagger adds no phase. In quadrature each term is zero
# to the round-off of its own product, about 1e-16 of it in double precision
# and about 1e-7 for single-precision data, as the solver's fields are. So
# 1e-3 sits four orders above the noisiest of them and three below a
# travelling wave. A field closer to standing than that has no direction to
# report.
_BACKWARD_PAIR_TOL = 1e-3


def _as_field(name: str, arr, nv: int, nh: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.complex128)
    if a.shape != (nv, nh):
        raise ValueError(
            f"{name} has shape {a.shape}, expected (len(coords_v_um), "
            f"len(coords_h_um)) = ({nv}, {nh}) — arrays are indexed [iv, ih]")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a


def _as_coords(name: str, arr) -> np.ndarray:
    c = np.asarray(arr, dtype=np.float64)
    if c.ndim != 1 or c.size < 2:
        raise ValueError(f"{name} must be a 1-D coordinate array with >= 2 "
                         f"entries, got shape {c.shape}")
    if not np.all(np.diff(c) > 0):
        raise ValueError(f"{name} must be strictly ascending")
    return c


def _interp(coords_v, coords_h, field):
    """Bilinear complex interpolation, 0 outside the supplied grid."""
    re = RegularGridInterpolator((coords_v, coords_h), field.real,
                                 bounds_error=False, fill_value=0.0)
    im = RegularGridInterpolator((coords_v, coords_h), field.imag,
                                 bounds_error=False, fill_value=0.0)

    def at(H, V):
        pts = np.stack([V.ravel(), H.ravel()], axis=-1)
        return (re(pts) + 1j * im(pts)).reshape(H.shape)

    return at


def _warn_backward_pair(axis: str, ex, ey, hx, hy) -> None:
    """Warn when a supplied E and H, held in the mode frame, carry their net
    power toward ``-axis`` (``_BACKWARD_PAIR_TOL``). ``ex`` shares its sample
    points with ``hy`` and ``ey`` with ``hx``. It changes nothing it is given."""
    net = float(np.sum(np.real(ex * np.conj(hy) - ey * np.conj(hx))))
    most = float(np.sum(np.abs(ex * hy) + np.abs(ey * hx)))
    if not net < -_BACKWARD_PAIR_TOL * most:
        return
    message = (
        f"The supplied E and H (h_h, h_v) describe a wave travelling toward "
        f"-{axis}: their power through the plane runs toward -{axis}. "
        f"import_field and import_source take the H of the wave travelling "
        f"toward +{axis}, and import_source uses direction to choose the side "
        f"the wave leaves on. To launch a wave that travels toward -{axis}, "
        f"pass its E with the sign reversed, its own H and direction=\"-\": "
        f"that launches it in phase (reversing its H instead gives the same "
        f"power half a cycle shifted).")
    if axis == "y":
        message += (
            " If you negated H by hand on a y-normal plane to launch toward +y "
            "on 0.1.8, remove the negation: pass the field's own Hx and Hz.")
    warnings.warn(message, UserWarning, stacklevel=caller_stacklevel())


def _clip_window(sim, axis, h_c, v_c, half_w, half_v):
    h_letter, v_letter = _geom.in_plane_axes(axis)
    size = sim.size_um

    def clip(half, c, letter):
        L = float(size[_AXES.index(letter)])
        return min(float(half), max(c, L - c))

    half_w = clip(half_w, h_c, h_letter)
    half_v = clip(half_v, v_c, v_letter)
    if not (half_w > 0.0 and half_v > 0.0):
        raise ValueError("the import window half-extents must be > 0")
    return half_w, half_v


@legacy_keywords(wavelength_um="wlen_um")
def import_field(
    sim,
    *,
    axis: str,
    e_h,
    e_v,
    coords_h_um,
    coords_v_um,
    h_h=None,
    h_v=None,
    wlen_um: Optional[float] = None,
    freq_hz: Optional[float] = None,
    source_time=None,
    n: Optional[float] = None,
    n_eff: Optional[float] = None,
    center_um: Optional[Tuple[float, float]] = None,
    half_w_um: Optional[float] = None,
    half_v_um: Optional[float] = None,
) -> VectorMode:
    """Resample a user field map onto the ``axis``-normal Yee plane.

    Parameters
    ----------
    sim:
        The simulation whose grid, size and symmetry the profile is sampled on
        (a placeholder geometry-only simulation with the same grid is fine).
    axis:
        The injection plane's normal, ``"x"``/``"y"``/``"z"``.
    e_h, e_v:
        Complex transverse E components along the plane's (h, v) in-plane
        axes, shape ``(len(coords_v_um), len(coords_h_um))``.
    coords_h_um, coords_v_um:
        Strictly-ascending sample coordinates of the arrays, RELATIVE to
        ``center_um``.
    h_h, h_v:
        Optional transverse H (same shape/grid). On every cut they are the H
        of the wave travelling toward ``+axis``, as its own components along
        the same two in-plane axes, and :func:`import_source`'s
        ``direction`` chooses the side the wave leaves on. On a y-normal cut
        they are ``Hx`` and ``Hz``: a wave travelling toward ``+y`` with
        ``E`` along x has ``Hz = -n Ex / eta0`` (``n`` the medium's index,
        ``eta0`` the impedance of free space). For a wave that travels toward
        ``-axis``, pass its E with the sign reversed and its own H, then
        ``direction="-"`` in :func:`import_source` launches it in phase; a
        pair whose own power runs toward ``-axis`` warns. A plane recorded
        by a monitor goes in through
        :func:`~photonhub.analysis.colocated.colocated_fields`, recorded one
        cell thick along its normal, so that E and H share points; its
        planes run ``(h, v)``, so transpose them to ``[iv, ih]``. Give both
        or neither; omitted -> forward quasi-plane-wave fill (module
        docstring).
    wlen_um, freq_hz, source_time:
        The frequency the profile is phased at (at most one of the first
        two; else ``source_time.freq0_hz``).
    n:
        Index of the launch medium. Default
        ``sqrt(sim.background.permittivity)``.
    n_eff:
        Effective longitudinal phase index used by the source plane's half-cell
        straddle (a beam tilted by theta has ``n cos(theta)``). Default: ``n``.
    center_um:
        Transverse placement of the profile origin as ``(h, v)``; default the
        domain centre (0 on a folded axis).
    half_w_um, half_v_um:
        Half-extents of the sampled window; default the data's own extent,
        clipped to the domain.

    Returns
    -------
    VectorMode
        In the recorded ``e^{-i w t}`` convention of the input arrays.
        ``yee_staggered``, six components on the window (``e_a = h_a = 0``),
        transverse-E jointly L2-normalized, ready for
        :func:`~photonhub.analysis.mode_devices.mode_monitor` or overlaps.
        ``ex``/``ey`` are ``e_h``/``e_v``; ``hx``/``hy`` are in the mode
        frame, the one in which the wave travelling toward ``+axis`` carries
        ``Re(ex hy* - ey hx*) > 0``: ``h_h``/``h_v`` on an x- or z-normal
        cut, their negatives on a y-normal one, whose in-plane pair (x, z)
        is left-handed about ``+y``. As a mode-monitor or overlap reference
        on a y-normal plane, pass ``thickness_axis="z"`` with it.
        To hand it to
        :func:`~photonhub.analysis.eq_current_source.equivalence_current_source`
        directly, pass ``conjugate_fields`` of it
        (``from photonhub.analysis.gaussian_beam import conjugate_fields``; :func:`import_source` does).
    """
    if axis not in _AXES:
        raise ValueError(f"axis must be one of x/y/z, got {axis!r}")
    if (h_h is None) != (h_v is None):
        raise ValueError("give both h_h and h_v, or neither")
    dl = getattr(sim.grid, "dl_um", None)
    if not dl:
        raise ValueError("import_field needs the grid's base dl_um")
    dl = float(dl)

    ch = _as_coords("coords_h_um", coords_h_um)
    cv = _as_coords("coords_v_um", coords_v_um)
    nv, nh = cv.size, ch.size
    E1 = _as_field("e_h", e_h, nv, nh)
    E2 = _as_field("e_v", e_v, nv, nh)
    have_h = h_h is not None
    if have_h:
        H1 = _as_field("h_h", h_h, nv, nh)
        H2 = _as_field("h_v", h_v, nv, nh)

    lam_um = _resolve_wavelength(wlen_um, freq_hz, source_time)
    n_bg = _resolve_index(sim, n)
    n_eff = float(n_eff) if n_eff is not None else n_bg
    if not n_eff > 0.0:
        raise ValueError(f"n_eff must be > 0, got {n_eff}")

    h_letter, v_letter = _geom.in_plane_axes(axis)
    if center_um is None:
        h_c, v_c = _default_center(sim, h_letter), _default_center(sim, v_letter)
    else:
        h_c, v_c = float(center_um[0]), float(center_um[1])

    if half_w_um is None:
        half_w_um = max(abs(float(ch[0])), abs(float(ch[-1])))
    if half_v_um is None:
        half_v_um = max(abs(float(cv[0])), abs(float(cv[-1])))
    half_w, half_v = _clip_window(sim, axis, h_c, v_c, half_w_um, half_v_um)

    h_node, v_node, (h_dq, v_dq), grids = _plane_grids(
        sim, axis, h_center=h_c, v_center=v_c, half_w=half_w, half_v=half_v,
        dl=dl)

    def rel(grid):
        H, V = grid
        return H - h_c, V - v_c

    at_e1 = _interp(cv, ch, E1)
    at_e2 = _interp(cv, ch, E2)
    # E_h, H_v live at (h+1/2, v); E_v, H_h at (h, v+1/2) — _plane_grids
    ex = at_e1(*rel(grids["mid_node"]))
    ey = at_e2(*rel(grids["node_mid"]))
    if have_h:
        at_h1 = _interp(cv, ch, H1)
        at_h2 = _interp(cv, ch, H2)
        hx = at_h1(*rel(grids["node_mid"]))
        hy = at_h2(*rel(grids["mid_node"]))
        if _in_plane_hand(axis) < 0:
            # The supplied H is the field's own (Hx, Hz) on this y-normal cut.
            # The mode frame every consumer reads (the source plane's
            # J = n x H, the overlap's forward power ex hy* - ey hx*) is the
            # right-handed one, where the same wave's H has the other sign.
            # Left as given, the J sheet came out reversed against M and the
            # wave meant for +y left the plane toward -y.
            hx, hy = -hx, -hy
        _warn_backward_pair(axis, ex, ey, hx, hy)
    else:
        # forward quasi-plane-wave fill, written in the mode frame on every
        # cut: (hx, hy) = (n/eta0)(-e_v, +e_h), sampled at H's OWN locations
        # (which its E partner shares in-plane).
        y0 = n_bg / ETA0
        hx = -y0 * at_e2(*rel(grids["node_mid"]))
        hy = +y0 * at_e1(*rel(grids["mid_node"]))
    zeros = np.zeros_like(ex)

    norm = math.sqrt(float(np.sum(np.abs(ex) ** 2 + np.abs(ey) ** 2)))
    if not norm > 0.0:
        raise ValueError(
            "the imported field is identically zero on the sampled window — "
            "check center_um / coords against the domain")
    ex, ey, hx, hy = (f / norm for f in (ex, ey, hx, hy))

    nvw, nhw = ex.shape
    graded = h_dq is not None or v_dq is not None
    if graded:
        off = (0.5 * float(h_node[0] + h_node[-1]) - h_c,
               0.5 * float(v_node[0] + v_node[-1]) - v_c)
    else:
        off = _window_center_offset(float(h_node[0]), float(v_node[0]),
                                    nhw, nvw, dl, h_c, v_c)
    return VectorMode(
        n_eff=n_eff,
        n_group=None,
        ex=ex, ey=ey, ez=zeros.copy(), hx=hx, hy=hy, hz=zeros.copy(),
        wavelength_um=lam_um,
        dl_x_um=dl,
        dl_y_um=dl,
        center_offset_um=off,
        yee_staggered=True,
        x_coords_um=(h_node - h_c) if graded else None,
        y_coords_um=(v_node - v_c) if graded else None,
    )


@legacy_keywords(wavelength_um="wlen_um")
def import_source(
    sim,
    *,
    axis: str,
    position_um: float,
    source_time,
    e_h,
    e_v,
    coords_h_um,
    coords_v_um,
    h_h=None,
    h_v=None,
    direction: str = "+",
    power_watts: Optional[float] = 1.0,
    n: Optional[float] = None,
    n_eff: Optional[float] = None,
    wlen_um: Optional[float] = None,
    freq_hz: Optional[float] = None,
    center_um: Optional[Tuple[float, float]] = None,
    half_w_um: Optional[float] = None,
    half_v_um: Optional[float] = None,
    amplitude_threshold: float = 1e-6,
) -> List[PointDipole]:
    """Launch an imported field map, the one-call custom excitation.

    :func:`import_field` (whose parameters this shares) plus the Huygens
    source plane. Returns the ``PointDipole`` list for
    ``Simulation.sources``.

    Parameters
    ----------
    h_h, h_v:
        Optional transverse H, as for :func:`import_field`. On every plane
        they are the H of the wave travelling toward ``+axis``, as its own
        components along the plane's two in-plane axes, and ``direction``
        chooses the side the wave leaves on. On a y-normal plane they are
        ``Hx`` and ``Hz``: a wave travelling toward ``+y`` with ``E`` along
        x has ``Hz = -n Ex / eta0`` (``n`` the medium's index, ``eta0`` the
        impedance of free space). For a wave that travels toward ``-axis``,
        pass its E with the sign reversed, its own H and ``direction="-"``:
        that launches it in phase. Its H reversed instead gives the same
        power half a cycle shifted, which matters only for phases, such as a
        launch coherent with another source or an S-parameter phase, and is
        unchanged from 0.1.8 (where a y-normal plane gave it from the wave's
        own E and H). A pair whose own power runs toward ``-axis`` warns. A
        plane recorded by a monitor
        goes in through
        :func:`~photonhub.analysis.colocated.colocated_fields`, recorded one
        cell thick along its normal, so that E and H share points; its
        planes run ``(h, v)``, so transpose them to ``[iv, ih]``.
    direction:
        ``"+"`` launches the wave the arrays describe toward ``+axis``.
        ``"-"`` launches its mirror image toward ``-axis`` with E and H of
        the opposite sign, a shift of half a cycle that leaves the power as
        it is (exactly on a uniform mesh; on the one graded mesh checked, to
        7e-5 of it).
    power_watts:
        Default 1 W. Normalizes the launched power on the engine's discrete
        Poynting quadrature exactly like the mode and beam launches: the
        whole, unfolded device's power, so a profile centred on k symmetry
        planes puts ``power_watts / 2^k`` into the modeled part. ``None``
        keeps the imported amplitude scale.
    amplitude_threshold:
        Compares each field with its own peak (default fraction 1e-6).
        Electric and magnetic currents at a sample are kept or dropped
        together, and power is normalized on the kept samples.
    """
    if direction not in ("+", "-"):
        raise ValueError(f"direction must be '+' or '-', got {direction!r}")
    if power_watts is not None and not power_watts > 0.0:
        raise ValueError(f"power_watts must be > 0 or None, got {power_watts}")
    from .eq_current_source import equivalence_current_source

    field = import_field(
        sim, axis=axis, e_h=e_h, e_v=e_v, coords_h_um=coords_h_um,
        coords_v_um=coords_v_um, h_h=h_h, h_v=h_v,
        wlen_um=wlen_um, freq_hz=freq_hz,
        source_time=source_time, n=n, n_eff=n_eff, center_um=center_um,
        half_w_um=half_w_um, half_v_um=half_v_um)
    # the field is in the recorded e^{-i w t} convention; the sheet stamps
    # e^{+i w t}, so without this conjugation a tilt steers the mirror way and
    # a converging field diverges
    field = conjugate_fields(field)

    # Re-derive the window exactly as import_field resolved it, so the sheet
    # registers on the same ladder (same pattern as gaussian_beam_source).
    h_letter, v_letter = _geom.in_plane_axes(axis)
    if center_um is None:
        h_c, v_c = _default_center(sim, h_letter), _default_center(sim, v_letter)
    else:
        h_c, v_c = float(center_um[0]), float(center_um[1])
    ch = _as_coords("coords_h_um", coords_h_um)
    cv = _as_coords("coords_v_um", coords_v_um)
    hw = (half_w_um if half_w_um is not None
          else max(abs(float(ch[0])), abs(float(ch[-1]))))
    hv = (half_v_um if half_v_um is not None
          else max(abs(float(cv[0])), abs(float(cv[-1]))))
    hw, hv = _clip_window(sim, axis, h_c, v_c, hw, hv)

    return equivalence_current_source(
        sim, field, axis=axis, position_um=position_um,
        source_time=source_time, direction=direction,
        h_center_um=h_c, v_center_um=v_c, half_w_um=hw, half_v_um=hv,
        power_watts=_modeled_watts(sim, axis, h_c, v_c, power_watts),
        amplitude_threshold=float(amplitude_threshold))
