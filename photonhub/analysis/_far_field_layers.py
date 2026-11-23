"""Far-field projection through a planar stack: the plane-wave field of the
stack that the reciprocity kernel of :func:`~photonhub.analysis.far_field`
reads, and the quadrature of a face cut at the stack's interfaces.

Kept apart from ``near_field`` so the stack's algebra can be read and
tested on its own. Time dependence ``e^{-i omega t}``.

**The kernel.** A closed surface whose outside is a planar stack (layers
``j = 0 .. L`` of real index ``n_j`` along one axis ``a``, interfaces ``z_1 <
... < z_L``, ``n_0`` below and ``n_L`` above) radiates, by reciprocity, the
far-field amplitude

    F_p(r) = (i k0 eta0 / 4 pi) integral_S [ e_p . J - h_p . M ] dS

along ``p`` (theta-hat or phi-hat) in the direction ``r``, where ``(e_p,
h_p)`` is the total field of the stack for a plane wave of unit amplitude
``p e^{-i k_H r . r'}`` arriving from the far point, in the outer medium
``H`` the direction lies in (``k_H = n_H k0``); ``J = n x H``, ``M = -n x E``
on the surface. In one medium ``e_p = p e^{-i k r . r'}``, ``h_p = -(r x p)
e^{-i k r . r'} / eta``, which is the homogeneous kernel term for term.

**The stack's field.** For each direction, in a frame on the incidence side
(``a_l = +a`` above, ``-a`` below; ``s = a_l x r / |a_l x r|``, ``t = s x
a_l``, so the in-plane wavevector is ``kappa = -beta t``, ``beta = k_H
|r_par|``), each layer holds an up wave (along ``a_l``) and a down wave of
each polarization, ``q_j = sqrt(k_j^2 - beta^2)`` with ``Im q_j >= 0``::

    s:  E = A s,  H = -A (beta a_l +- q t) / (omega mu0)
    p:  H = C s,  E =  C (beta a_l +- q t) / (omega eps_j)

(upper sign the up wave). ``V = up + down`` and ``W = Q (up - down)``, ``Q
= q`` (s) or ``q / n^2`` (p), are continuous at each interface. The
amplitudes come from a recursion whose exponentials never exceed 1 in
modulus (an evanescent layer stays stable): the up/down ratio climbs the
stack from the far side, ``G_m = (Q_m (1 + rho) - Q_{m-1} (1 - rho)) / (Q_m
(1 + rho) + Q_{m-1} (1 - rho))``, ``rho = G_m e^{2 i q_m d_m}`` at the top
of a finite layer; the down amplitude then descends, ``2 Q_m D_m / (Q_m (1 +
rho) + Q_{m-1} (1 - rho))`` at the top of layer ``m - 1``. A down wave is
referred to its layer's top interface, an up wave to its bottom one.

**A finite layer at its critical direction.** Where a finite layer's normal
wavenumber vanishes (``q_m = 0``: a film of lower index than the incidence
medium, seen at ``n_H sin = n_m``) its field is linear along the axis, which
two exponentials cannot hold: its up and down amplitudes grow as ``1 /
q_m`` and cancel, and the recursion reads ``0 / 0`` (or, after rounding, a
finite but wrong ratio). The stack's field itself is regular there: in
``V`` and ``W`` the layer is the matrix ``[[cos q d, i (q / Q) sin(q d) /
q], [i q Q sin(q d) / q, cos q d]]`` (``q / Q`` is 1, or ``n_m^2`` for p),
an entire function of ``q^2``. So a finite layer with ``|q_m| d_m`` below
``_Q_D_FLOOR`` (``1e-5``) is given ``q_m = _Q_D_FLOOR / d_m`` instead. Its
matrix moves by about ``_Q_D_FLOOR^2`` relative to the thickness: the
``i q Q sin(q d) / q`` entry by about ``_Q_D_FLOOR^2 / d``, which is
``_Q_D_FLOOR^2 / (k0 d)`` of the wavenumber that sets the field's scale.
The rounding of the cancelling amplitudes stays near ``eps / _Q_D_FLOOR``
(2e-11). So the field is finite and continuous through the critical
direction, and reads the closed-form ``q = 0`` field of a film (s and p, a
far side of index 2.5 or vacuum) within 3e-11 for films 0.5 and 3 um thick
at lambda0 = 1 um, about 1e-10 at 0.1 um (``k0 d`` near 1), and about
``1e-10 / (k0 d)`` thinner: 5.5e-10 at 20 nm, 1.1e-8 at 1 nm. The same
floor gives the rim of a k-space grid (exactly grazing, ``c = 0``) its
limit, a field of 0, where a finite layer has the incidence medium's index
(its ``q = k_H c`` is 0 there too, and the recursion read ``0 / 0``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ._constants import ETA0

#: Largest ratio between the sample spacings of one four-point stencil the
#: piece rule integrates with the cubic (as the box-edge rule).
_CUBIC_MAX_JUMP = 3.0

_GAUSS2 = np.array([-1.0, 1.0]) / np.sqrt(3.0)

#: Smallest ``|q_m| d_m`` a finite layer is solved with (see the module
#: docstring): below it the layer takes ``q_m = _Q_D_FLOOR / d_m``, which
#: moves its transfer matrix by about ``_Q_D_FLOOR^2`` relative to its
#: thickness (the field by about that for ``k0 d >= 1``, and by about
#: ``_Q_D_FLOOR^2 / (k0 d)`` for a thinner layer) and keeps the rounding of
#: its cancelling amplitudes near ``eps / _Q_D_FLOOR``.
_Q_D_FLOOR = 1e-5


@dataclass(frozen=True)
class Waves:
    """The stack's plane-wave field for a list of directions at one
    frequency (see the module docstring), arrays over directions ``d``:

    * ``top``: the direction lies in the upper half space (along ``+a``);
    * ``n_out``: the index of the half space it lies in;
    * ``g``: ``(n_dir, 3)``, ``k_H r``: a sample at ``r'`` takes the in-plane
      phase ``e^{-i g . r'_par}`` (the components along the stack axis are
      not used);
    * per layer ``j`` and wave ``w`` (two per layer), the wave's exponent
      ``G[j, w]`` and reference ``Z[j, w]`` along the stack axis (m): it is
      ``e^{i G (z - Z)}``;
    * ``E[j, w, p, c]`` and ``H[j, w, p, c]``: its Cartesian E and H
      components ``c`` for the incident polarization ``p`` (0 theta-hat,
      1 phi-hat), unit incident amplitude.
    """

    axis: int
    interfaces_m: np.ndarray
    top: np.ndarray
    n_out: np.ndarray
    g: np.ndarray
    G: np.ndarray
    Z: np.ndarray
    E: np.ndarray
    H: np.ndarray

    def layer_of(self, z_m: np.ndarray) -> np.ndarray:
        """The layer index of each coordinate along the stack axis (one on an
        interface counts in the layer above)."""
        return np.searchsorted(self.interfaces_m, np.asarray(z_m, dtype=np.float64),
                               side="right")

    def fields_at(self, points_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(e, h)``, each ``(2, 3, n_dir, n_point)``: the stack's field for
        every direction and incident polarization at the points ``(n_point,
        3)`` (m), in-plane phase included."""
        pts = np.atleast_2d(np.asarray(points_m, dtype=np.float64))
        par = pts.copy()
        par[:, self.axis] = 0.0
        phase = np.exp(-1j * (self.g @ par.T))                 # [n_dir, n_point]
        z = pts[:, self.axis]
        lay = self.layer_of(z)
        e = np.zeros((2, 3, self.g.shape[0], pts.shape[0]), dtype=np.complex128)
        h = np.zeros_like(e)
        for i, (zi, j) in enumerate(zip(z, lay)):
            for w in range(2):
                b = np.exp(1j * self.G[j, w] * (zi - self.Z[j, w]))   # [n_dir]
                e[:, :, :, i] += self.E[j, w] * b
                h[:, :, :, i] += self.H[j, w] * b
        return e * phase[None, None], h * phase[None, None]


def spherical_vectors(theta: np.ndarray, phi: np.ndarray):
    """``r_hat``, ``theta_hat``, ``phi_hat`` as ``(n, 3)`` arrays."""
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    r = np.stack([st * cp, st * sp, ct], 1)
    t = np.stack([ct * cp, ct * sp, -st], 1)
    p = np.stack([-sp, cp, np.zeros_like(st)], 1)
    return r, t, p


def stack_waves(n_layers: Sequence[float], interfaces_m: Sequence[float], k0: float,
                theta: np.ndarray, phi: np.ndarray, axis: int,
                rhat: Optional[np.ndarray] = None) -> Waves:
    """The stack's plane-wave field (:class:`Waves`) for the directions
    ``(theta, phi)`` (radians) at the vacuum wavenumber ``k0`` (1/m):
    ``n_layers`` the ``L + 1`` real indices from the ``-axis`` side up,
    ``interfaces_m`` the ``L`` interfaces (m, increasing). ``rhat``
    overrides the unit vectors (a k-space grid's own, so a direction exactly
    in the plane keeps the side its grid gave it)."""
    n = np.asarray(n_layers, dtype=np.float64).ravel()
    zi = np.asarray(interfaces_m, dtype=np.float64).ravel()
    L = zi.size
    if n.size != L + 1:
        raise ValueError("a stack of L interfaces has L + 1 layers")
    r, t_hat, p_hat = spherical_vectors(np.asarray(theta, dtype=np.float64),
                                        np.asarray(phi, dtype=np.float64))
    if rhat is not None:
        r = np.asarray(rhat, dtype=np.float64)
    nd = r.shape[0]
    ra = r[:, axis]
    top = ~np.signbit(ra)
    n_out = np.where(top, n[-1], n[0])
    g = (n_out * k0)[:, None] * r

    G = np.zeros((L + 1, 2, nd), dtype=np.complex128)
    Z = np.zeros((L + 1, 2, nd))
    E = np.zeros((L + 1, 2, 2, 3, nd), dtype=np.complex128)
    H = np.zeros_like(E)
    for side in (True, False):
        idx = np.flatnonzero(top == side)
        if idx.size == 0:
            continue
        s_h = 1.0 if side else -1.0
        if side:
            n_loc, zeta, glob = n, zi, np.arange(L + 1)
        else:
            n_loc, zeta, glob = n[::-1], -zi[::-1], np.arange(L, -1, -1)
        rd = r[idx]
        c = np.abs(rd[:, axis])
        par = rd.copy()
        par[:, axis] = 0.0
        sa = np.linalg.norm(par, axis=1)
        a_l = np.zeros((idx.size, 3))
        a_l[:, axis] = s_h
        s_vec = np.cross(a_l, rd)
        s_norm = np.linalg.norm(s_vec, axis=1)
        normal = s_norm <= 1e-14
        s_vec[normal] = 0.0
        s_vec[normal, (axis + 1) % 3] = 1.0                 # any unit vector normal to a
        s_norm[normal] = 1.0
        s_vec = s_vec / s_norm[:, None]
        t_vec = np.cross(s_vec, a_l)
        e_p = sa[:, None] * a_l - c[:, None] * t_vec
        k_h = n_loc[-1] * k0
        beta = k_h * sa
        q = np.empty((L + 1, idx.size), dtype=np.complex128)
        for m in range(L):
            # k_m^2 - beta^2 = k0^2 (n_m^2 - n_H^2 + n_H^2 c^2): no cancellation
            # near grazing, and a layer of the incidence medium's index gets
            # q = k_H c exactly, as the incidence medium does
            q[m] = k0 * np.sqrt((n_loc[m] ** 2 - n_loc[-1] ** 2) + (n_loc[-1] * c) ** 2 + 0j)
        for m in range(1, L):
            # a finite layer at (or within rounding of) its critical direction:
            # solve it with a normal wavenumber just off zero (module docstring)
            d_m = float(zeta[m] - zeta[m - 1])
            if d_m > 0.0:
                q[m] = np.where(np.abs(q[m]) * d_m < _Q_D_FLOOR, _Q_D_FLOOR / d_m + 0j, q[m])
        q[L] = k_h * c + 0j
        eta_h = ETA0 / n_loc[-1]
        sol = {}
        for pol, Q in (("s", q), ("p", q / (n_loc[:, None] ** 2))):
            sol[pol] = _climb(q, Q, zeta)
        pols = []
        for pv in (t_hat[idx], p_hat[idx]):
            pols.append((np.sum(pv * s_vec, 1), np.sum(pv * e_p, 1) / eta_h))
        for m in range(L + 1):
            j = int(glob[m])
            denom_e = ETA0 / (k0 * n_loc[m] ** 2)            # 1 / (omega eps_m)
            denom_h = 1.0 / (k0 * ETA0)                      # 1 / (omega mu0)
            for w, sgn in ((0, 1.0), (1, -1.0)):             # local up, local down
                (amp_s, ref), (amp_p, _ref) = sol["s"][m][w], sol["p"][m][w]
                G[j, w, idx] = sgn * s_h * q[m]
                Z[j, w, idx] = s_h * ref
                vec = beta[:, None] * a_l + sgn * q[m][:, None] * t_vec      # [n, 3]
                e_s = amp_s[:, None] * s_vec
                h_s = -amp_s[:, None] * vec * denom_h
                h_p = amp_p[:, None] * s_vec
                e_pp = amp_p[:, None] * vec * denom_e
                for pi, (a_s, a_p) in enumerate(pols):
                    E[j, w, pi, :, idx] = a_s[:, None] * e_s + a_p[:, None] * e_pp
                    H[j, w, pi, :, idx] = a_s[:, None] * h_s + a_p[:, None] * h_p
    return Waves(axis=axis, interfaces_m=zi, top=top, n_out=n_out, g=g, G=G, Z=Z, E=E, H=H)


def _climb(q: np.ndarray, Q: np.ndarray, zeta: np.ndarray) -> List[list]:
    """The amplitudes of one polarization for a unit incident down wave in
    the last layer (local order, far side first): per layer ``[(up amplitude,
    up reference), (down amplitude, down reference)]``, references in local
    coordinates (m). See the module docstring."""
    L = zeta.size
    nd = q.shape[1]
    zero = np.zeros(nd, dtype=np.complex128)
    if L == 0:
        return [[(zero, 0.0), (np.ones(nd, dtype=np.complex128), 0.0)]]
    rho = zero.copy()
    dens: List[Optional[np.ndarray]] = [None] * (L + 1)
    G: List[Optional[np.ndarray]] = [None] * (L + 1)
    for m in range(1, L + 1):
        a1 = Q[m] * (1.0 + rho)
        a0 = Q[m - 1] * (1.0 - rho)
        dens[m] = a1 + a0
        G[m] = (a1 - a0) / dens[m]
        if m < L:
            rho = G[m] * np.exp(2j * q[m] * (zeta[m] - zeta[m - 1]))
    out: List[list] = [None] * (L + 1)  # type: ignore[list-item]
    d_bot = np.exp(-1j * q[L] * zeta[L - 1])
    out[L] = [(G[L] * d_bot, float(zeta[L - 1])), (d_bot, float(zeta[L - 1]))]
    for m in range(L, 0, -1):
        d_top = 2.0 * Q[m] * d_bot / dens[m]                  # top of layer m - 1
        if m - 1 >= 1:
            d_bot = d_top * np.exp(1j * q[m - 1] * (zeta[m - 1] - zeta[m - 2]))
            out[m - 1] = [(G[m - 1] * d_bot, float(zeta[m - 2])), (d_top, float(zeta[m - 1]))]
        else:
            out[0] = [(zero, float(zeta[0])), (d_top, float(zeta[0]))]
    return out


def piece_weights(c: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Quadrature weights for ``integral_lo^hi f`` from the samples ``c``
    (increasing) of one layer: the integral of the piecewise-cubic
    Lagrange interpolant through them (four-point stencils, centred where
    the samples allow, shifted inward at their ends), the end stencils
    extended to ``lo`` or ``hi`` where the samples stop short of it. Where
    the samples reach past both ends this is the box-edge rule. Fewer than
    four samples lower the degree; a stencil spanning spacings more than
    3x apart takes the linear interpolant of its cell."""
    c = np.asarray(c, dtype=np.float64)
    n = c.size
    w = np.zeros(n)
    if n == 0 or hi <= lo:
        return w
    deg = min(n, 4)
    segments = []
    if lo < c[0]:
        segments.append((lo, min(c[0], hi), 0, None))
    for i in range(n - 1):
        a, b = max(c[i], lo), min(c[i + 1], hi)
        if b > a:
            segments.append((a, b, min(max(i - 1, 0), n - deg), i))
    if hi > c[-1]:
        segments.append((max(c[-1], lo), hi, n - deg, None))
    for a, b, s, cell in segments:
        if b <= a:
            continue
        xs = c[s:s + deg]
        xg = 0.5 * (a + b) + 0.5 * (b - a) * _GAUSS2
        if cell is not None and deg == 4:
            h = np.abs(np.diff(xs))
            if np.max(h) > _CUBIC_MAX_JUMP * np.min(h):
                for x in xg:
                    t = (x - c[cell]) / (c[cell + 1] - c[cell])
                    w[cell] += 0.5 * (b - a) * (1.0 - t)
                    w[cell + 1] += 0.5 * (b - a) * t
                continue
        for x in xg:
            for jj in range(deg):
                lj = 1.0
                for mm in range(deg):
                    if mm != jj:
                        lj *= (x - xs[mm]) / (xs[jj] - xs[mm])
                w[s + jj] += 0.5 * (b - a) * lj
    return w


def layer_pieces(z_m: np.ndarray, interfaces_m: np.ndarray, clip: Tuple[float, float]
                 ) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """A face's samples along the stack axis ``z_m`` (m) split by layer:
    ``(layer, sample indices, weights)`` for each layer that meets the span
    ``clip`` (m), the weights :func:`piece_weights` over the layer's part
    of it. A sample on an interface (to 1e-6 of the spacing) belongs to
    both layers."""
    z = np.asarray(z_m, dtype=np.float64)
    zi = np.asarray(interfaces_m, dtype=np.float64)
    lo_c, hi_c = sorted((float(clip[0]), float(clip[1])))
    step = float(np.min(np.abs(np.diff(np.sort(z))))) if z.size >= 2 else abs(hi_c - lo_c)
    tol = 1e-6 * step
    out = []
    for j in range(zi.size + 1):
        z_lo = zi[j - 1] if j > 0 else -np.inf
        z_hi = zi[j] if j < zi.size else np.inf
        lo, hi = max(lo_c, z_lo), min(hi_c, z_hi)
        if hi <= lo:
            continue
        idx = np.flatnonzero((z >= z_lo - tol) & (z <= z_hi + tol))
        if idx.size == 0:
            raise ValueError("far_field: a face has no sample in a layer it crosses")
        idx = idx[np.argsort(z[idx])]
        out.append((j, idx, piece_weights(z[idx], lo, hi)))
    return out
