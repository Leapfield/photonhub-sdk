"""The native backend: one finite-volume core for ``div(K grad u) + f(u) = s``.

The core (:mod:`.core`) knows no physics. Heat, current flow, electrostatics
and the reverse-bias junction are thin wrappers that fill its conductivity,
source, monotone term and boundaries. This subpackage imports numpy, scipy,
the standard library and the package's field types (``fields``,
``_errors``), nothing else, so it can ship inside the SDK or as a separate
distribution that installs this same subpackage, with no change to what
users type: ``import photonhub.multiphysics`` registers :data:`BACKEND` as
``"native"`` when the subpackage is there.

The interface a problem wrapper uses
------------------------------------
This interface changes only by addition.

1. **Joining the backend.** A problem type (a subclass of the package's
   private ``_Problem``) defines::

       def _native_solve(self, core, *, backend: str, version: str): ...

   The backend calls it with the core module, its own name (``"native"``)
   and the core's version (:data:`core.CORE_VERSION`), and returns what it
   returns. That result carries a ``checks`` attribute, a tuple of
   ``Check``; ``mp.solve`` raises when one did not pass. A wrapper never
   imports this subpackage: it uses the module it is handed, so the core can
   be replaced by a separate distribution. (Added after the first core.) A
   problem's record names the version of the backend registered as
   ``"native"`` (``core_version``), so a change to the core that can move a
   result, which bumps :data:`core.CORE_VERSION`, moves the problem's
   digest.

2. **Declaring a problem.** ``core.CoreProblem(edges, conductivity,
   source=None, axes=None, faces={}, fixed=(), nonlinear=None,
   capacity=None, inactive=None)``:

   - ``edges``: a tuple of one to three arrays of strictly increasing cell
     edges, in one length unit the wrapper chooses (the heat wrapper uses
     metres). ``u`` lives at the cell centres; ``u`` and every per-cell
     array are indexed in the order of ``edges``.
   - ``conductivity``: ``K``, the grid's shape (isotropic) or the grid's
     shape plus one value per axis (diagonal-anisotropic); zero blocks a
     face, a negative value is refused.
   - ``source``: ``s`` per unit volume, the grid's shape, or ``None``.
   - ``axes``: names for the axes, default ``("x", "y", "z")`` in order;
     the outer faces are ``"-x"``, ``"+x"`` and so on.
   - ``faces``: a mapping of face name to ``core.Face(value=None,
     transfer=None, max_share=1.0)``. ``value`` alone holds the face at
     ``value``; ``value`` with ``transfer`` exchanges with an ambient at
     ``value`` through ``transfer`` (flux per area per unit of ``u``). Each
     is a number or an array over the face's cells. A face not given is
     insulated.
   - ``fixed``: ``core.FixedRegion(name, mask, value, max_share=1.0)``
     items, cells held at a value and eliminated; masks do not overlap. A
     fixed region holds its value up to its faces, and its own conductivity
     is not read.
   - ``nonlinear``: ``f`` as a callable ``u -> (f(u), df/du)``, ``u`` and
     both returns on the whole grid; ``df/du <= 0`` in every free cell is
     required and checked.
   - ``capacity``: ``C`` per unit volume, the grid's shape; a transient
     needs it.
   - ``inactive`` (added after the first core): a boolean mask of cells that
     are not part of the problem: no unknowns, insulated faces, ``u`` NaN
     there, ``f`` never read there. It must not overlap a fixed region.

3. **Solving.** ``core.solve_steady(problem, initial=None, settings=None)``
   returns ``core.Solution``: ``u`` on the whole grid (fixed cells hold
   their values), ``checks``, ``fluxes`` (the outward flux through each
   boundary by name), ``net_source`` (the integral of ``f - s`` over the
   free cells) and ``iterations``. ``core.solve_transient(problem, times,
   initial, settings=None, observe=None)`` runs backward Euler through the
   time levels and returns ``core.TransientSolution``: ``times``, ``u`` at
   the last level, ``observed`` (what ``observe(u)`` returned at every
   level, the first included), ``checks``, ``fluxes`` and
   ``factorizations``. ``core.Settings(residual_tolerance=1e-10,
   balance_tolerance=1e-9, max_iterations=100, max_step=None)`` sets the
   stop rule; ``max_step`` bounds one Newton step's largest change, in the
   units of ``u`` (a junction in thermal voltages takes a few).
   ``core.assemble(problem)`` gives the operator on the free cells.
   ``core.region_flux(problem, u, region, into=None)`` (added after the
   first core) gives the flux out of a fixed region into the free cells
   beside it, those of the mask ``into`` alone when given, in the core's own
   discretisation. A steady solve refuses a part of the free cells that
   nothing ties down (no held value or face reaches it, and ``f`` does not
   fall with ``u`` there), whose values would not be unique.

4. **The checks every solve carries.** ``residual`` (relative to the summed
   magnitudes of the terms), ``balance`` (boundary fluxes against the
   integral of ``f - s``; ``transient_balance`` for a transient) and
   ``flux:<name>`` for every face held at a value or given a transfer
   coefficient and every fixed region (its share of the summed boundary
   flux, against its ``max_share``; at the default of 1 a share holds by
   construction, so a wrapper passes it on only with a limit of its own, or
   as information). A wrapper may rename them into its own physics; the
   heat wrapper checks its declared power against the outflow
   (``heat_balance``).
"""

from __future__ import annotations

from . import core
from .backend import BACKEND, NativeBackend

__all__ = ["BACKEND", "NativeBackend", "core"]
