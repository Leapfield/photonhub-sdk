"""A figure of merit and its gradient over several simulations that share one
shape-parameter vector, and a checkpointed optimizer for it.

Each :class:`SimulationCase` is one simulation of the design: its own scene,
design region, objective, rendering of the parameters and run settings, with
one forward and one adjoint solve. The figure of merit is a reduction of the
case values, ``F(p) = R(J_1(p), ..., J_m(p))``, and its gradient is
``dF/dp = sum_i (dR/dJ_i) dJ_i/dp``. Fabrication corners are the first use:
the same widths rendered with every edge offset by ``-dy``, ``0`` and
``+dy`` (``bias_um`` of :class:`~photonhub.inverse_design.WidthProfile` and
:class:`~photonhub.inverse_design.PolygonProfile`), but the cases may differ
in anything, wavelength, thickness or objective included.
"""

from __future__ import annotations

import dataclasses
import enum
import errno
import functools
import hashlib
import inspect
import json
import logging
import os
import time
import types
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:                                    # macOS and Linux; the checkpoint lock
    import fcntl
except ImportError:                     # pragma: no cover - Windows
    fcntl = None

from ._compat import caller_stacklevel
from . import inverse_design as _idz
from .inverse_design import (
    BuildForward,
    DesignRegion,
    Objective,
    ParametricGradientResult,
    _central_differences,
    _descend,
    _fd_options,
    _parameter_vector,
    _penalized,
    _reduce_values,
    _render,
)

_CASE_REDUCTIONS = ("mean", "sum", "softmin", "softmax")

Evaluator = Callable[..., ParametricGradientResult]
Reduction = Union[str, Callable[[np.ndarray], Tuple[float, np.ndarray]]]


@dataclass(frozen=True)
class SimulationCase:
    """One simulation of a design whose parameters ``p`` are shared with
    other cases, for :func:`multi_case_value_and_gradient` and
    :func:`optimize_multi_case`.

    ``build_forward``, ``region``, ``objective``, ``expand`` and ``jacobian``
    are the arguments of :func:`parametric_value_and_gradient` for this
    simulation: ``expand(p)`` renders the case's density grid and
    ``jacobian(p)`` its exact ``drho/dp`` (dense or ``scipy.sparse``), or
    ``None`` for a central difference of ``expand`` with step ``fd_step``.
    ``device`` and ``run_kwargs`` are this case's run settings. Each case
    costs one forward and one adjoint solve per evaluation; cases run one
    after another.

    ``weight`` (nonnegative) weighs this case in the named reductions,
    exactly as ``weights`` weigh the frequencies of
    :class:`BroadbandModeTransmission`. ``name`` labels the case in results
    and histories and must differ between the cases of one call.

    ``evaluator`` computes the case's value and gradient through another
    forward model. It is called as
    ``evaluator(build_forward, region, objective, p, expand, jacobian=...,
    fd_step=..., device=..., run_kwargs=..., check_jacobian=...)``, the
    signature of :func:`parametric_value_and_gradient`, and must return a
    :class:`ParametricGradientResult` (at least its ``value`` and its
    ``grad``, one entry per parameter); ``None`` uses
    :func:`parametric_value_and_gradient`. Pass its settings through
    ``functools.partial`` or as fields of a dataclass with a ``__call__``,
    not as variables a closure captures: the checkpoint of
    :func:`optimize_multi_case` reads a partial's arguments and a
    dataclass's comparison fields (keep counters and caches in fields with
    ``compare=False``), but cannot see what a closure holds. It reads the
    evaluator's own code (the function and any function it wraps, or the
    methods of the object's class and its bases, a class decorator's
    included), not the module-level functions that code calls.

    An evaluator whose design is not a density grid may supply three
    optional methods, each looked up on the evaluator object and used only
    when present (an evaluator without them is read exactly as above):
    ``case_rendering(p)`` returns the case's rendering at ``p`` (an array),
    which then replaces ``expand(p)`` in the finite-difference pre-check and
    in the checkpoint key; ``case_reference_scenes(build_forward)`` returns
    the scenes, independent of ``p``, that the checkpoint fingerprints in
    place of ``build_forward`` of an all-0 and an all-1 density; and
    ``case_forward_value(build_forward, objective, p, device=...,
    run_kwargs=...)`` returns the case's value at ``p`` and the forward run's
    length from one forward solve, which
    :func:`multi_case_finite_difference_check` then uses at each perturbed
    point in place of the evaluator's forward and adjoint solves.
    :func:`~photonhub.subpixel_case` builds such a case for the
    volume-smoothed box designs of :mod:`photonhub.subpixel_gradient`.

    Fabrication corners of one design are cases that differ in their
    rendering and their structures outside the region::

        corners = [ph.SimulationCase(f"bias {dy:+g}", build[dy], arm.region,
                                     objective[dy],
                                     dataclasses.replace(arm, bias_um=dy).density,
                                     jacobian=dataclasses.replace(arm, bias_um=dy).jacobian)
                   for dy in (-0.01, 0.0, 0.01)]
    """

    name: str
    build_forward: BuildForward
    region: DesignRegion
    objective: Objective
    expand: Callable[[np.ndarray], np.ndarray]
    jacobian: Optional[Callable[[np.ndarray], np.ndarray]] = None
    weight: float = 1.0
    fd_step: float = 1e-3
    device: Optional[str] = None
    run_kwargs: Optional[dict] = None
    evaluator: Optional[Evaluator] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a SimulationCase needs a nonempty name")
        if not callable(self.expand):
            raise ValueError(f"case {self.name!r}: expand must be callable")
        for label in ("jacobian", "evaluator"):
            value = getattr(self, label)
            if value is not None and not callable(value):
                raise ValueError(f"case {self.name!r}: {label} must be callable or None")
        if not (np.isfinite(self.weight) and self.weight >= 0):
            raise ValueError(f"case {self.name!r}: weight must be nonnegative and finite")
        object.__setattr__(self, "weight", float(self.weight))
        if not (np.isfinite(self.fd_step) and self.fd_step > 0):
            raise ValueError(f"case {self.name!r}: fd_step must be positive and finite")
        if self.run_kwargs is not None and not isinstance(self.run_kwargs, dict):
            raise ValueError(f"case {self.name!r}: run_kwargs must be a dict or None")


@dataclass
class MultiCaseGradientResult:
    """The figure of merit over several cases and its gradient.

    ``value`` is ``F = R(J_1, ..., J_m)`` and ``grad`` is ``dF/dp``.
    ``names`` lists the cases in order, ``values`` their ``J_i`` and
    ``grads`` their ``dJ_i/dp`` (one row per case). ``dF_dJ`` holds the
    reduction's slopes ``dR/dJ_i``, the cases' weights included, and
    ``gradients_by_case[i] = dF_dJ[i] * grads[i]`` is case ``i``'s part of
    ``grad``; the parts sum to ``grad``. ``results[i]`` is case ``i``'s
    :class:`ParametricGradientResult` with its simulations and run lengths,
    or None when :func:`optimize_multi_case` served the case from its
    checkpoint without a solve (``from_checkpoint[i]``)."""

    value: float
    grad: np.ndarray
    params: np.ndarray
    names: Tuple[str, ...]
    values: np.ndarray
    grads: np.ndarray
    dF_dJ: np.ndarray
    gradients_by_case: np.ndarray
    results: Tuple[Optional[ParametricGradientResult], ...]
    from_checkpoint: Tuple[bool, ...]


@dataclass
class MultiCaseFiniteDifferenceResult:
    """:func:`multi_case_value_and_gradient` against central differences of
    real solves.

    ``adjoint_gradient`` and ``finite_difference_gradient`` are ``dF/dp`` at
    ``indices``, the second ``(F(p + h e_j) - F(p - h e_j)) / (2h)`` with
    each ``F`` reduced from the cases' values at that point;
    ``finite_difference_values`` holds those two ``F`` per index. ``cosine``,
    ``norm_ratio`` and ``relative_l2`` compare the two. Per case,
    ``case_adjoint_gradients`` and ``case_finite_difference_gradients``
    (one row per case, one column per index) compare ``dJ_i/dp`` the same
    way, and ``case_finite_difference_values[i, j]`` holds ``J_i`` at
    ``p + h e_j`` and ``p - h e_j``. ``steps_run[name]`` records the forward
    and adjoint run lengths of the gradient and of every leg. ``gradient``
    is the full :class:`MultiCaseGradientResult` at ``p``."""

    indices: Tuple[int, ...]
    h: float
    adjoint_gradient: np.ndarray
    finite_difference_gradient: np.ndarray
    cosine: float
    norm_ratio: float
    relative_l2: float
    value: float
    finite_difference_values: Tuple[Tuple[float, float], ...]
    names: Tuple[str, ...]
    case_values: np.ndarray
    case_adjoint_gradients: np.ndarray
    case_finite_difference_gradients: np.ndarray
    case_finite_difference_values: np.ndarray
    steps_run: Dict[str, dict]
    gradient: MultiCaseGradientResult


@dataclass
class MultiCaseResult:
    """History and best evaluation of :func:`optimize_multi_case`.

    Every list holds one entry per evaluation, the first at ``p0``, line
    search trials included: ``history`` the figure of merit ``F``,
    ``params_history`` the parameters, ``grads`` ``dF/dp`` before any
    penalty or optimizer scaling, ``penalty_history`` the penalty (empty
    without one), and ``case_history[name]`` and ``case_grads[name]`` each
    case's ``J_i`` and ``dJ_i/dp``. ``from_checkpoint[k]`` says, per case,
    whether evaluation ``k`` was served from the checkpoint instead of
    solved. ``best`` is the evaluation with the best penalized merit and
    ``params`` its parameters; its ``results`` are None for cases served from
    the checkpoint."""

    params: np.ndarray
    history: List[float]
    params_history: List[np.ndarray]
    grads: List[np.ndarray]
    best: MultiCaseGradientResult
    names: Tuple[str, ...]
    case_history: Dict[str, List[float]]
    case_grads: Dict[str, List[np.ndarray]]
    penalty_history: List[float] = field(default_factory=list)
    from_checkpoint: List[Tuple[bool, ...]] = field(default_factory=list)

    @property
    def case_evaluations_solved(self) -> int:
        """Case evaluations this call solved, two solves each."""
        return sum(not hit for row in self.from_checkpoint for hit in row)

    @property
    def case_evaluations_from_checkpoint(self) -> int:
        """Case evaluations served from the checkpoint without a solve."""
        return sum(hit for row in self.from_checkpoint for hit in row)


# ---------------------------------------------------------------------------
# Validation and the reduction
# ---------------------------------------------------------------------------

def _validate_cases(cases) -> Tuple[SimulationCase, ...]:
    if isinstance(cases, SimulationCase):
        cases = (cases,)
    cases = tuple(cases)
    if not cases or not all(isinstance(c, SimulationCase) for c in cases):
        raise ValueError("cases must be one or more SimulationCase objects")
    names = [c.name for c in cases]
    if len(set(names)) != len(names):
        raise ValueError(f"case names must differ; got {names}")
    if not sum(c.weight for c in cases) > 0:
        raise ValueError("the cases' weights must have a positive sum")
    return cases


def _check_reduction(reduction, softmin_beta: float) -> None:
    if not callable(reduction) and reduction not in _CASE_REDUCTIONS:
        raise ValueError(f"reduction must be one of {_CASE_REDUCTIONS} or a callable")
    if not (np.isfinite(softmin_beta) and softmin_beta > 0):
        raise ValueError("softmin_beta must be positive and finite")


def _combine(cases, values: np.ndarray, grads: np.ndarray, reduction, softmin_beta):
    """``(F, dF/dJ, parts, dF/dp)``; ``parts[i] = dF/dJ_i dJ_i/dp``."""
    weights = np.array([c.weight for c in cases], dtype=float)
    value, slope = _reduce_values(values, reduction, weights, softmin_beta,
                                  symbol="J", unit="case")
    parts = slope[:, None] * grads
    return value, slope, parts, np.sum(parts, axis=0)


def _evaluate(case: SimulationCase, params: np.ndarray, check_jacobian: bool):
    evaluator = (case.evaluator if case.evaluator is not None
                 else _idz.parametric_value_and_gradient)
    result = evaluator(case.build_forward, case.region, case.objective, params.copy(),
                       case.expand, jacobian=case.jacobian, fd_step=case.fd_step,
                       device=case.device, run_kwargs=case.run_kwargs,
                       check_jacobian=check_jacobian)
    try:
        value = float(result.value)
        grad = np.asarray(result.grad, dtype=float).ravel()
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"case {case.name!r}: the evaluator must return a result with a "
                         "float value and a gradient array") from exc
    if not np.isfinite(value) or grad.shape != params.shape or not np.all(np.isfinite(grad)):
        raise ValueError(f"case {case.name!r}: the evaluator returned a non-finite value or "
                         f"a gradient of shape {grad.shape}, not one finite entry per "
                         f"parameter {params.shape}")
    return result, value, grad


def _hook(case: SimulationCase, name: str):
    """An optional method of the case's evaluator (see
    :class:`SimulationCase`), or None when the evaluator has none."""
    if case.evaluator is None:
        return None
    hook = getattr(case.evaluator, name, None)
    return hook if callable(hook) else None


def _rendering(case: SimulationCase, params: np.ndarray) -> np.ndarray:
    """The case's rendering at ``params``: its evaluator's
    ``case_rendering`` when it has one, else the density ``expand``
    renders."""
    hook = _hook(case, "case_rendering")
    if hook is None:
        return _render(case.region, case.expand, params)
    rendered = np.asarray(hook(params.copy()), dtype=float)
    if not np.all(np.isfinite(rendered)):
        raise ValueError(f"case {case.name!r}: case_rendering(p) is not finite")
    return rendered


def _multi_case(cases, params: np.ndarray, reduction, softmin_beta, checks: List[bool],
                cache=None) -> MultiCaseGradientResult:
    """Evaluate every case at ``params`` (served from ``cache`` when it holds
    the evaluation) and reduce. ``checks[i]`` asks for the Jacobian checks
    of case ``i``; it is cleared once that case has been solved."""
    m, n = len(cases), params.size
    values = np.empty(m)
    grads = np.empty((m, n))
    results: List[Optional[ParametricGradientResult]] = []
    served: List[bool] = []
    for i, case in enumerate(cases):
        key = None
        if cache is not None:
            key = cache.key(i, case, params)
            hit = cache.lookup(key, n)
            if hit is not None:
                values[i], grads[i] = hit
                results.append(None)
                served.append(True)
                continue
        if cache is not None:
            cache.prepare_write()                # a file it cannot write fails before the solve
        result, value, grad = _evaluate(case, params, checks[i])
        checks[i] = False
        values[i], grads[i] = value, grad
        if cache is not None:
            cache.store(key, case, params, values[i], grads[i], result)
        results.append(result)
        served.append(False)
    value, slope, parts, grad = _combine(cases, values, grads, reduction, softmin_beta)
    return MultiCaseGradientResult(
        value=value, grad=grad, params=params.copy(), names=tuple(c.name for c in cases),
        values=values, grads=grads, dF_dJ=slope, gradients_by_case=parts,
        results=tuple(results), from_checkpoint=tuple(served))


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def multi_case_value_and_gradient(
    cases: Sequence[SimulationCase],
    p: np.ndarray,
    *,
    reduction: Reduction = "mean",
    softmin_beta: float = 20.0,
    check_jacobian: bool = True,
) -> MultiCaseGradientResult:
    """The figure of merit over several simulations and its gradient with
    respect to their shared parameters ``p``.

    Each case's ``J_i`` and ``dJ_i/dp`` come from its own evaluator,
    :func:`parametric_value_and_gradient` by default (one forward and one
    adjoint solve, chained through the case's Jacobian), and

        F = R(J_1, ..., J_m),   dF/dp = sum_i (dR/dJ_i) dJ_i/dp.

    ``reduction`` reads as in :class:`BroadbandModeTransmission`, over the
    cases instead of frequencies, with ``w_i`` the cases' ``weight``:

    - ``"mean"``: ``sum_i w_i J_i / sum_i w_i``;
    - ``"sum"``: ``sum_i w_i J_i``;
    - ``"softmin"``: ``-(1/beta) log(sum_i w_i exp(-beta J_i) / sum_i w_i)``
      with ``beta`` = ``softmin_beta``, a smooth minimum between the smallest
      ``J_i`` and the weighted mean, approaching the minimum as ``beta``
      grows: the worst case of a figure that is maximized;
    - ``"softmax"``: ``(1/beta) log(sum_i w_i exp(beta J_i) / sum_i w_i)``,
      the worst case of a figure that is minimized;
    - a callable taking the array of ``J_i`` and returning ``(F, dF/dJ)``;
      weights are not applied to it.

    The cost is two solves per case whatever the number of parameters; cases
    run one after another. ``check_jacobian`` runs each case's no-solve
    Jacobian checks (see :func:`parametric_value_and_gradient`). Check the
    result against real solves with :func:`multi_case_finite_difference_check`.
    """
    cases = _validate_cases(cases)
    _check_reduction(reduction, softmin_beta)
    params = _parameter_vector(p)
    return _multi_case(cases, params, reduction, softmin_beta,
                       [bool(check_jacobian)] * len(cases))


def _evaluator_differences(case, params, selected, h):
    """Central differences of a case with its own evaluator: its value at
    each perturbed point, from the evaluator's ``case_forward_value`` (one
    forward solve per point) when it has one, else from the evaluator itself
    (a forward and an adjoint solve per point)."""
    forward = _hook(case, "case_forward_value")
    fd = np.empty(len(selected))
    values, lengths = [], []
    for j, i in enumerate(selected):
        pair, steps = [], []
        for sign in (1, -1):
            q = params.copy()
            q[i] += sign * h
            if forward is not None:
                value, run = forward(case.build_forward, case.objective, q.copy(),
                                     device=case.device, run_kwargs=case.run_kwargs)
                value = float(value)
                if not np.isfinite(value):
                    raise ValueError(f"case {case.name!r}: case_forward_value returned a "
                                     "non-finite value")
                pair.append(value)
                steps.append(run)
                continue
            result, value, _ = _evaluate(case, q, check_jacobian=False)
            pair.append(value)
            density = getattr(result, "density_gradient", None)
            steps.append(getattr(density, "forward_steps_run", None))
        fd[j] = (pair[0] - pair[1]) / (2 * h)
        values.append(tuple(pair))
        lengths.append(tuple(steps))
    return fd, lengths, values


def multi_case_finite_difference_check(
    cases: Sequence[SimulationCase],
    p: np.ndarray,
    h: float,
    *,
    reduction: Reduction = "mean",
    softmin_beta: float = 20.0,
    indices: Optional[Tuple[int, ...]] = None,
    check_jacobian: bool = True,
) -> MultiCaseFiniteDifferenceResult:
    """Compare :func:`multi_case_value_and_gradient` with central differences
    of real solves.

    For each checked parameter ``j`` every case is solved at
    ``p + h e_j`` and ``p - h e_j``, re-rendered with its ``expand``, and the
    two figures of merit are reduced from those values; ``h`` is in the
    parameters' own unit. A case with the default evaluator takes one
    forward solve per leg, with subpixel smoothing off as its gradient
    does; a case with its own ``evaluator`` is read through that evaluator,
    one forward and one adjoint solve per perturbed point, or through its
    ``case_forward_value``, one forward solve per point, when it has one
    (see :class:`SimulationCase`). Every case's difference is kept too, so a
    disagreement can be traced to its case. Keep every rendered density in
    ``[0, 1]`` and ``p +/- h`` clear of kinks of any case's rendering; a
    case whose gradient result carries ``kink_steps`` (one step per
    parameter, as :class:`~photonhub.SubpixelGradientResult` does) warns,
    naming the case, when ``h`` reaches a checked parameter's step."""
    cases = _validate_cases(cases)
    _check_reduction(reduction, softmin_beta)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be positive and finite")
    params = _parameter_vector(p)
    selected = tuple(range(params.size)) if indices is None else tuple(indices)
    if not selected or len(set(selected)) != len(selected) or any(
            i < 0 or i >= params.size for i in selected):
        raise ValueError("indices must be nonempty unique valid parameter indices")
    legs = []
    for case in cases:                      # every render fails before any solve
        rendered = {}
        for i in selected:
            for sign in (1, -1):
                q = params.copy()
                q[i] += sign * h
                rendered[(i, sign)] = _rendering(case, q)
        legs.append(rendered)
    quiet = [dataclasses.replace(c, run_kwargs=_fd_options(None, c.run_kwargs))
             for c in cases]
    adj = _multi_case(quiet, params, reduction, softmin_beta,
                      [bool(check_jacobian)] * len(cases))
    for case, result in zip(cases, adj.results):
        kinks = getattr(result, "kink_steps", None)
        if kinks is None:
            continue
        kinks = np.asarray(kinks, dtype=float).ravel()
        crossing = [i for i in selected if i < kinks.size and h >= kinks[i]]
        if crossing:
            warnings.warn(
                f"case {case.name!r}: h={h:g} reaches a kink of its rendering for "
                f"parameter(s) {crossing} (kink_steps {[float(kinks[i]) for i in crossing]}), "
                "so its difference there is not a derivative; take h below every case's "
                "kink_steps", UserWarning, stacklevel=caller_stacklevel())
    m, k = len(cases), len(selected)
    case_fd = np.empty((m, k))
    case_values = np.empty((m, k, 2))
    steps: Dict[str, dict] = {}
    for c, (case, rendered) in enumerate(zip(cases, legs)):
        if case.evaluator is None:
            fd, lengths, values = _central_differences(
                case.build_forward, case.objective, selected, h,
                lambda i, sign, rendered=rendered: rendered[(i, sign)],
                _fd_options(case.device, case.run_kwargs))
        else:
            fd, lengths, values = _evaluator_differences(quiet[c], params, selected, h)
        case_fd[c] = fd
        case_values[c] = np.asarray(values, dtype=float)
        density = getattr(adj.results[c], "density_gradient", None)
        steps[case.name] = {
            "forward": getattr(density, "forward_steps_run", None),
            "adjoint": getattr(density, "adjoint_steps_run", None),
            "legs": tuple(lengths)}
    weights = np.array([c.weight for c in cases], dtype=float)
    f_values, fd = [], np.empty(k)
    for j in range(k):
        plus = _reduce_values(case_values[:, j, 0].copy(), reduction, weights, softmin_beta,
                              symbol="J", unit="case")[0]
        minus = _reduce_values(case_values[:, j, 1].copy(), reduction, weights, softmin_beta,
                               symbol="J", unit="case")[0]
        f_values.append((plus, minus))
        fd[j] = (plus - minus) / (2 * h)
    g = adj.grad[list(selected)]
    gnorm, fnorm = np.linalg.norm(g), np.linalg.norm(fd)
    cosine = float(np.dot(g, fd) / (gnorm * fnorm)) if gnorm and fnorm else float("nan")
    ratio = float(gnorm / fnorm) if fnorm else float("nan")
    rel = float(np.linalg.norm(g - fd) / fnorm) if fnorm else float("nan")
    return MultiCaseFiniteDifferenceResult(
        indices=selected, h=float(h), adjoint_gradient=g, finite_difference_gradient=fd,
        cosine=cosine, norm_ratio=ratio, relative_l2=rel, value=adj.value,
        finite_difference_values=tuple(f_values), names=adj.names,
        case_values=adj.values.copy(), case_adjoint_gradients=adj.grads[:, list(selected)],
        case_finite_difference_gradients=case_fd, case_finite_difference_values=case_values,
        steps_run=steps, gradient=adj)


def optimize_multi_case(
    cases: Sequence[SimulationCase],
    p0: np.ndarray,
    *,
    reduction: Reduction = "mean",
    softmin_beta: float = 20.0,
    n_iters: int = 30,
    method: str = "lbfgs",
    step: float = 0.02,
    bounds: Optional[Tuple[float, float]] = None,
    maximize: bool = True,
    penalty: Optional[Callable[[np.ndarray], Tuple[float, np.ndarray]]] = None,
    callback: Optional[Callable[[int, MultiCaseGradientResult, np.ndarray], None]] = None,
    check_jacobian: bool = True,
    checkpoint: Optional[Union[str, os.PathLike]] = None,
) -> MultiCaseResult:
    """Adjoint shape optimization of a figure of merit over several
    simulations that share the parameters ``p``.

    Each evaluation is :func:`multi_case_value_and_gradient` (``reduction``
    and ``softmin_beta`` as there), two solves per case. The optimizer is
    that of :func:`optimize_parametric`: ``method`` ``"lbfgs"`` (default,
    SciPy L-BFGS-B, every evaluation one SciPy asks for, the first at
    ``p0``, scaled by ``|F|`` there) or ``"adam"`` (``step`` its largest
    change per parameter and iteration); ``bounds`` (lo, hi) box-constrains
    every parameter; ``maximize`` (default) or minimize. ``penalty(p)``
    returns a value and its gradient with respect to ``p`` and is applied
    once to ``p``, not per case: the merit is ``F - penalty`` when
    maximizing and ``F + penalty`` when minimizing, and the best evaluation
    is the one with the best merit. ``callback(k, result, p)`` is called
    after evaluation ``k`` (from 1) with its
    :class:`MultiCaseGradientResult`. Each case's no-solve Jacobian checks
    run on its first solved evaluation unless ``check_jacobian`` is False.
    A ``"softmin"`` reduction while minimizing, or ``"softmax"`` while
    maximizing, warns: the best case would drive the design. Cases are
    solved in turn, so a rendering that raises stops the run at its case,
    after the cases before it were solved (a ``checkpoint`` keeps those). A
    :class:`~photonhub.inverse_design.PolygonProfile` corner at
    ``bias_um=-dy`` raises once the bias closes a feature: keep every
    feature at least ``2 |dy|`` wide through the optimizer's ``bounds``.

    ``checkpoint`` names a file that makes the run survive a crash. Every
    case evaluation is appended to it as soon as it finishes (flushed to
    disk), keyed by the exact bytes of ``p``, the case's rendered density at
    ``p`` and a fingerprint of the case: its name, its design region
    (permittivities and cells), the solver input of its scene with an empty
    and with a full design (``build_forward`` of densities of all 0 and all
    1), its objective's settings, its evaluator, Jacobian mode, device and
    run settings. An evaluator's ``case_rendering`` and
    ``case_reference_scenes`` (see :class:`SimulationCase`) stand in for the
    density and those two scenes. An evaluator is read by name, code and default arguments,
    a ``functools.partial`` by its arguments too and a callable object (a
    class decorator included) by its fields (a dataclass's comparison
    fields) and the code of its class's methods; what a closure captures or
    an object keeps in private attributes is not read, nor is anything past
    50,000 items, and the run warns once when any part of a case's key
    holds such state (see :class:`SimulationCase`). A mode
    solved while a scene or objective is built can differ in its last bits
    with the linear-algebra (BLAS) thread count, so a resume on another host
    or thread setting may find no match and solve afresh under the warning
    below; it fails safe. To
    resume, call again with the same arguments. Both optimizers are
    deterministic and ``F`` and ``dF/dp`` are recomputed from the stored
    ``J_i`` and ``dJ_i/dp``, which the file holds exactly, so the run asks
    for the same points, gets the same answers without solving, and goes on
    from where it stopped; its histories equal an uninterrupted run's. A
    larger ``n_iters`` continues a finished run the same way. Weights, the
    reduction and the optimizer settings are not in the key, since they do
    not change a case's value: after changing them the stored evaluations
    still serve every point the new run asks for again. The key trusts that
    ``expand``, ``jacobian``, the objective's readout code, the SDK and the
    solver are unchanged; start a new file after changing any of them,
    versions included. The file's first line names the SDK version (with
    the git tree id of the SDK package, and ``-dirty`` for edits to it, when
    the SDK runs from a git checkout) and the solver (version and build) that
    started it, and a resume under another warns. A file whose evaluations
    match no case at ``p0`` warns that the scene changed and solves afresh;
    a last line cut short by a crash is dropped with a warning; a file that
    is not a checkpoint is refused and left as it is. A finished run
    replays from a read-only file; the file is opened for writing only
    before the first evaluation it does not hold. One process may write a
    file at a time: on macOS and Linux the run holds an exclusive lock on
    it until it returns or raises, and a second run on a locked file
    raises; on other systems the rule is the caller's to keep.
    """
    cases = _validate_cases(cases)
    _check_reduction(reduction, softmin_beta)
    if isinstance(reduction, str) and reduction in ("softmin", "softmax") and \
            (reduction == "softmin") != bool(maximize):
        best_case = "largest" if reduction == "softmax" else "smallest"
        warnings.warn(
            f"reduction={reduction!r} while {'maximizing' if maximize else 'minimizing'}: "
            f"the case with the {best_case} J dominates F, so the best case drives the "
            f"design; use {'softmin' if maximize else 'softmax'} for a worst case",
            UserWarning, stacklevel=caller_stacklevel())
    params0 = _parameter_vector(p0)
    sign = 1.0 if maximize else -1.0
    names = tuple(c.name for c in cases)
    cache = _Checkpoint(checkpoint, cases) if checkpoint is not None else None
    history: List[float] = []
    params_history: List[np.ndarray] = []
    grads: List[np.ndarray] = []
    penalties: List[float] = []
    case_history: Dict[str, List[float]] = {name: [] for name in names}
    case_grads: Dict[str, List[np.ndarray]] = {name: [] for name in names}
    served: List[Tuple[bool, ...]] = []
    checks = [bool(check_jacobian)] * len(cases)
    state = {"best": None, "merit": None, "p": params0.copy()}

    def fg(p):
        p = np.array(p, dtype=float)
        res = _multi_case(cases, p, reduction, softmin_beta, checks, cache)
        if cache is not None and not history:
            cache.warn_if_unmatched(res.from_checkpoint)
        merit, merit_grad = _penalized(p, res.value, res.grad, penalty, sign, penalties)
        history.append(res.value)
        params_history.append(p.copy())
        grads.append(res.grad.copy())
        for name, value, grad in zip(names, res.values, res.grads):
            case_history[name].append(float(value))
            case_grads[name].append(grad.copy())
        served.append(res.from_checkpoint)
        if state["best"] is None or sign * merit > sign * state["merit"]:
            state["best"], state["merit"], state["p"] = res, merit, p.copy()
        if callback is not None:
            callback(len(history), res, p.copy())
        return merit, merit_grad

    try:
        _descend(method, fg, params0, bounds, n_iters, step, maximize)
    finally:
        if cache is not None:
            cache.close()                   # releases the file's lock
    assert state["best"] is not None
    return MultiCaseResult(params=state["p"], history=history, params_history=params_history,
                           grads=grads, best=state["best"], names=names,
                           case_history=case_history, case_grads=case_grads,
                           penalty_history=penalties, from_checkpoint=served)


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

_CHECKPOINT_FORMAT = "photonhub-multi-case-checkpoint"
_CHECKPOINT_VERSION = 1
_DIGEST_DEPTH = 64
# Items one digest reads before it stops and notes the object as too large.
_DIGEST_BUDGET = 50_000


def _digest(obj, undigested: Optional[List[str]] = None) -> str:
    """A deterministic sha256 of an object's settings: dataclass comparison
    fields, pydantic models as JSON, arrays by dtype, shape and bytes, floats
    exactly, functions by qualified name, code and default arguments (not the
    state a closure captures) and the function they wrap, a callable
    object's fields with the code of its class's methods (base classes
    included), loggers by name and level, modules and other callables by
    qualified name. Caches kept in non-comparison dataclass fields and
    private attributes are left out, as is anything an object's identity
    alone tells apart. A reference back to an object on the current path (a
    cycle) is written as the distance to it, and a walk past
    ``_DIGEST_BUDGET`` items stops there. ``undigested``, when given,
    collects a description of each piece of state the digest could not
    read: a closure's captured variables, an object's private attributes,
    an object it cannot look into, nesting past its depth, a walk past its
    budget."""
    walk = _Digester(undigested)
    walk.feed(obj, 0)
    return walk.h.hexdigest()


class _Digester:
    """One walk of :func:`_digest`: the hash, the objects on the current path
    (by id, so a cycle back to one is a back-reference, while an object
    shared by two branches is read in both), the items read so far and the
    notes of what could not be read. A set's elements are read by walkers
    that share the path and the item count, each with its own hash."""

    def __init__(self, undigested: Optional[List[str]], parent: "Optional[_Digester]" = None):
        self.h = hashlib.sha256()
        self.undigested = undigested
        self.on_path: Dict[int, int] = {} if parent is None else parent.on_path
        self.count: List[int] = [0] if parent is None else parent.count

    def put(self, text: str) -> None:
        self.h.update(text.encode("utf-8") + b"\0")

    def note(self, text: str) -> None:
        if self.undigested is not None and text not in self.undigested:
            self.undigested.append(text)

    def feed(self, obj, depth: int) -> None:  # noqa: C901 - one branch per kind
        self.count[0] += 1
        if self.count[0] > _DIGEST_BUDGET:
            if self.count[0] == _DIGEST_BUDGET + 1:
                self.put("over budget")
                self.note(f"settings too large to read (over {_DIGEST_BUDGET} items)")
            return
        if depth > _DIGEST_DEPTH:
            self.put("deep")
            self.note(f"settings nested deeper than {_DIGEST_DEPTH} levels")
            return
        if obj is None or isinstance(obj, (bool, int, str)):
            self.put(f"{type(obj).__name__}:{obj!r}")
        elif isinstance(obj, float):
            self.put(f"float:{obj.hex()}")
        elif isinstance(obj, complex):
            self.put(f"complex:{obj.real.hex()},{obj.imag.hex()}")
        elif isinstance(obj, (bytes, bytearray)):
            self.put(f"{type(obj).__name__}:{len(obj)}")
            self.h.update(bytes(obj))
        elif isinstance(obj, enum.Enum):
            self.put(f"enum:{type(obj).__module__}.{type(obj).__qualname__}.{obj.name}")
        elif isinstance(obj, types.ModuleType):
            self.put(f"module:{obj.__name__}")
        elif isinstance(obj, logging.Logger):     # not its manager's every logger
            self.put(f"logger:{obj.name}:{obj.level}")
        elif isinstance(obj, np.dtype):
            self.put(f"dtype:{obj.str}")
        elif isinstance(obj, np.ndarray) and obj.dtype != object:
            a = np.ascontiguousarray(obj)
            self.put(f"ndarray:{a.dtype.str}:{a.shape}")
            self.h.update(a.tobytes())
        elif isinstance(obj, np.generic):
            self.feed(obj.item(), depth + 1)
        elif isinstance(obj, os.PathLike):
            self.put(f"path:{os.fspath(obj)}")
        elif hasattr(obj, "model_dump_json") and hasattr(type(obj), "model_fields"):
            self.put(f"model:{type(obj).__module__}.{type(obj).__qualname__}")
            self.put(obj.model_dump_json())
        elif isinstance(obj, types.CodeType):
            self.put(f"code:{obj.co_name}")
            self.h.update(obj.co_code)
            self.feed(obj.co_consts, depth + 1)
            self.feed(obj.co_names, depth + 1)
        else:
            key = id(obj)
            if key in self.on_path:              # a cycle: where it points back to
                self.put(f"cycle:{depth - self.on_path[key]}")
                return
            self.on_path[key] = depth
            try:
                self._container(obj, depth)
            finally:
                del self.on_path[key]

    def _container(self, obj, depth: int) -> None:  # noqa: C901 - one branch per kind
        feed = functools.partial(self.feed, depth=depth + 1)
        if isinstance(obj, np.ndarray):          # an object array
            self.put(f"ndarray:{obj.dtype.str}:{obj.shape}")
            for item in obj.ravel():
                feed(item)
        elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            self.put(f"dataclass:{type(obj).__module__}.{type(obj).__qualname__}")
            for f in dataclasses.fields(obj):
                if f.compare:
                    self.put(f.name)
                    feed(getattr(obj, f.name))
            self._class_code(obj, depth)
        elif isinstance(obj, (list, tuple)):
            self.put(f"{type(obj).__name__}:{len(obj)}")
            for item in obj:
                feed(item)
        elif isinstance(obj, dict):
            self.put(f"dict:{len(obj)}")
            for key in sorted(obj, key=repr):
                feed(key)
                feed(obj[key])
        elif isinstance(obj, (set, frozenset)):
            self.put(f"set:{len(obj)}")
            parts = []
            for item in obj:
                walk = _Digester(self.undigested, parent=self)
                walk.feed(item, depth + 1)
                parts.append(walk.h.hexdigest())
            for part in sorted(parts):
                self.put(part)
        elif isinstance(obj, functools.partial):
            self.put("partial")
            feed(obj.func)
            feed(obj.args)
            feed(obj.keywords)
        elif inspect.ismethod(obj):
            self.put("method")
            feed(obj.__func__)
            feed(obj.__self__)
        elif isinstance(obj, types.FunctionType):
            self.put(f"function:{obj.__module__}.{obj.__qualname__}")
            feed(obj.__code__)
            feed(obj.__defaults__)
            feed(obj.__kwdefaults__)
            wrapped = obj.__dict__.get("__wrapped__")
            if wrapped is not None:              # functools.wraps
                self.put("__wrapped__")
                feed(wrapped)
            captured = []
            for name, cell in zip(obj.__code__.co_freevars, obj.__closure__ or ()):
                try:
                    content = cell.cell_contents
                except ValueError:               # an empty cell
                    content = None
                # super()'s __class__ cell holds no state, and a wrapped
                # function is read above.
                if name != "__class__" and not (wrapped is not None and content is wrapped):
                    captured.append(name)
            if captured:
                self.note(f"the variables {obj.__qualname__} captures from its enclosing "
                          f"function ({', '.join(captured)})")
        elif isinstance(obj, type) or (callable(obj) and hasattr(obj, "__qualname__")
                                       and _python_call(type(obj)) is None):
            # Classes, built-in functions and methods, ufuncs: their name. An
            # instance of a class with a Python __call__ that carries a
            # __qualname__ (functools.update_wrapper copies one) is an object.
            self.put(f"callable:{getattr(obj, '__module__', '')}.{obj.__qualname__}")
            wrapped = getattr(obj, "__wrapped__", None)
            if wrapped is not None:              # functools.lru_cache and the like
                self.put("__wrapped__")
                feed(wrapped)
            owner = getattr(obj, "__self__", None)
            if owner is not None and not isinstance(owner, (type, types.ModuleType)):
                self.note(f"the {type(owner).__qualname__} object {obj.__qualname__} is "
                          "bound to")
        elif hasattr(obj, "__dict__") or _slot_names(type(obj)):
            self.put(f"object:{type(obj).__module__}.{type(obj).__qualname__}")
            state = dict(vars(obj)) if hasattr(obj, "__dict__") else {}
            for name in _slot_names(type(obj)):
                if hasattr(obj, name):
                    state[name] = getattr(obj, name)
            wrapped = state.pop("__wrapped__", None)
            for name in functools.WRAPPER_ASSIGNMENTS:   # names and documentation
                state.pop(name, None)
            # A private attribute holding the wrapped function is read below.
            hidden = sorted(name for name in state if name.startswith("_")
                            and not (wrapped is not None and state[name] is wrapped))
            for name in sorted(state):
                if not name.startswith("_"):
                    self.put(name)
                    feed(state[name])
            if wrapped is not None:              # functools.update_wrapper
                self.put("__wrapped__")
                feed(wrapped)
            if hidden:
                self.note(f"the private attributes of a {type(obj).__qualname__} "
                          f"({', '.join(hidden)})")
            self._class_code(obj, depth)
        else:
            text = repr(obj)
            if " at 0x" in text:                 # an identity, not settings
                self.put(f"opaque:{type(obj).__module__}.{type(obj).__qualname__}")
                self.note(f"a {type(obj).__qualname__} object")
            else:
                self.put(f"repr:{type(obj).__module__}.{type(obj).__qualname__}:{text}")

    def _class_code(self, obj, depth: int) -> None:
        """For a callable object, the code of every method its class and its
        bases define in Python: ``__call__``, the helpers it calls on
        ``self`` and the ``__call__`` a ``super()`` call reaches (other
        special methods, such as a dataclass's generated ones, left out)."""
        if _python_call(type(obj)) is None:
            return
        for klass in type(obj).__mro__:
            if klass.__module__ == "builtins":
                continue
            for name in sorted(klass.__dict__):
                if name.startswith("__") and name.endswith("__") and name != "__call__":
                    continue
                for function in _method_functions(klass.__dict__[name]):
                    self.put(f"method:{klass.__qualname__}.{name}")
                    self.feed(function, depth + 1)


def _python_call(klass) -> Optional[types.FunctionType]:
    """The Python function behind a class's ``__call__``, or None when the
    class has none or a built-in one."""
    for base in klass.__mro__:
        if "__call__" in base.__dict__:
            functions = _method_functions(base.__dict__["__call__"])
            return functions[0] if functions else None
    return None


def _method_functions(attribute) -> List[types.FunctionType]:
    """The Python functions behind a class attribute: a function, a static
    or class method's function, a property's accessors."""
    if isinstance(attribute, (staticmethod, classmethod)):
        attribute = attribute.__func__
    if isinstance(attribute, property):
        return [f for f in (attribute.fget, attribute.fset, attribute.fdel)
                if isinstance(f, types.FunctionType)]
    return [attribute] if isinstance(attribute, types.FunctionType) else []


def _slot_names(klass) -> Tuple[str, ...]:
    """Every ``__slots__`` name a class and its bases declare."""
    names: List[str] = []
    for base in klass.__mro__:
        slots = base.__dict__.get("__slots__", ())
        for name in ((slots,) if isinstance(slots, str) else slots):
            if name not in ("__dict__", "__weakref__") and name not in names:
                names.append(name)
    return tuple(names)


def _case_fingerprint(case: SimulationCase, undigested: Optional[List[str]] = None) -> str:
    """What decides a case's value and gradient at a given rendering, apart
    from the rendering code itself; see :func:`optimize_multi_case`.
    ``undigested`` collects what of the case's settings the digests cannot
    read, each prefixed with the part it is in."""
    from .components import Simulation
    from .spec_hash import spec_sha256

    def digest(part: str, obj) -> str:
        notes: List[str] = []
        value = _digest(obj, notes)
        if undigested is not None:
            for text in notes:
                if f"{part}: {text}" not in undigested:
                    undigested.append(f"{part}: {text}")
        return value

    scenes = None
    reference = _hook(case, "case_reference_scenes")
    if reference is not None and case.build_forward is not None:
        try:
            built = tuple(reference(case.build_forward))
        except Exception as exc:  # noqa: BLE001 - re-raised with the reason
            raise ValueError(
                f"case {case.name!r}: the checkpoint fingerprints the scene as the "
                "evaluator's case_reference_scenes(build_forward), which failed") from exc
        scenes = [spec_sha256(sim) if isinstance(sim, Simulation) else digest("scene", sim)
                  for sim in built]
    elif case.build_forward is not None:
        scenes = []
        for fill in (0.0, 1.0):              # the empty and the full design
            try:
                sim = case.build_forward(np.full(case.region.shape, fill))
            except Exception as exc:  # noqa: BLE001 - re-raised with the reason
                raise ValueError(
                    f"case {case.name!r}: the checkpoint fingerprints the scene as "
                    f"build_forward of a density of all {fill:g}, which failed") from exc
            scenes.append(spec_sha256(sim) if isinstance(sim, Simulation)
                          else digest("scene", sim))
    run_kwargs = {k: v for k, v in (case.run_kwargs or {}).items()
                  if k not in ("quiet", "output_dir")}
    description = {
        "name": case.name,
        "scene": scenes,
        "region": digest("region", case.region),
        "objective": digest("objective", case.objective),
        "evaluator": ("default" if case.evaluator is None
                      else digest("evaluator", case.evaluator)),
        "jacobian": ("supplied" if case.jacobian is not None
                     else f"central difference of expand, fd_step={float(case.fd_step).hex()}"),
        "device": case.device,
        "run_kwargs": digest("run settings", run_kwargs),
    }
    return hashlib.sha256(json.dumps(description, sort_keys=True).encode()).hexdigest()


def _sdk_stamp(package: Optional[Path] = None) -> str:
    """The SDK version, with the git tree id of the package directory (12
    characters, ``-dirty`` when its files differ from it) when the package
    is the ``photonhub/photonhub`` directory of a git checkout, where the
    version string alone does not change with the code. The tree id moves
    only with the SDK's own files, not with every commit of the checkout."""
    import subprocess

    from . import __version__
    from .runners.phsolver import _solver_subprocess_env

    package = Path(__file__).resolve().parent if package is None else Path(package).resolve()
    env = {k: v for k, v in _solver_subprocess_env().items() if not k.startswith("GIT_")}
    env["GIT_OPTIONAL_LOCKS"] = "0"                  # a status that never writes the index

    def git(*args: str, cwd: Path) -> str:
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                              text=True, timeout=10, env=env).stdout.strip()

    try:
        top = Path(git("rev-parse", "--show-toplevel", cwd=package)).resolve()
        if top / "photonhub" / "photonhub" != package:
            return __version__                       # an installed copy inside some repository
        tree = git("rev-parse", "HEAD:photonhub/photonhub", cwd=top)
        changed = git("status", "--porcelain", "--", "photonhub/photonhub", cwd=top)
    except (OSError, ValueError, subprocess.SubprocessError):
        return __version__
    return f"{__version__} tree:{tree[:12]}{'-dirty' if changed else ''}"


def _software(cases: Tuple[SimulationCase, ...]) -> dict:
    """The SDK stamp and the solvers the cases' runs would find, each as
    ``"<version> <build>"`` from its ``info``, for the checkpoint header."""
    from .runners.phsolver import _solver_info, find_solver

    stamps: List[str] = []
    for path in dict.fromkeys((c.run_kwargs or {}).get("solver_path") for c in cases):
        try:
            solver = find_solver(path)
        except Exception:  # noqa: BLE001 - the run itself reports a bad solver
            continue
        info = _solver_info(solver) if solver is not None else None
        if info:
            stamp = f"{info.get('version')} {info.get('git_sha')}"
            if stamp not in stamps:
                stamps.append(stamp)
    return {"photonhub": _sdk_stamp(), "solver": stamps}


class _Checkpoint:
    """The evaluations of one multi-case optimization on disk (JSON lines),
    with the file locked against a second writer while the run lasts. The
    lock is taken on a read handle, so a read-only file still replays; the
    file is opened for appending only before the first new evaluation."""

    def __init__(self, path, cases: Tuple[SimulationCase, ...]):
        self.path = Path(path)
        undigested: Dict[str, List[str]] = {}
        self.fingerprints = []
        for case in cases:
            notes: List[str] = []
            self.fingerprints.append(_case_fingerprint(case, notes))
            if notes:
                undigested[case.name] = notes
        if undigested:
            self._warn_undigested(undigested)
        self.software = _software(cases)
        self.records: Dict[str, Tuple[float, np.ndarray]] = {}
        self._writer = None
        self._truncate_to: Optional[int] = None   # applied when writing starts
        self._new_header: Optional[dict] = None   # written when writing starts
        self._handle = self._lock()
        try:
            self._load()
        except BaseException:
            self.close()
            raise
        self.loaded = len(self.records)

    def _lock(self):
        """A handle holding an exclusive lock where ``fcntl`` is, opened for
        reading and writing (an NFS client emulates ``flock`` with POSIX
        locks, which need a writable descriptor for an exclusive lock), or
        for reading only when the file cannot be written, so a finished run
        still replays. The file is created empty when missing; nothing in it
        is changed."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        writable = True
        try:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
                raise
            fd = os.open(self.path, os.O_RDONLY)  # a read-only file still replays
            writable = False
        handle = os.fdopen(fd, "rb")
        if fcntl is None:                    # pragma: no cover - Windows
            return handle
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                handle.close()
                raise RuntimeError(
                    f"checkpoint {self.path} is in use: another run holds its lock. One "
                    "process may write a checkpoint at a time; wait for that run to end "
                    "or give this one another file") from exc
            if writable:                     # a read-only file is never written
                try:
                    warnings.warn(
                        f"checkpoint {self.path}: its file system does not lock files "
                        f"({exc.strerror}); make sure no other run writes it",
                        UserWarning, stacklevel=caller_stacklevel())
                except BaseException:        # the warning raised as an error
                    handle.close()
                    raise
        return handle

    def close(self) -> None:
        writer, self._writer = self._writer, None
        if writer is not None:
            writer.close()
        handle, self._handle = self._handle, None
        if handle is not None:
            handle.close()                   # the last descriptor releases the lock

    def _warn_undigested(self, undigested: Dict[str, List[str]]) -> None:
        names = ", ".join(repr(name) for name in undigested)
        what = list(dict.fromkeys(note for notes in undigested.values() for note in notes))
        warnings.warn(
            f"checkpoint {self.path}: the key cannot read all the settings of case "
            f"{names}: {'; '.join(what)}. A change there would be served the stored "
            "results; pass an evaluator's settings through functools.partial or as "
            "fields of a dataclass (counters and caches in fields with compare=False), "
            "keep settings small, or start a new file after changing them",
            UserWarning, stacklevel=caller_stacklevel())

    def _load(self) -> None:  # noqa: C901 - one check per way a file can be
        header = {"format": _CHECKPOINT_FORMAT, "version": _CHECKPOINT_VERSION,
                  **self.software}
        data = self.path.read_bytes()
        if not data:
            self._new_header = header
            return
        # The header first: a file that is not a checkpoint is refused untouched.
        newline = data.find(b"\n")
        try:
            first = json.loads(data[:newline] if newline >= 0 else data)
        except ValueError:                   # JSON and UTF-8 errors alike
            first = None
        if not isinstance(first, dict) or first.get("format") != _CHECKPOINT_FORMAT:
            raise ValueError(f"{self.path} is not a multi-case checkpoint; it is left as "
                             "it is (pass a new file name)")
        if first.get("version") != _CHECKPOINT_VERSION:
            raise ValueError(f"checkpoint {self.path} has version {first.get('version')!r}; "
                             f"this SDK reads version {_CHECKPOINT_VERSION}")
        end = data.rfind(b"\n") + 1
        if newline >= 0 and end < len(data):
            warnings.warn(
                f"checkpoint {self.path}: its last line is incomplete (cut short by a "
                "crash while it was written) and is dropped; that evaluation is solved "
                "again", UserWarning, stacklevel=caller_stacklevel())
            self._truncate_to = end
        lines = data[:end].decode("utf-8").splitlines() if newline >= 0 else []
        for number, line in enumerate(lines[1:], start=2):
            try:
                record = json.loads(line)
                key = record["key"]
                value = float(record["value"])
                grad = np.asarray(record["grad"], dtype=float)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"checkpoint {self.path}, line {number}, is not an "
                                 "evaluation record") from exc
            self.records[key] = (value, grad)
        written = {key: first.get(key) for key in self.software}
        if not self.records:
            if written != self.software or newline < 0:
                self._truncate_to, self._new_header = 0, header   # only a header: renew it
            return
        if written != self.software:
            def describe(software):
                solvers = software.get("solver") or ["none found"]
                return (f"photonhub {software.get('photonhub')} with solver "
                        f"{', '.join(str(s) for s in solvers)}")
            warnings.warn(
                f"checkpoint {self.path} was started by {describe(written)}; this run "
                f"has {describe(self.software)}. Stored evaluations that match these "
                "cases are served as they are; start a new file if the change can move "
                "a result", UserWarning, stacklevel=caller_stacklevel())

    def prepare_write(self) -> None:
        """Open the file for appending (before a solve, so a file that cannot
        be written fails before the work), applying a pending truncation of a
        cut-short line and a pending header."""
        if self._writer is not None:
            return
        writer = open(self.path, "ab")
        if self._truncate_to is not None:
            writer.truncate(self._truncate_to)
            writer.flush()
            os.fsync(writer.fileno())
        self._writer = writer
        if self._new_header is not None:
            self._append(self._new_header)
        self._truncate_to = self._new_header = None

    def _append(self, record: dict) -> None:
        self.prepare_write()
        self._writer.write((json.dumps(record, allow_nan=True) + "\n").encode("utf-8"))
        self._writer.flush()
        os.fsync(self._writer.fileno())

    def key(self, index: int, case: SimulationCase, params: np.ndarray) -> str:
        rho = np.ascontiguousarray(_rendering(case, params), dtype=float)
        h = hashlib.sha256(self.fingerprints[index].encode())
        h.update(np.ascontiguousarray(params, dtype=float).tobytes())
        h.update(rho.tobytes())
        return h.hexdigest()

    def lookup(self, key: str, n: int) -> Optional[Tuple[float, np.ndarray]]:
        hit = self.records.get(key)
        if hit is None or hit[1].shape != (n,):
            return None
        return hit[0], hit[1].copy()

    def store(self, key: str, case: SimulationCase, params: np.ndarray, value: float,
              grad: np.ndarray, result) -> None:
        density = getattr(result, "density_gradient", None)
        self._append({
            "key": key, "case": case.name, "p": [float(v) for v in params],
            "value": float(value), "grad": [float(v) for v in grad],
            "forward_steps_run": getattr(density, "forward_steps_run", None),
            "adjoint_steps_run": getattr(density, "adjoint_steps_run", None),
            "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        self.records[key] = (float(value), np.array(grad, dtype=float))

    def warn_if_unmatched(self, served: Tuple[bool, ...]) -> None:
        if self.loaded and not any(served):
            warnings.warn(
                f"checkpoint {self.path} holds {self.loaded} evaluations, none of them of "
                "these cases at p0: a case's scene, objective, rendering or run settings "
                "changed since it was written, so the run solves afresh (the file keeps "
                "both)", UserWarning, stacklevel=caller_stacklevel())
