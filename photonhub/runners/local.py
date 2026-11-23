"""Run phsolver as a local subprocess.

The solver streams JSON-lines events on stdout, e.g.
``{"event": "progress", "step": 100, ...}`` and on failure
``{"event": "error", "reason": "divergence"}``. A host setup longer than 15 s
also reports ``{"event": "setup_progress", "stage": "materials",
"done_units": ..., "total_units": ..., "percent": ..., "eta_s": ...}`` before
the first step. Readers dispatch on ``"event"`` and skip kinds they do not
know. Outputs land in the output directory as monitor binaries plus
``manifest.json`` (photonhub.data).
"""

import json
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Callable, Optional, Union

from pydantic_core import to_json

from .._compat import caller_stacklevel
from ..capabilities import (check_device_support, engine_capabilities,
                            omit_unsupported_dft_shutoff, selects_gpu,
                            warn_implicit_dft_shutoff_unsupported)
from ..components import Simulation
from ..components.frame import write_client_state
from ..data import RunResult
from .phsolver import (
    SolverRunError,
    find_solver,
    phsolver_run_cmd,
    run_phsolver,
)
from .progress import default_renderer
from .._compat import caller_stacklevel

# The phsolver process layer (discovery, command grammar, subprocess + event
# contract) lives in .phsolver, shared with the cloud executor. SolverRunError
# and find_solver are re-exported here so the established imports
# `from photonhub.runners.local import SolverRunError / find_solver` keep working.
# The --device grammar (incl. multi-GPU gpu:all / gpu:N,M,...) lives in
# .phsolver.device_args, the single definition shared with the cloud executor.
__all__ = ["run_local", "find_solver", "SolverRunError"]


def _execution_wire_json(sim: Simulation, device, capabilities: Optional[dict]):
    """Return the exact target-aware spec bytes and effective DFT tolerance.

    Workbench seals these bytes before dispatch; run_local writes the same bytes
    to sim.json so the manifest's input hash matches that immutable request.
    """
    wire = sim.to_wire_dict()
    supported = bool(capabilities and
                     "dft_shutoff" in capabilities.get("features", ()))
    has_frequency_monitor = any(
        m.type in ("field_dft", "flux") for m in sim.monitors)
    if selects_gpu(device) or not supported:
        if (sim.run.dft_shutoff is None and sim.run.shutoff > 0 and
                has_frequency_monitor):
            warn_implicit_dft_shutoff_unsupported(
                "GPU solver" if selects_gpu(device) else "CPU solver")
        omit_unsupported_dft_shutoff(
            wire, "GPU solver" if selects_gpu(device) else "CPU solver")
    check_device_support(wire, device)
    effective_dft_shutoff = 0.0
    if not selects_gpu(device):
        requested = sim.run.dft_shutoff
        if ((requested is not None and requested > 0) or
                (requested is None and has_frequency_monitor and
                 sim.run.shutoff > 0)):
            if supported and has_frequency_monitor:
                effective_dft_shutoff = (
                    requested if requested is not None else 1.0e-4)
                wire["run"]["dft_shutoff"] = effective_dft_shutoff
    # Match Simulation.to_wire_json's number spelling exactly. The Workbench
    # ledger seals these bytes before the solver writes its own sim.json.
    return to_json(wire, indent=2).decode("utf-8"), effective_dft_shutoff


class _DecayTrail:
    """Watch the engine's JSON-lines events for a field-decay PLATEAU.

    A pulsed current whose spectrum has nonzero DC content (e.g. a PointDipole
    GaussianPulse with fwidth >~ 0.25*freq0) deposits net charge on its source
    cells; the resulting static field is not a wave, no PML drains it on run
    timescales, and it anchors the engine's auto-shutoff energy-decay
    ratio at a level that can sit orders of magnitude above ``run.shutoff``
    (measured: fwidth = 0.3*f0 pins decay at ~1.2e-2 vs the 1e-5 default,
    and the run silently rides its full step cap, ~25x the physical duration).
    Perfectly trapped modes (periodic/PEC scenes, quasi-2D) produce the same
    flat trace, and from the scalar energy alone the two cannot be told
    apart, so the ENGINE must not stop early on its own, but the user
    deserves to know their cap-length run was flat. This advisory is
    diagnosis-only: it changes no run semantics."""

    # A trace is "flat" when the decay improved by less than 1 % across the
    # trailing half of the post-source progress checks, with at least 20 such
    # checks — thousands of steps at every progress cadence, far beyond any
    # transient dip.
    MIN_CHECKS = 20
    IMPROVE = 0.01

    def __init__(self):
        self.shutoff = None
        self.decays = []
        self.done = None

    def feed(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "start":
            self.shutoff = event.get("shutoff")
        elif kind == "progress":
            d = event.get("field_decay")
            if d is not None and event.get("phase") == "ringdown":
                self.decays.append(float(d))
        elif kind == "done":
            self.done = event

    def plateau_advisory(self):
        if not self.done or self.done.get("shut_off"):
            return None
        shutoff = self.shutoff or 0.0
        if shutoff <= 0.0:
            return None          # auto-shutoff disabled: cap runs are asked-for
        if len(self.decays) < self.MIN_CHECKS:
            return None
        tail = self.decays[len(self.decays) // 2:]
        first, last = tail[0], tail[-1]
        if not (last > 10.0 * shutoff and first > 0.0):
            return None
        if last < (1.0 - self.IMPROVE) * first:
            return None          # still draining; the cap was simply short
        return (
            f"the field decay plateaued at {last:.2e} and never reached "
            f"run.shutoff = {shutoff:g}, so the run used its full step cap "
            f"({self.done.get('steps_run')} steps). Likely causes: a static "
            "charge residue from a broadband source (narrow the pulse, e.g. "
            "fwidth <= 0.2*freq0) or a trapped/lossless mode (set an explicit "
            "run_time_s / n_steps, or shutoff=0 to silence this).")


def _describe_dft_hold(hold: dict) -> str:
    """Format a cap hold in raw accumulator units, including uncertainty."""
    threshold = hold["threshold"]
    tail = hold.get("estimated_tail")
    if hold.get("unresolved") or tail is None:
        estimate = "unresolved"
        ratio = ""
    else:
        estimate = f"{tail:.3g}"
        ratio = (f" (tail/threshold {tail / threshold:.3g})" if threshold > 0
                 else " (tail/threshold undefined)")
    held = (f"monitor {hold['monitor']} at {hold['frequency_hz']:.9g} Hz: "
            f"estimated tail {estimate} against threshold {threshold:.3g}"
            f"{ratio}")
    # Counts are (monitor, frequency) pairs over every guarded monitor. The
    # named frequency is only the one furthest from its threshold.
    unsettled, included = hold.get("unsettled_bins"), hold.get("included_bins")
    if unsettled is not None and included:
        if unsettled:
            held = (f"{unsettled} of {included} monitor frequencies were still "
                    f"settling; the furthest was {held}")
        else:
            held = (f"all {included} monitor frequencies had settled at the "
                    "last check, but a stop needs two consecutive settled "
                    f"checks and the energy rule; the closest was {held}")
    return held


def run_local(
    sim: Simulation,
    output_dir: Union[str, Path, None] = None,
    solver_path: Union[str, Path, None] = None,
    progress: Optional[Callable[[dict], None]] = None,
    timeout: Optional[float] = None,
    device: Union[str, None] = None,
    quiet: bool = False,
    log_file: Union[str, Path, None] = None,
    cancel_event: Optional[threading.Event] = None,
    allow_sources_in_boundary: bool = False,
) -> RunResult:
    """Run ``phsolver run sim.json --output <dir>`` and load the results.

    ``progress`` (if given) receives every parsed JSON-lines event dict as it
    arrives, and takes over the human surface. When ``progress`` is ``None`` a
    default live status line (field decay vs. the shutoff threshold, phase,
    stability, throughput, ETA) is rendered to stderr; pass ``quiet=True`` to
    silence it. Either way the child runs with ``--progress none`` so Python is
    the only thing drawing the status line.
    ``log_file`` (if given) is forwarded to ``phsolver --log-file`` so the engine
    mirrors the full JSON-lines event stream (start, setup_progress during a
    long host setup, progress, done or error: field decay, phase, stability,
    throughput) to that path *as it runs*. The engine
    writes it directly, so the record survives even if this process is killed or
    crashes; it is independent of ``progress``/``quiet``. The parent directory is
    created if needed.
    ``timeout`` (seconds) kills the solver and raises. Outputs go to
    ``output_dir`` (created if needed) or a fresh persistent temp directory.
    ``device`` selects the backend, ``"cpu"`` (default when ``None``), ``"gpu"``,
    ``"gpu:N"``, ``"gpu:all"``, or ``"gpu:N,M,..."`` (multi-GPU z-decomposition);
    it is passed to ``phsolver
    --device``. Selection is vendor-neutral: ``"gpu"`` runs on whichever GPU the
    ``phsolver`` binary was built for, so switching hardware is a matter of
    pointing ``$PHOTONHUB_SOLVER`` at the matching build. GPU↔CPU equivalence
    follows per-feature tolerances (``ModeSource`` included), not a
    blanket bit-exact guarantee. Hardware records are dated snapshots: the then-current
    suite passed 29/29 on a workstation GPU on 2026-06-27 and 47/47 on a
    data-center GPU on 2026-07-12. Those counts do not attest a newer source
    inventory; current refresh status is tracked in the internal GPU
    verification records. CI compiles both GPU paths; hardware equivalence needs
    the GPU-equivalence workflow or a GPU box.
    ``cancel_event`` is an optional :class:`threading.Event`; setting it
    terminates the solver subprocess and raises :class:`SolverRunError`.  It is
    used by interactive callers such as the desktop Stop button.
    A simulation that fails :meth:`Simulation.check_runnable` is refused
    before anything starts, a source inside the PML or absorber layers
    included. ``allow_sources_in_boundary=True`` runs such a source anyway
    and warns once per logical source instead: the recorded spectra are
    physically meaningless, so it is for boundary diagnostics only.
    """
    sim.check_runnable(allow_sources_in_boundary=allow_sources_in_boundary)
    # Refuse a GPU target the engine would throw SpecError on anyway. Ahead of
    # solver discovery on purpose: the spec is wrong for this device whether or
    # not an engine is installed, so the answer must not depend on the machine.
    preflight_wire = sim.to_wire_dict()
    preflight_wire["run"].pop("dft_shutoff", None)
    check_device_support(preflight_wire, device)

    solver = find_solver(solver_path)
    if solver is None:
        from ..cloud import config as cloud_config
        if cloud_config._NOTEBOOK_WORKER_MODE:
            raise SolverRunError(
                "The Workbench notebook worker cannot launch the bundled solver. "
                "Use wb.run() for a local run from a cell, or pass a separate "
                "solver_path to the SDK local runner.")
        raise SolverRunError(
            "phsolver engine binary not found. Local runs need the engine; "
            "pip installs the Python client only. Either run on the cloud "
            "instead (ph.cloud.run_quoted(sim, solver='<full commit>', "
            "max_usd=...) needs no local engine when it names the solver "
            "build), or point this client at an installed engine: pass "
            "solver_path=, set $PHOTONHUB_SOLVER, record it with "
            "`photonhub install-solver --archive <file> --sha256 <digest>` "
            "or `photonhub link-solver <path>`, or put phsolver on PATH; "
            "`photonhub which-solver` shows what this client finds. The "
            "standalone headless solver archive ships for macOS 14 or later "
            "on Apple Silicon and Linux x86-64, by invitation "
            "(https://leapfield.ai/docs/get-started/headless-solver/). There "
            "is no public signup. Request an invitation at "
            "https://leapfield.ai/#request."
        )

    for report in sim.sources_in_boundary_layers():
        warnings.warn(f"{report} It runs because allow_sources_in_boundary=True.",
                      stacklevel=caller_stacklevel())

    out_dir = Path(output_dir) if output_dir is not None else Path(
        tempfile.mkdtemp(prefix="photonhub-"))
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / "sim.json"
    # to_wire_json (not a raw model_dump_json) so the canonical wire rules
    # apply — notably the omission of an unset pml_num_layers, which keeps
    # Phase-0-style specs consumable by schema-1.0 phsolver binaries.
    needs_caps = (not selects_gpu(device) and
                  ((sim.run.dft_shutoff or 0) > 0 or
                   (sim.run.dft_shutoff is None and sim.run.shutoff > 0 and
                    any(m.type in ("field_dft", "flux")
                        for m in sim.monitors))))
    caps = engine_capabilities(solver) if needs_caps else None
    wire_json, effective_dft_shutoff = _execution_wire_json(sim, device, caps)
    spec_path.write_text(wire_json + "\n", encoding="utf-8")
    # What the wire does not carry (a fitted domain's origin, a symmetry fold,
    # declared ports), so RunResult(out_dir) later reads like this run's result;
    # also clears a record an earlier run left in a reused directory.
    write_client_state(sim, spec_path, wire=json.loads(wire_json))

    log_path = None
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = phsolver_run_cmd(solver, spec_path, out_dir, device, log_file=log_path)

    # Stream events through the shared phsolver runner — the single source of
    # truth for the subprocess + wire-event + error/timeout contract (also used
    # by the cloud executor). A caller-supplied progress callback owns the human
    # surface; otherwise render a default live status line unless silenced. The
    # child runs --progress none regardless, so Python is the only human surface.
    renderer = default_renderer() if (progress is None and not quiet) else None
    decay_trail = _DecayTrail()

    def _on_event(event: dict) -> None:
        decay_trail.feed(event)
        if progress is not None:
            progress(event)
        elif renderer is not None:
            renderer(event)

    done = run_phsolver(cmd, on_event=_on_event, timeout=timeout,
                        cancel_event=cancel_event) or {}
    advisory = decay_trail.plateau_advisory()
    if advisory:
        warnings.warn(advisory, stacklevel=caller_stacklevel())
    cap = getattr(sim, "_run_transits", None)
    if sim.run.shutoff and not done.get("shut_off", True):
        decay = done.get("field_decay")
        if effective_dft_shutoff:
            hold = done.get("dft_hold") or {}
            if hold:
                held = _describe_dft_hold(hold)
            else:
                held = "no included frequency has a resolved tail estimate"
            length = (f"{cap:g} transits" if cap is not None else
                      f"{sim.run.n_steps} steps" if sim.run.n_steps is not None else
                      "the requested duration")
            energy = ("had already passed" if done.get("energy_rule_passed_at_cap")
                      else "had not passed")
            warnings.warn(
                f"the run reached its cap of {length} with dft_shutoff "
                f"{effective_dft_shutoff:g}; {held}. The energy rule {energy}. "
                "The spectra may carry a tail. Increase transits or run_time_s "
                "or n_steps, or choose dft_shutoff=1e-3 or 0.",
                stacklevel=caller_stacklevel())
        elif cap is not None:
            left = f"{float(decay):.1e} of its peak energy" if decay is not None else "above the shutoff"
            warnings.warn(
                f"the run reached its cap of {cap:g} transits with the field still at {left} "
                f"(shutoff {sim.run.shutoff:g}); the spectra may carry the tail. Raise "
                "run=RunSpec(transits=...) or give run_time_s for a device that rings this long.",
                stacklevel=caller_stacklevel())

    # "Solver lies" guard: a clean exit with a missing/malformed manifest or
    # .bin is still a solver failure — surface it as SolverRunError so callers
    # have a single exception surface, not a raw FileNotFoundError/ValueError.
    try:
        return RunResult(out_dir, simulation=sim)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        raise SolverRunError(
            f"phsolver exited cleanly but its outputs are unreadable: {e}") from e
