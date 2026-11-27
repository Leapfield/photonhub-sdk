"""The live status a blocking cloud wait draws on stderr.

``ph.cloud.run``, ``run_quoted`` and ``resume`` show it unless the caller
passes ``progress=`` (which then owns the display) or ``quiet=True``. It says
which job was submitted, for which simulation (its ID,
``ph.spec_sha256(sim)[:12]``, with its grid and step count when known), what
state the service reports and for how long, the solver's step progress when
the service forwards it with an ETA this client estimates from the step rate,
the download, and how the wait ended. Every line of a log or a pipe names the
job, so a log of several jobs reads unambiguously; the line redrawn in place
leaves the ID to the header above it. A display failure never fails the
wait: the job is paid for, so any error in here only turns the display off.

It draws only while a caller waits: ``run`` and ``run_quoted`` wait from the
submission on; a resumed handle draws while its ``result()`` blocks, and when
``result()`` gives up (its ``timeout`` or an interrupt) it prints a closing
line and draws nothing more until ``result()`` is called again.

Where it draws decides how, as for a local run
(:class:`~photonhub.runners.progress.LiveLine`):

- a terminal, or a Jupyter kernel: one line, redrawn in place with a
  carriage return and padded with spaces over a longer line before it; in a
  terminal it is cut to the terminal's width.
- anything else (a pipe, a log file): one line per change of state, and at
  most one heartbeat line every :data:`HEARTBEAT_S` seconds in between, so a
  log is not flooded by every poll.

It never names the GPU model or its maker, nor shows what would identify
one: users see ``device="gpu"`` only. Of the job status it reads the state,
the ``waiting`` reason, the ``stage`` of a running job and the step progress,
and shows them only as fixed wording for known values and as numbers it has
checked: no service string is shown as sent, and neither the device's memory
nor the solver's throughput is shown.
"""

from __future__ import annotations

import math
import sys
import threading
import time
from collections.abc import Callable
from typing import TextIO

# The drawing helpers live with the local renderer, which shares them; the
# names stay importable from here too.
from ..runners.progress import (  # noqa: F401
    _MIN_COLUMNS,
    LiveLine,
    _bar,
    _clock,
    _columns,
    _count,
    _dur,
    _grid_words,
    _isatty,
    _sci,
    _steps_words,
    _under_ipykernel,
)
from ..runners.progress import gpu_device as _gpu_device
from ..runners.progress import sim_id as _sim_id

#: Seconds between two lines on a stream that cannot redraw in place, while
#: the state does not change.
HEARTBEAT_S = 30.0

# The service's ``waiting`` reasons, in plain words. Any other reason reads as
# the generic phrase: a reason string is not shown as sent, since it is
# service text that could name hardware.
_WAITING = {
    "gpu_busy": "waiting for a free GPU machine",
}
_WAITING_OTHER = "waiting for capacity"

# The service's ``stage`` of a running job, in plain words, as templates on
# the machine noun ("a GPU machine" or "a machine" for a CPU job). Only a
# string of at most _STAGE_MAX_LEN characters from this vocabulary is read;
# anything else (or no stage, as from a service that does not send one) keeps
# the generic running label. ``solving`` is shown as the step progress when
# the service forwards it.
_STAGES = {
    "requesting_machine": "requesting {a_machine}",
    "starting_machine": "starting {the_machine}",
    "preparing": "{machine_cap} started, preparing",
    "solving": "solving",
    "collecting": "collecting results",
}
_STAGE_MAX_LEN = 64
# Stages before the solve: progress from an earlier solve is not current.
_BEFORE_SOLVE = ("requesting_machine", "starting_machine", "preparing")

# The solver's host-setup stages and the units it counts them in (its
# ``setup_progress`` events). Any other string is left out of the line
# rather than shown as sent.
_SETUP_STAGES = ("materials",)
_SETUP_UNITS = ("rows", "cells")

# An ETA this client estimates beyond this many seconds is not shown: a rate
# from two early readings that far off says nothing useful.
_ETA_MAX_S = 100 * 3600.0
# Nor once no new step count has arrived for this long: the estimate is of a
# step reading that no longer says where the solve is.
_ETA_STALE_S = 120.0


def _stage(value: object) -> str | None:
    """``value`` when it is a known stage, else None."""
    if not isinstance(value, str) or len(value) > _STAGE_MAX_LEN:
        return None
    return value if value in _STAGES else None


def _number(value: object) -> float | None:
    """``value`` as a finite non-negative number, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


def _fraction(done: object, total: object) -> tuple | None:
    """``(done, total, percent)`` of two checked counts, or None."""
    done, total = _count(done), _count(total)
    if done is None or total is None or total == 0 or done > total:
        return None
    return done, total, 100 * done // total


def cloud_progress_body(event: object, *, eta: str | None = None) -> str | None:
    """The status body of a forwarded phsolver event, built from the fields
    it carries and nothing else, or None for a payload that is not one.

    A managed solver release forwards only ``{event, step, total}``, and the
    local renderer (:func:`~photonhub.runners.progress.format_progress`)
    fills a missing field with a default, so it would invent a time, a
    phase, a decay and a throughput. This shows the percent and the bar,
    the ETA, the step count, then the phase, the field decay (and the
    shutoff it runs to) and an instability, each only when it is sent and
    well formed. The ETA is the event's own (``eta_s``) or else ``eta``,
    this client's estimate; it sits right after the bar, ahead of the step
    count, so a long job's line cut to an 80-column terminal keeps it.
    Memory and throughput are never shown: they would identify the GPU
    class."""
    if not isinstance(event, dict):
        return None
    kind = event.get("event")
    if kind == "setup_progress":
        return _setup_body(event)
    if kind not in (None, "progress"):
        return None
    counts = _fraction(event.get("step"), event.get("total"))
    if counts is None:
        return None
    step, total, pct = counts
    shutoff = _number(event.get("shutoff"))
    parts = [f"{pct:3d}% {_bar(pct)}"]
    sent = _number(event.get("eta_s"))
    if sent is not None:
        parts.append(f"ETA {'<=' if shutoff else ''}{_dur(sent)}")
    elif eta:
        parts.append(eta)
    parts.append(f"step {step}/{total}")
    phase = event.get("phase")
    if isinstance(phase, str) and phase in ("injecting", "ringdown"):
        parts.append(f"[{phase}]")
    decay = _number(event.get("field_decay"))
    if decay is not None:
        words = f"decay {_sci(decay)}"
        if shutoff:
            words += f" -> {_sci(shutoff)}"
        parts.append(words)
    if event.get("stable") is False:
        parts.append("UNSTABLE")
    return "  ".join(parts)


def _setup_body(event: dict) -> str | None:
    """The body of a ``setup_progress`` event (the engine's host setup before
    the first step), its stage and unit only from the engine's vocabulary."""
    counts = _fraction(event.get("done_units"), event.get("total_units"))
    if counts is None:
        return None
    done, total, pct = counts
    line = f"setup {pct:3d}% {_bar(pct)}"
    stage = event.get("stage")
    if isinstance(stage, str) and stage in _SETUP_STAGES:
        line += f" {stage}"
    line += f" {done}/{total}"
    unit = event.get("unit")
    if isinstance(unit, str) and unit in _SETUP_UNITS:
        line += f" {unit}"
    eta = _number(event.get("eta_s"))
    if eta is not None:
        line += f"  ETA {_dur(eta)}"
    return line


def simulation_facts(sim) -> dict:
    """What the display knows about the simulation of a job: its ID
    (``ph.spec_sha256(sim)[:12]``), its grid and step count from the local
    estimate (:meth:`~photonhub.Simulation.cost_estimate`, the grid the quote
    check holds a service quote to), and its auto-shutoff threshold
    (``run.shutoff``), which makes an ETA a ceiling. Each is None when it
    cannot be had: the display never fails a submission. Keyword arguments
    for :class:`CloudWaitDisplay`."""
    facts = {"sim_id": None, "grid": None, "steps": None, "shutoff": None}
    if sim is None:
        return facts
    facts["sim_id"] = _sim_id(sim)
    try:
        facts["shutoff"] = float(sim.run.shutoff)
    except Exception:  # noqa: BLE001, S110 - see the docstring
        pass
    try:
        estimate = sim.cost_estimate()
        facts["grid"] = tuple(estimate.cells_per_axis)
        facts["steps"] = estimate.num_steps
    except Exception:  # noqa: BLE001, S110 - see the docstring
        pass
    return facts


class CloudWaitDisplay:
    """Draws the status of one cloud job while a caller waits for it.

    ``verb`` is what the header line says happened to the job
    (``"submitted"`` or ``"resumed"``); the elapsed time counts from the
    display's creation, right after the service accepted the job, or from the
    resume. ``device`` is the device the job was submitted with, when known;
    it picks between "the GPU machine" and "the machine" in the wording, and
    between ``cloud GPU job`` and ``cloud CPU job`` in the header.
    ``sim_id``, ``grid`` and ``steps`` (see :func:`simulation_facts`) fill
    the header when known::

        ph · cloud GPU job <job_id> submitted · sim 3fa2c1d04b7e · 400x400x200 (32.0 Mcells) · 12000 steps

    Each line printed on its own (a log, a pipe) and each closing line
    names the job (``ph · cloud job <job_id> · queued 0:12``). The line
    redrawn in place (a terminal, a notebook) leaves the ID out, since the
    header right above it names the job and a 32-character ID would push the
    status past the width of a terminal (``ph · cloud · queued 0:12``). A
    wait that resumes after :meth:`detach` prints the header again first.

    Once the service forwards two different step counts of one solve, the
    step line adds an ETA from the rate between the first and the latest,
    as of the latest (``ETA ~1m20s``; ``ETA <=1m20s`` when ``shutoff`` says
    auto-shutoff may end the run sooner), placed right after the bar so a
    width cut keeps it. It is dropped when no new step count arrived for two
    minutes, and left out when the forwarded progress carries the solver's
    own.

    ``attached`` says whether a caller is waiting now. A detached display
    keeps the job's status but draws nothing; :meth:`attach` and
    :meth:`detach` bracket a wait that runs on another thread (a resumed
    handle's ``result()``). The poll thread and the waiting thread may call
    in at the same time, so every event takes a lock.

    ``stream`` defaults to ``sys.stderr`` as it is when the display is made;
    ``clock`` (seconds, monotonic) and ``redraw`` (in place or line by line;
    detected from the stream when ``None``) are for tests.
    """

    def __init__(self, job_id: str, *, verb: str = "submitted",
                 device: object = None, stream: TextIO | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 redraw: bool | None = None, attached: bool = True,
                 sim_id: str | None = None, grid: object = None,
                 steps: object = None, shutoff: object = None):
        self.job_id = job_id
        self.verb = verb
        self.gpu = _gpu_device(device)
        self.sim_id = sim_id
        self.grid = grid
        self.steps = steps
        self.shutoff = shutoff
        self._line = LiveLine(
            stream if stream is not None else sys.stderr, redraw=redraw)
        self.stream = self._line.stream
        self.tty = self._line.tty
        self.redraw = self._line.redraw
        self.clock = clock
        self.t0 = clock()
        self.last_state: str | None = None
        self._lock = threading.RLock()
        self._attached = attached
        self._begun = False         # the wait reached the service
        self._header_shown = False
        self._key: tuple | None = None
        # (clock, step) of the first and the latest distinct step count of
        # the current solve, and its total: the rate behind the ETA.
        self._readings: list[tuple[float, int]] = []
        self._readings_total: int | None = None
        self._last_emit: float | None = None
        self._progress: dict | None = None
        self._current: str | None = None     # the status now, drawn or not
        self._final_line: str | None = None  # how the wait ended
        self._final_shown = False

    # -- writing ---------------------------------------------------------
    @property
    def _broken(self) -> bool:
        """The stream failed: draw nothing more."""
        return self._line.broken

    @_broken.setter
    def _broken(self, value: bool) -> None:
        self._line.broken = value

    def _write(self, text: str) -> None:
        self._line.write(text)

    @property
    def _prefix(self) -> str:
        """How a status line starts: with the job's ID when it is printed on
        its own, without it when it is redrawn in place under the header
        that names the job."""
        return "ph · cloud" if self.redraw else f"ph · cloud job {self.job_id}"

    def _header_line(self) -> str:
        kind = {True: "GPU ", False: "CPU "}.get(self.gpu, "")
        head = f"ph · cloud {kind}job {self.job_id} {self.verb}"
        if self.sim_id:
            head += f" · sim {self.sim_id}"
        grid = _grid_words(self.grid)
        if grid:
            head += f" · {grid}"
        steps = _steps_words(self.steps)
        if steps:
            head += f" · {steps}"
        return head

    def _header(self, *, force: bool = False) -> None:
        """The header, once, when the wait has begun and someone waits
        (``force``: for the closing line of a wait that just stopped)."""
        if self._begun and (self._attached or force) \
                and not self._header_shown:
            self._header_shown = True
            self._write(self._header_line() + "\n")

    def _redraw(self, line: str) -> None:
        self._line.show(line)

    def _close_line(self, line: str) -> None:
        """``line`` on its own line, ending what is drawn in place."""
        self._line.close(line)

    def _live(self, line: str, key: tuple, *, force: bool = False) -> None:
        """Show ``line`` as the current status. In place it is redrawn every
        time; line by line it is printed when ``key`` (the state) changed,
        when forced, or once the heartbeat interval has passed. Detached, it
        is only kept for the next :meth:`attach`."""
        if self._final_line is not None:
            return
        self._current = line
        if not self._attached:
            self._key = key
            return
        self._header()
        now = self.clock()
        if self.redraw:
            self._redraw(line)
        elif (force or key != self._key or self._last_emit is None
              or now - self._last_emit >= HEARTBEAT_S):
            self._write(line + "\n")
            self._last_emit = now
        self._key = key

    def _final(self, line: str) -> None:
        """End the display with ``line`` on its own line; detached, it is
        shown at the next :meth:`attach`."""
        if self._final_line is not None:
            return
        self._final_line = line
        if self._attached:
            self._header()
            self._close_line(line)
            self._final_shown = True

    def _elapsed(self) -> float:
        return self.clock() - self.t0

    @property
    def _machine(self) -> str:
        return "the machine" if self.gpu is False else "the GPU machine"

    def _stage_words(self, stage: str) -> str:
        """The plain words of a known ``stage``; a CPU job says "machine"."""
        noun = "machine" if self.gpu is False else "GPU machine"
        return _STAGES[stage].format(
            a_machine=f"a {noun}", the_machine=f"the {noun}",
            machine_cap=noun[0].upper() + noun[1:])

    def _stopped(self, *, again: bool) -> str:
        """How a wait that gave up while the job goes on ends. ``again``
        says the handle's ``result()`` can wait once more."""
        took = _dur(self._elapsed())
        collect = (f"result() waits again, or ph.cloud.resume({self.job_id!r})"
                   if again else f"ph.cloud.resume({self.job_id!r})")
        if self.last_state == "succeeded":
            return (f"stopped waiting after {took}; the job finished: "
                    f"{collect} collects the result")
        return (f"stopped waiting after {took}; the job is still running "
                f"and billing: {collect} collects it")

    # -- the waiting caller ------------------------------------------------
    def attach(self) -> None:
        """A caller starts waiting: show what is current, or how the job
        ended if it ended while nobody waited."""
        with self._lock:
            try:
                if self._attached:
                    return
                self._attached = True
                self._header()
                if self._final_line is not None:
                    if not self._final_shown:
                        self._close_line(self._final_line)
                        self._final_shown = True
                elif self._current is not None:
                    if self.redraw:
                        self._redraw(self._current)
                    else:
                        self._write(self._current + "\n")
                        self._last_emit = self.clock()
            except Exception:  # noqa: BLE001 - see the module docstring
                self._broken = True

    def detach(self) -> None:
        """The caller stopped waiting (its timeout ran out, or an interrupt)
        while the job goes on: a closing line, then nothing is drawn until
        the next :meth:`attach`."""
        was_attached = self._attached
        # Off first, before the lock: a second interrupt anywhere below, or
        # while waiting for the lock, cannot leave the display drawing. The
        # poll thread reads the flag under the lock, so nothing it draws
        # lands after the closing line.
        self._attached = False
        if not was_attached:
            return
        try:
            with self._lock:
                self._key = None
                self._last_emit = None
                if self._final_line is not None:
                    if not self._final_shown:
                        self._header(force=True)
                        self._close_line(self._final_line)
                        self._final_shown = True
                elif self._begun:
                    self._header(force=True)
                    self._close_line(f"ph · cloud job {self.job_id} · "
                                     f"{self._stopped(again=True)}")
                    if self.redraw:
                        # The next wait (often a new notebook cell) redraws
                        # a line without the job's ID: it needs the header
                        # that names the job above it again.
                        self._header_shown = False
        except Exception:  # noqa: BLE001
            self._broken = True

    def cancelled(self) -> None:
        """The service cancelled a job whose wait had already ended (its
        timeout, which said the job was still running and billing): the next
        :meth:`attach` says it was cancelled instead. A wait still running
        says so itself when the cancel ends it."""
        with self._lock:
            try:
                if self._final_line is None:
                    return
                self._final_line = (f"ph · cloud job {self.job_id} · "
                                    f"cancelled after {_dur(self._elapsed())}")
                self._final_shown = False
                if self._attached:
                    self._header()
                    self._close_line(self._final_line)
                    self._final_shown = True
            except Exception:  # noqa: BLE001
                self._broken = True

    # -- events ------------------------------------------------------------
    def begin(self) -> None:
        """The wait reached the service: the header, once, when someone
        waits."""
        with self._lock:
            try:
                self._begun = True
                self._header()
            except Exception:  # noqa: BLE001 - see the module docstring
                self._broken = True

    def status(self, st: dict) -> None:
        """One poll's job status. Terminal states are drawn by :meth:`done`
        and :meth:`end`, so only queued, provisioning and running are."""
        with self._lock:
            try:
                self._status(st)
            except Exception:  # noqa: BLE001 - see the module docstring
                self._broken = True

    def _status(self, st: dict) -> None:
        state = st.get("state")
        self.last_state = state if isinstance(state, str) else None
        if state not in ("queued", "provisioning", "running"):
            return
        self._begun = True
        if self.gpu is None:
            gpu = _gpu_device(st.get("device"))
            if gpu is not None:
                self.gpu = gpu
        waiting = st.get("waiting")
        wait_words = None
        if isinstance(waiting, dict) and waiting:
            reason = waiting.get("reason")
            wait_words = _WAITING.get(reason, _WAITING_OTHER) \
                if isinstance(reason, str) else _WAITING_OTHER
        now = self.clock()
        clock = _clock(now - self.t0)
        stage = _stage(st.get("stage")) if state == "running" else None
        if stage in _BEFORE_SOLVE:
            self._progress = None   # a re-run after a lost machine
        if state != "running" or stage in _BEFORE_SOLVE:
            self._readings = []     # the step rate of an earlier solve
        # Step progress belongs to the solve: another known stage is shown
        # as its words instead.
        progress = st.get("progress")
        body = None
        if stage not in (None, "solving"):
            pass
        elif state == "running" and isinstance(progress, dict) and progress:
            if cloud_progress_body(progress) is not None:   # well formed
                self._progress = progress
                self._note_step(progress, now)
                body = cloud_progress_body(progress,
                                           eta=self._client_eta(now))
        elif state == "running" and self._progress is not None:
            body = cloud_progress_body(self._progress,
                                       eta=self._client_eta(now))
        prefix = self._prefix
        if state == "queued":
            label = "queued" + (f", {wait_words}" if wait_words else "")
            key = ("queued", wait_words)
            line = f"{prefix} · {label} {clock}"
        elif state == "provisioning":
            label = f"starting {self._machine}"
            if wait_words:
                label += f", {wait_words}"
            key = ("provisioning", wait_words)
            line = f"{prefix} · {label} {clock}"
        elif body is None and stage is not None:
            label = self._stage_words(stage)
            if wait_words:
                label += f", {wait_words}"
            key = ("running", stage, wait_words)
            line = f"{prefix} · {label} {clock}"
        elif body is None:
            label = f"running (starting {self._machine}, then solving)"
            if wait_words:
                label += f", {wait_words}"
            key = ("running", wait_words)
            line = f"{prefix} · {label} {clock}"
        else:
            key = ("running", "progress", wait_words)
            line = f"{prefix} · running {clock} · {body}"
        self._live(line, key)

    def _note_step(self, progress: dict, now: float) -> None:
        """Keep the step count of a forwarded ``progress`` payload, when it is
        a new one, as a reading of the step rate. A different total, a step
        that went back or a setup report starts the readings again: that is
        another solve."""
        counts = (_fraction(progress.get("step"), progress.get("total"))
                  if progress.get("event") in (None, "progress") else None)
        if counts is None:
            self._readings = []
            return
        step, total, _ = counts
        if total != self._readings_total or (
                self._readings and step < self._readings[-1][1]):
            self._readings = []
            self._readings_total = total
        if not self._readings or step != self._readings[-1][1]:
            # the first reading and the latest one: the rate across the solve
            self._readings = self._readings[:1] + [(now, step)]

    def _client_eta(self, now: float) -> str | None:
        """``ETA ~1m20s`` (``ETA <=1m20s`` under auto-shutoff) from the step
        rate between the first and the latest reading of this solve, as of
        the latest reading, or None: before two different step counts were
        read, once none arrived for :data:`_ETA_STALE_S`, when the forwarded
        progress carries the solver's own ETA, or when the rate says nothing
        useful."""
        if self._progress is None or \
                _number(self._progress.get("eta_s")) is not None:
            return None
        if len(self._readings) < 2 or self._readings_total is None:
            return None
        (t_first, s_first), (t_last, s_last) = self._readings[0], self._readings[-1]
        if t_last <= t_first or s_last <= s_first:
            return None
        if now - t_last > _ETA_STALE_S:
            return None
        rate = (s_last - s_first) / (t_last - t_first)
        left = (self._readings_total - s_last) / rate
        if not math.isfinite(left) or left > _ETA_MAX_S:
            return None
        shutoff = _number(self.shutoff)
        return f"ETA {'<=' if shutoff else '~'}{_dur(left)}"

    def downloading(self) -> None:
        """The job succeeded and its result bundle is being fetched."""
        with self._lock:
            try:
                self._begun = True
                self._live(f"{self._prefix} · downloading results "
                           f"{_clock(self._elapsed())}", ("downloading",),
                           force=True)
            except Exception:  # noqa: BLE001
                self._broken = True

    def done(self) -> None:
        """The result is read: the summary line."""
        with self._lock:
            try:
                self._begun = True
                self._final(f"ph · cloud job {self.job_id} · done in "
                            f"{_dur(self._elapsed())}")
            except Exception:  # noqa: BLE001
                self._broken = True

    def end(self, exc: BaseException) -> None:
        """The wait ended with ``exc``: say how, in one line. The exception
        itself carries the detail (the service's reason, the recovery
        hint), so this line does not repeat it."""
        with self._lock:
            try:
                self._begun = True
                took = _dur(self._elapsed())
                from ..runners.local import SolverRunError
                from .run import CloudJobTimeout
                if isinstance(exc, (CloudJobTimeout, KeyboardInterrupt)):
                    what = self._stopped(again=False)
                elif isinstance(exc, SolverRunError) and \
                        self.last_state == "failed":
                    what = f"failed after {took}"
                elif isinstance(exc, SolverRunError):
                    what = f"cancelled after {took}"
                else:
                    what = f"stopped after {took} with an error"
                self._final(f"ph · cloud job {self.job_id} · {what}")
            except Exception:  # noqa: BLE001
                self._broken = True
