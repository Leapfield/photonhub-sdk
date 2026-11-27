"""Default human-readable status of a run on stderr, and the status-line
plumbing it shares with the cloud wait display and the batch counter lines.

``run_local`` streams JSON-lines events from phsolver; :class:`TerminalRenderer`
turns them into a header, one live status line and a closing line. The setup
line mirrors the engine CLI's own renderer; keep the two in sync. The stepping
line is the SDK's own: it leads with what matters most, so a line cut to the
terminal's width loses the least, and it adds what the engine does not know,
the simulation ID and the time since the run started.

``run_local`` passes ``--progress none`` to the child so phsolver stays silent
on its own stderr and Python owns the human surface (it knows the real terminal
state and whether the caller supplied a custom callback).

On a GPU run the lines leave out three things the engine reports: the device
architecture (``arch``), the device memory (``mem_used_bytes``,
``mem_total_bytes`` and each card's in ``cards``) and the solver's throughput
(``mcells_per_s``). The header says ``local GPU run``. A CPU run keeps its
throughput.

Where a line is drawn decides how (:class:`LiveLine`):

- a terminal, or a Jupyter kernel (JupyterLab, the classic notebook, VS Code
  and Colab all run ``ipykernel``, whose stderr is not a TTY): one line,
  redrawn in place with a carriage return. Notebook front ends apply ``\\r``
  to stream text but not every one renders the ANSI erase-line code, so a
  shorter line is padded with spaces over the longer one before it instead.
  In a terminal the line is cut to the terminal's width, since a wrapped line
  cannot be redrawn in place, and it is cut between two fields, never inside
  one, so a number is never shown in part.
- anything else (a pipe, a log file): one line per event.

A status line never fails the work it reports on: a stream that cannot be
written, or an event it cannot read, only turns the display off.
"""

import math
import os
import shutil
import sys
import threading
import time
from typing import Callable, Optional, TextIO

#: Hex digits of ``ph.spec_sha256(sim)`` shown as the simulation ID.
SIM_ID_LENGTH = 12

# A terminal narrower than this is not cut: the line would say nothing.
_MIN_COLUMNS = 20

# Where a status line may be cut: between two fields. The status bodies join
# their fields with two spaces, the cloud lines their parts with " · ".
_FIELD_SEPARATORS = ("  ", " · ")

# Event fields only a GPU run carries (device memory, the architecture, the
# per-card memory of a run on several GPUs). Any of them marks the run as a
# GPU run, whatever device the caller named, so its throughput stays hidden.
_GPU_FIELDS = ("arch", "mem_used_bytes", "mem_total_bytes", "cards")


# -- formatting ---------------------------------------------------------------

def _sci(v) -> str:
    try:
        return f"{float(v):.1e}"
    except (TypeError, ValueError):
        return "?"


def _dur(s) -> str:
    if s is None:
        return "?"
    s = float(s)
    if s < 0:
        return "?"
    if s >= 3600:
        h = int(s // 3600)
        m = int((s - h * 3600) // 60)
        return f"{h}h{m:02d}m"
    if s >= 60:
        m = int(s // 60)
        sec = int(s - m * 60)
        return f"{m}m{sec:02d}s"
    if s >= 10:
        return f"{s:.0f}s"
    return f"{s:.1f}s"


def _bar(pct: int, width: int = 10) -> str:
    pct = max(0, min(100, pct))
    filled = pct * width // 100
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _clock(seconds: float) -> str:
    """``m:ss`` (``h:mm:ss`` past an hour) of a non-negative duration."""
    s = int(max(0.0, seconds))
    h, rest = divmod(s, 3600)
    m, sec = divmod(rest, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _sim_time(t_s) -> str:
    """Simulated time in the unit that keeps it readable: femtoseconds below
    a picosecond, picoseconds below a nanosecond, else nanoseconds, with at
    most three significant digits (``60.3fs``, ``1.16ps``, ``2.50ns``)."""
    try:
        t = float(t_s)
    except (TypeError, ValueError):
        return "?"
    if not math.isfinite(t) or t < 0:
        return "?"
    for scale, unit in ((1e15, "fs"), (1e12, "ps"), (1e9, "ns")):
        value = t * scale
        if value < 1000 or unit == "ns":
            break
    digits = 2 if value < 10 else 1 if value < 100 else 0
    return f"{value:.{digits}f}{unit}"


def _int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _float(value, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _count(value: object) -> Optional[int]:
    """``value`` as a non-negative integer count, or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) and value >= 0 \
            and value.is_integer():
        return int(value)
    return None


def _grid_words(grid: object) -> Optional[str]:
    """``80x80x80 (0.5 Mcells)`` for three positive cell counts, else None."""
    if not isinstance(grid, (list, tuple)) or len(grid) != 3:
        return None
    counts = [_count(n) for n in grid]
    if any(n is None or n == 0 for n in counts):
        return None
    nx, ny, nz = counts
    return f"{nx}x{ny}x{nz} ({nx * ny * nz / 1e6:.1f} Mcells)"


def _steps_words(steps: object) -> Optional[str]:
    """``840 steps`` for a positive step count, else None."""
    n = _count(steps)
    return f"{n} steps" if n else None


def gpu_device(device: object) -> Optional[bool]:
    """Whether ``device`` names a GPU (``True``), the CPU (``False``) or is
    unknown (``None``). Both device grammars put the backend first: locally
    ``gpu``, ``gpu:N``, ``gpu:all`` and ``gpu:N,M,...``, on the cloud
    ``gpu:<id>``. Only the prefix is read; the id is never shown."""
    if not isinstance(device, str):
        return None
    d = device.strip().lower()
    if d == "cpu" or d.startswith("cpu:"):
        return False
    if d == "gpu" or d.startswith("gpu:"):
        return True
    return None


def _has_gpu_fields(e: dict) -> bool:
    return any(e.get(key) is not None for key in _GPU_FIELDS)


def sim_id(sim) -> Optional[str]:
    """The simulation ID the status lines show: ``ph.spec_sha256(sim)[:12]``,
    the first 12 hex digits of the digest of the canonical wire document.
    The same Simulation shows the same ID on a local CPU or GPU run and on
    the cloud. None when the digest cannot be taken: a status line never
    fails a run."""
    try:
        from ..spec_hash import spec_sha256
        return spec_sha256(sim)[:SIM_ID_LENGTH]
    except Exception:  # noqa: BLE001 - see the docstring
        return None


def format_progress(e: dict, *, gpu: bool = False,
                    elapsed_s: Optional[float] = None) -> str:
    """Build the one-line status body for a ``progress`` event (no control
    codes).

    Most useful first, so a line cut to the terminal's width loses the least:
    the percent and bar, the step count, the time since the run started
    (``elapsed_s``, when given), the ETA (``<=`` when auto-shutoff may end the
    run sooner), the phase, the field decay against the shutoff threshold,
    ``UNSTABLE`` only when the run is unstable, the throughput, then the
    simulated time. A GPU run (``gpu``, or an event that carries a GPU-only
    field such as device memory) shows no throughput and no memory: together
    they would identify the GPU."""
    gpu = gpu or _has_gpu_fields(e)
    step = _int(e.get("step"))
    total = _int(e.get("total"))
    pct = int(100 * step / total) if total > 0 else 0
    shutoff = _float(e.get("shutoff"))

    parts = [f"{pct:3d}% {_bar(pct)}", f"step {step}/{total}"]
    if elapsed_s is not None:
        parts.append(_clock(elapsed_s))
    eta = e.get("eta_s")
    if eta is not None and _float(eta, -1.0) >= 0:
        parts.append(f"ETA {'<=' if shutoff > 0 else ''}{_dur(_float(eta))}")
    phase = e.get("phase")
    if phase in ("injecting", "ringdown"):
        parts.append(f"[{phase}]")
    if e.get("field_decay") is not None:
        decay = f"decay {_sci(e.get('field_decay'))}"
        if shutoff > 0:
            decay += f" -> {_sci(shutoff)}"
        parts.append(decay)
    if not e.get("stable", True):
        parts.append("UNSTABLE")
    if not gpu and e.get("mcells_per_s") is not None:
        tput = f"{_float(e.get('mcells_per_s')):.0f} Mcells/s"
        avg = _float(e.get("mcells_per_s_avg"))
        if avg:
            tput += f" (avg {avg:.0f})"
        parts.append(tput)
    if e.get("t_s") is not None:
        parts.append(f"t={_sim_time(e.get('t_s'))}")
    return "  ".join(parts)


def format_setup_progress(e: dict) -> str:
    """Build the one-line status body for a ``setup_progress`` event: the
    engine's host setup (the material raster) before the first step, e.g.
    ``setup  42% [####------] materials 5355/12750 rows  1m12s  ETA 1m39s``."""
    done = int(e.get("done_units", 0))
    total = int(e.get("total_units", 0))
    pct = int(100 * done / total) if total else 0
    line = (
        f"setup {pct:3d}% {_bar(pct)} {e.get('stage', '?')} {done}/{total} "
        f"{e.get('unit', '')}  {_dur(e.get('elapsed_s'))}"
    )
    eta = e.get("eta_s")
    if eta is not None and float(eta) >= 0:
        line += f"  ETA {_dur(eta)}"
    return line


# -- drawing ------------------------------------------------------------------

def _cut(line: str, width: int) -> str:
    """``line`` in at most ``width`` characters, cut at the last field
    boundary that fits, so no field (a step count, an ETA, a decay) is shown
    in part. When that would keep less than half the width (a long label such
    as ``running (starting the GPU machine, then solving)``), it is cut at
    the last space that fits instead, still never inside a word or number;
    a single word longer than ``width`` is cut at the width."""
    if len(line) <= width:
        return line
    at = max(line.rfind(sep, 0, width + len(sep)) for sep in _FIELD_SEPARATORS)
    if at < width // 2:
        at = line.rfind(" ", 0, width + 1)
    if at <= 0:
        return line[:width]
    return line[:at].rstrip(" ·")


def _under_ipykernel(stream) -> bool:
    """True for a Jupyter kernel's output stream (``ipykernel.iostream``)."""
    module = getattr(type(stream), "__module__", "") or ""
    return module.split(".", 1)[0] == "ipykernel"


def _isatty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:  # noqa: BLE001 - a closed or odd stream cannot redraw
        return False


def _columns(stream) -> Optional[int]:
    """The width of the terminal ``stream`` draws to, or None."""
    try:
        return os.get_terminal_size(stream.fileno()).columns
    except Exception:  # noqa: BLE001 - no descriptor of its own: ask the process
        try:
            return shutil.get_terminal_size().columns
        except Exception:  # noqa: BLE001
            return None


class LiveLine:
    """One status line on ``stream``, drawn as the module docstring says:
    redrawn in place on a terminal or in a Jupyter kernel (``redraw``), one
    line per call anywhere else. ``redraw=None`` detects it from the stream.

    A write that fails sets :attr:`broken` and nothing more is written. The
    caller serializes access; this class takes no lock."""

    def __init__(self, stream: Optional[TextIO] = None, *,
                 redraw: Optional[bool] = None):
        self.stream = stream if stream is not None else sys.stderr
        self.tty = _isatty(self.stream)
        if redraw is None:
            redraw = self.tty or _under_ipykernel(self.stream)
        self.redraw = redraw
        self.broken = False
        self.live_len = 0           # length of the line drawn in place now

    def write(self, text: str) -> None:
        if self.broken:
            return
        try:
            self.stream.write(text)
            self.stream.flush()
        except Exception:  # noqa: BLE001 - see the module docstring
            self.broken = True

    def fit(self, line: str) -> str:
        """``line`` cut to the terminal's width less one column, between two
        fields (:func:`_cut`), in a terminal only: a wrapped line leaves rows
        behind on the next carriage return. A notebook wraps nothing, so it
        is never cut."""
        if not self.tty:
            return line
        columns = _columns(self.stream)
        if columns is None or columns - 1 < _MIN_COLUMNS:
            return line
        return _cut(line, columns - 1)

    def show(self, line: str) -> None:
        """``line`` as the current status: redrawn over the one before it,
        or printed on a line of its own where nothing can be redrawn."""
        if not self.redraw:
            self.write(line + "\n")
            return
        line = self.fit(line)
        pad = " " * max(0, self.live_len - len(line))
        self.write("\r" + line + pad)
        self.live_len = len(line)

    def close(self, line: str) -> None:
        """``line`` on its own line, ending what is drawn in place. It is not
        cut: it ends with a newline, so a terminal may wrap it."""
        if self.redraw and self.live_len:
            pad = " " * max(0, self.live_len - len(line))
            self.write("\r" + line + pad + "\n")
        else:
            self.write(line + "\n")
        self.live_len = 0

    def end(self) -> None:
        """End a line drawn in place, if any, so what follows starts on a
        fresh line."""
        if self.redraw and self.live_len:
            self.write("\n")
        self.live_len = 0


class TerminalRenderer:
    """Stateful renderer: feed it every event dict and it draws to ``stream``
    (``sys.stderr`` by default).

    The ``start`` event draws the header, ``ph · local CPU run · sim
    3fa2c1d04b7e · 80x80x80 (0.5 Mcells) · 840 steps`` (``local GPU run`` on
    any GPU device, nothing more), and ``ph · output <dir>`` when
    ``output_dir`` is given. Each ``progress`` event redraws the status line
    (:func:`format_progress`, with the time since the start event on a
    monotonic clock), each ``setup_progress`` event the setup line. The
    terminal ``done`` and ``error`` events finish with a summary line that
    names the simulation again, ``ph · sim 3fa2c1d04b7e done in 0.5s · 840
    steps · avg 876 Mcells/s`` or ``ph · sim 3fa2c1d04b7e · ERROR: <reason>``.

    ``device`` is the device the run was started with; ``sim_id`` the
    simulation ID (:func:`sim_id`, ``ph.spec_sha256(sim)[:12]``). ``clock``
    and ``redraw`` are for tests. A failure in here turns the display off and
    never reaches the run.
    """

    def __init__(self, stream: Optional[TextIO] = None, *,
                 device: Optional[str] = None, sim_id: Optional[str] = None,
                 output_dir=None,
                 clock: Callable[[], float] = time.monotonic,
                 redraw: Optional[bool] = None):
        self._line = LiveLine(stream, redraw=redraw)
        self.stream = self._line.stream
        self.tty = self._line.tty
        self.redraw = self._line.redraw
        self.sim_id = sim_id
        self.output_dir = output_dir
        self.gpu = bool(gpu_device(device))
        self.clock = clock
        self.t0: Optional[float] = None
        self.started = False
        self.last: dict = {}

    def __call__(self, event: dict) -> None:
        if self._line.broken:
            return
        try:
            self._event(event)
        except Exception:  # noqa: BLE001 - see the class docstring
            self._line.broken = True

    def _event(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "start":
            self._start(event)
        elif kind == "progress":
            self._progress(event)
        elif kind == "setup_progress":
            self._setup(event)
        elif kind == "done":
            self._done(event)
        elif kind == "error":
            self._error(event)

    def end_line(self) -> None:
        """End a status line drawn in place, so whatever is printed next (an
        exception, a warning) starts on its own line."""
        try:
            self._line.end()
        except Exception:  # noqa: BLE001
            self._line.broken = True

    def _sim(self) -> str:
        return f" · sim {self.sim_id}" if self.sim_id else ""

    def _start(self, e: dict) -> None:
        self.t0 = self.clock()
        if gpu_device(e.get("device")) or _has_gpu_fields(e):
            self.gpu = True
        head = f"ph · local {'GPU' if self.gpu else 'CPU'} run{self._sim()}"
        grid = _grid_words(e.get("grid"))
        if grid:
            head += f" · {grid}"
        steps = _steps_words(e.get("n_steps"))
        if steps:
            head += f" · {steps}"
        self._line.close(head)
        if self.output_dir is not None:
            self._line.close(f"ph · output {self.output_dir}")

    def _progress(self, e: dict) -> None:
        if self.t0 is None:
            self.t0 = self.clock()
        if _has_gpu_fields(e):
            self.gpu = True
        self.last = e
        self._line.show(format_progress(
            e, gpu=self.gpu, elapsed_s=self.clock() - self.t0))
        self.started = True

    def _setup(self, e: dict) -> None:
        if self.t0 is None:
            self.t0 = self.clock()
        self._line.show(format_setup_progress(e))
        self.started = True

    def _done(self, e: dict) -> None:
        wall = _dur(e.get("wall_s"))
        head = f"ph · sim {self.sim_id} done" if self.sim_id else "ph · done"
        if e.get("shut_off"):
            total = self.last.get("total")
            tail = f"/{total}" if total else ""
            decay = _sci(e.get("field_decay", self.last.get("field_decay", 1.0)))
            line = (f"{head} in {wall} · shutoff at step "
                    f"{e.get('steps_run')}{tail} (decay {decay})")
        else:
            steps = e.get("steps_run")
            line = f"{head} in {wall}" + (f" · {steps} steps" if steps else "")
        if not self.gpu and e.get("mcells_per_s") is not None:
            line += f" · avg {_float(e.get('mcells_per_s')):.0f} Mcells/s"
        self._line.close(line)

    def _error(self, e: dict) -> None:
        self._line.close(
            f"ph{self._sim()} · ERROR: {e.get('reason', 'unknown')}")


def default_renderer(stream: Optional[TextIO] = None, *,
                     device: Optional[str] = None,
                     sim_id: Optional[str] = None,
                     output_dir=None) -> TerminalRenderer:
    """Return a progress callback (callable on each event dict) that renders to
    ``stream``, ``sys.stderr`` by default. ``device``, ``sim_id`` and
    ``output_dir`` fill the header (see :class:`TerminalRenderer`)."""
    return TerminalRenderer(stream, device=device, sim_id=sim_id,
                            output_dir=output_dir)


# -- batches ------------------------------------------------------------------

class BatchLines:
    """The counter lines of a batch on stderr (``stream``): where it runs,
    one line per submission of a cloud entry, one per finished entry, and how
    the batch ended::

        ph · batch of 10 · local CPU · output sweep
        ph · batch 3/10 · ring_r5 done in 42s · sim 3fa2c1d04b7e
        ph · batch 4/10 · ring_r6 failed after 3s · sim 9b0e77a1c2d4
        ph · batch done: 9 succeeded, 1 failed in 7m12s

    Worker threads and the calling thread both print: each line is written
    whole under one lock, so lines never interleave. A failed write turns the
    lines off; they never fail the batch. ``clock`` is for tests."""

    def __init__(self, total: int, *, stream: Optional[TextIO] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.total = total
        self.stream = stream if stream is not None else sys.stderr
        self.clock = clock
        self.t0 = clock()
        self.finished = 0
        self.succeeded = 0
        self.failed = 0
        self._started: dict = {}
        self._lock = threading.Lock()
        self._broken = False

    def _print(self, line: str) -> None:
        # The caller holds the lock.
        if self._broken:
            return
        try:
            self.stream.write(line + "\n")
            self.stream.flush()
        except Exception:  # noqa: BLE001 - see the class docstring
            self._broken = True

    def begin(self, where: str) -> None:
        """The first line: ``where`` says what runs the entries."""
        with self._lock:
            self._print(f"ph · batch of {self.total} · {where}")

    def started(self, name: str) -> None:
        """Entry ``name`` started: its time counts from now."""
        with self._lock:
            self._started.setdefault(name, self.clock())

    def submitted(self, name: str, job_id: str) -> None:
        """Entry ``name`` was accepted by the service as ``job_id``."""
        with self._lock:
            self._print(f"ph · batch · {name} submitted as job {job_id}")

    def finished_entry(self, name: str, *, ok: bool,
                       sim_id: Optional[str] = None,
                       job_id: Optional[str] = None,
                       outcome: Optional[str] = None,
                       note: Optional[str] = None) -> None:
        """Entry ``name`` finished: ``ok``, or how it ended (``outcome``, a
        phrase taking the time, ``failed after`` when not given, and an
        optional ``note`` after the time)."""
        with self._lock:
            took = _dur(self.clock() - self._started.get(name, self.t0))
            self.finished += 1
            if ok:
                self.succeeded += 1
                what = f"done in {took}"
            else:
                self.failed += 1
                what = f"{outcome or 'failed after'} {took}"
                if note:
                    what += f", {note}"
            line = f"ph · batch {self.finished}/{self.total} · {name} {what}"
            if job_id:
                line += f" · job {job_id}"
            if sim_id:
                line += f" · sim {sim_id}"
            self._print(line)

    def end(self) -> None:
        """The last line: how many entries succeeded and failed, and the
        batch's time."""
        with self._lock:
            self._print(f"ph · batch done: {self.succeeded} succeeded, "
                        f"{self.failed} failed in "
                        f"{_dur(self.clock() - self.t0)}")
