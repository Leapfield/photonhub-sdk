"""Names for cloud jobs.

A job's name is the label the account portal shows for it and the text its
search matches exactly. A job submitted without ``name=`` gets
:func:`default_job_name`: the file name of the notebook or script it was
submitted from, else :func:`simulation_summary`, else
:data:`FALLBACK_JOB_NAME`.

Only a file's base name is ever used (``ring_resonator.py``, never its
folder): a path carries the user's account and folder names, and job names
are also visible to the service's operators. The default has no timestamp
and no random part, so every run of one script shares one name and one exact
search finds them all; the portal shows each job's submit time.

Nothing here raises from :func:`default_job_name` or imports IPython: a
kernel is consulted only when IPython is already loaded.
"""

from __future__ import annotations

import math
import numbers
import os
import re
import sys
import unicodedata

from ..constants import c0

#: The longest name the service stores.
MAX_JOB_NAME_CHARS = 256

#: The name of last resort, when neither a file nor the simulation names a job.
FALLBACK_JOB_NAME = "PhotonHub simulation"

# What a notebook front end reports may be a notebook, or a script run as one
# (an interactive window, a text notebook); a console's session name such as
# "Console 1" names nothing of the user's.
_NOTEBOOK_SUFFIXES = (".ipynb", ".py")
# A script the interpreter ran. Console-script shims (``bin/pytest``) and
# ``-c`` have no suffix, so they never qualify.
_SCRIPT_SUFFIXES = (".py", ".pyw")
# Launchers that run user code on its behalf: their names say nothing about it.
# Compared in lower case. Most IDE helpers are caught by their folder (see
# _ide_helper); these names are the backstop for a helper copied elsewhere:
# VS Code's native REPL server and test adapters, and PyCharm's debugger
# console (with every ``_jb_`` runner, such as ``_jb_pytest_runner.py``).
_LAUNCHERS = frozenset({
    "__main__.py", "ipykernel_launcher.py", "pydevconsole.py", "pydevd.py",
    "python_server.py", "run_pytest_script.py", "testlauncher.py",
    "visualstudio_py_testlauncher.py",
})
_LAUNCHER_PREFIXES = ("_jb_",)
# Folders holding an IDE's own helper scripts, which run as ``__main__`` (a
# REPL server, a test adapter, a debugger console). Compared in lower case,
# folder by folder, on both separators:
# - the extensions folder of an editor of the VS Code family, a dot folder in
#   the home directory followed by ``extensions``: ``.vscode``,
#   ``.vscode-insiders``, ``.vscode-server`` (remote and containers),
#   ``.cursor``, ``.windsurf`` and the like;
# - PyCharm's helpers: ``plugins/python*/helpers`` or ``helpers-pro`` in the
#   application, any ``helpers`` folder holding ``pycharm`` or ``pydev``, and
#   ``.pycharm_helpers``, where a remote interpreter keeps its copy.
_EDITOR_EXTENSIONS = "extensions"
_JETBRAINS_HELPERS = frozenset({"helpers", "helpers-pro"})
_JETBRAINS_HELPER_PACKAGES = frozenset({"pycharm", "pydev"})
_JETBRAINS_REMOTE_HELPERS = ".pycharm_helpers"
# Where the user's own scripts never live: installed packages.
_PACKAGE_DIRS = frozenset({"site-packages", "dist-packages"})
# This package: ``python -m photonhub.<module>`` is one of ours, not the user's.
_PHOTONHUB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SEPARATORS = re.compile(r"[\\/]")


def _one_line(text: str) -> str:
    kept = []
    for ch in text:
        if ch.isspace():
            kept.append(" ")
        elif unicodedata.category(ch) not in ("Cc", "Cf", "Cs"):
            kept.append(ch)
    return " ".join("".join(kept).split())


def clean_job_name(text: str) -> str:
    """``text`` made safe to show as one line: whitespace and line breaks
    become single spaces, control and format characters are dropped, and
    the result is trimmed and cut to :data:`MAX_JOB_NAME_CHARS`. May be
    empty."""
    return _one_line(text)[:MAX_JOB_NAME_CHARS].rstrip()


def check_job_name(name):
    """``name`` as given when it is an acceptable job name, else
    :class:`ValueError`. ``None`` passes (the default is resolved later)."""
    if name is None:
        return None
    if not isinstance(name, str):
        # ValueError, as every other bad argument of the cloud entry points
        raise ValueError(  # noqa: TRY004
            f"name must be a non-empty string or None, got {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"name must be a non-empty string or None, got {name!r}")
    if len(name) > MAX_JOB_NAME_CHARS:
        raise ValueError(
            f"name must be at most {MAX_JOB_NAME_CHARS} characters, the "
            f"longest the service stores; this one has {len(name)}")
    return name


def resolve_job_name(name, sim) -> str:
    """The name a submission sends: ``name`` unchanged when given (and
    acceptable, see :func:`check_job_name`), else :func:`default_job_name`."""
    if name is not None:
        return check_job_name(name)
    return default_job_name(sim)


def _compact(value: float) -> str:
    """About three significant digits, without an exponent for sizes a
    domain can have: ``12``, ``1.55``, ``0.22``, ``1250``."""
    text = f"{value:.3g}"
    if "e" in text and abs(value) >= 1.0:
        text = f"{value:.0f}"
    return text


def _centre_wavelength_um(sim):
    """The free-space wavelength of the sources' carrier, or None when the
    simulation has no source or its sources do not share one carrier (at
    the precision shown)."""
    shown = set()
    for source in getattr(sim, "sources", None) or ():
        freq = float(source.source_time.freq0_hz)
        if not (math.isfinite(freq) and freq > 0.0):
            return None
        shown.add(_compact(c0 / freq * 1e6))
    return shown.pop() if len(shown) == 1 else None


def simulation_summary(sim) -> str:
    """A short description of ``sim``: its domain size and, when its sources
    share one carrier, their centre wavelength, both in microns to about
    three significant digits, such as ``12 x 4 x 2 um, 1.55 um``.

    Raises :class:`ValueError` when ``sim`` has no resolved domain size (three
    positive numbers), or whatever reading a malformed simulation raises."""
    size = getattr(sim, "size_um", None)
    size = tuple(size) if isinstance(size, (tuple, list)) else ()
    if len(size) != 3 or not all(
            isinstance(v, numbers.Real) and not isinstance(v, bool)
            and math.isfinite(v) and v > 0 for v in size):
        raise ValueError("the simulation has no resolved domain size")
    parts = [" x ".join(_compact(float(v)) for v in size) + " um"]
    try:
        wavelength = _centre_wavelength_um(sim)
    except (AttributeError, TypeError, ValueError):
        wavelength = None
    if wavelength is not None:
        parts.append(f"{wavelength} um")
    return clean_job_name(", ".join(parts))


def _file_name(value, suffixes) -> str | None:
    """The base name of the path ``value``, on one line, when it names a file
    with one of ``suffixes`` that is not a launcher, else None. Both
    separators split, whatever the platform, so no folder name survives. The
    caller cuts it to length, after the suffix was checked."""
    if not isinstance(value, str):
        return None
    name = _one_line(_SEPARATORS.split(value)[-1])
    stem, dot, suffix = name.rpartition(".")
    lowered = name.lower()
    if (not dot or not stem.strip() or lowered in _LAUNCHERS
            or lowered.startswith(_LAUNCHER_PREFIXES)
            or name.startswith("<") or "." + suffix.lower() not in suffixes):
        return None
    return name


def _notebook_name() -> str | None:
    """The notebook's file name, when this runs in an IPython kernel that
    knows it: the VS Code notebook extension defines ``__vsc_ipynb_file__``
    (the notebook's path) in the kernel's namespace; Jupyter Server 2
    (JupyterLab, Notebook 7) starts the kernel with ``JPY_SESSION_NAME``,
    which ipykernel copies into ``__session__``. The variable itself is read
    last, for a namespace that was reset."""
    ipython = sys.modules.get("IPython")
    get_ipython = getattr(ipython, "get_ipython", None)
    if not callable(get_ipython):
        return None
    shell = get_ipython()
    if shell is None:
        return None
    namespace = getattr(shell, "user_ns", None)
    candidates = []
    if isinstance(namespace, dict):
        candidates += [namespace.get("__vsc_ipynb_file__"),
                       namespace.get("__session__")]
    candidates.append(os.environ.get("JPY_SESSION_NAME"))
    for value in candidates:
        name = _file_name(value, _NOTEBOOK_SUFFIXES)
        if name:
            return name
    return None


def _inside(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:              # different drives, or relative and absolute
        return False


def _runtime_file(path: str) -> bool:
    """Whether ``path`` lies inside the interpreter, an installed package or
    this package: such a ``__main__`` is a launcher, never the user's script."""
    real = os.path.normcase(os.path.realpath(os.path.abspath(path)))
    if _PACKAGE_DIRS.intersection(_SEPARATORS.split(real)):
        return True
    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix,
             sys.base_exec_prefix, _PHOTONHUB_DIR}
    for root in roots:
        if root and _inside(real, os.path.normcase(os.path.realpath(root))):
            return True
    return False


def _in_ide_folder(path: str) -> bool:
    folders = [part.lower() for part in _SEPARATORS.split(path) if part]
    for i, folder in enumerate(folders[:-1]):
        after = folders[i + 1]
        if (folder.startswith(".") and folder not in (".", "..")
                and after == _EDITOR_EXTENSIONS):
            return True
        if folder == _JETBRAINS_REMOTE_HELPERS:
            return True
        if folder in _JETBRAINS_HELPERS and (
                after in _JETBRAINS_HELPER_PACKAGES
                or (i >= 2 and folders[i - 2] == "plugins"
                    and folders[i - 1].startswith("python"))):
            return True
    return False


def _ide_helper(path: str) -> bool:
    """Whether ``path`` lies in an IDE's own helper folder (see the comment
    on ``_EDITOR_EXTENSIONS``), as given or once links are resolved: such a
    ``__main__`` runs the user's code on its behalf and names nothing."""
    return (_in_ide_folder(path)
            or _in_ide_folder(os.path.realpath(os.path.abspath(path))))


def _script_name() -> str | None:
    """The file name of the script the interpreter runs, when it is the
    user's own: not a frozen application, a launcher, ``-c`` or standard
    input, nor a file inside the interpreter, an installed package or an
    IDE's helper folder."""
    if getattr(sys, "frozen", False):
        return None
    main = sys.modules.get("__main__")
    path = getattr(main, "__file__", None)
    if not isinstance(path, str) or not path:
        return None
    name = _file_name(path, _SCRIPT_SUFFIXES)
    if name is None or _runtime_file(path) or _ide_helper(path):
        return None
    return name


def default_job_name(sim) -> str:
    """The name a job submitted from here gets when the caller gives none.

    In order: the notebook's file name in an IPython kernel that knows it
    (VS Code, JupyterLab, Notebook 7); the file name of the script being run
    (``python ring_resonator.py``); :func:`simulation_summary` of ``sim``;
    :data:`FALLBACK_JOB_NAME`. Only base names are used, never a folder.
    The result is one cleaned line of at most :data:`MAX_JOB_NAME_CHARS`
    characters. Never raises: each step that fails falls through to the
    next."""
    for step in (_notebook_name, _script_name, lambda: simulation_summary(sim)):
        try:
            name = step()
        except Exception:  # noqa: BLE001, S112 - a name must never stop a submission
            continue
        if isinstance(name, str):
            name = clean_job_name(name)
            if name:
                return name
    return FALLBACK_JOB_NAME
