"""Open a simulation or its recorded results in the local browser inspector."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import threading
import time
from typing import TYPE_CHECKING
import webbrowser

if TYPE_CHECKING:
    from .components import Simulation
    from .data import RunResult


def _ui_directory(ui_dir: str | Path | None = None) -> Path:
    if ui_dir is not None:
        candidates = [Path(ui_dir).expanduser().resolve()]
    else:
        candidates = [
            Path(__file__).parent / "viz" / "_ui",
            Path(__file__).resolve().parents[2] / "desktop" / "ui" / "dist",
        ]
    for candidate in candidates:
        if (candidate / "index.html").is_file():
            return candidate
    raise FileNotFoundError(
        "The browser viewer assets are missing. Reinstall the PhotonHub wheel; "
        "source developers can run `npm ci --prefix desktop/ui` and "
        "`npm run build --prefix desktop/ui`, or pass ui_dir=."
    )


class Viewer:
    """A running loopback inspector. Call :meth:`close` to stop it.

    The service lives in this Python process. Use ``block=True`` in a script
    to keep it available until Ctrl-C, or ``block=False`` in an interactive
    Python/notebook session. Closing the browser tab does not stop the service.
    """

    def __init__(self, server, listener, workspace):
        self.url = f"http://127.0.0.1:{listener.getsockname()[1]}/?inspect=1"
        self._server = server
        self._listener = listener
        self._workspace = workspace
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run, name="photonhub-viewer", daemon=True)

    def _run(self) -> None:
        try:
            self._server.run(sockets=[self._listener])
        except BaseException as exc:
            self._error = exc

    def _start(self) -> None:
        self._thread.start()
        deadline = time.monotonic() + 30
        while not self._server.started:
            if not self._thread.is_alive():
                self.close()
                raise RuntimeError("The local browser viewer failed to start") from self._error
            if time.monotonic() >= deadline:
                self.close()
                raise TimeoutError("The local browser viewer did not become ready")
            time.sleep(0.01)

    def close(self) -> None:
        """Stop the service and remove its temporary workspace."""
        self._server.should_exit = True
        if self._thread.ident is not None:
            self._thread.join(timeout=10)
        if self._thread.is_alive():
            raise TimeoutError("The local browser viewer is still stopping")
        self._listener.close()
        self._workspace.cleanup()

    def wait(self) -> None:
        """Keep a script alive until Ctrl-C, then close the viewer."""
        try:
            while self._thread.is_alive():
                self._thread.join(timeout=0.2)
            if self._error is not None:
                raise RuntimeError("The local browser viewer stopped unexpectedly") from self._error
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def __enter__(self) -> Viewer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Viewer(url={self.url!r})"


def view(
    target: Simulation | RunResult | str | Path,
    *,
    port: int = 0,
    open_browser: bool = True,
    block: bool = True,
    ui_dir: str | Path | None = None,
) -> Viewer:
    """Inspect a simulation or result in the local browser, without running it.

    ``target`` accepts a ``Simulation``, ``RunResult``, saved simulation JSON,
    result directory, ``manifest.json``, or HDF5 result file. The inspector is
    read-only: it cannot save settings, execute notebook cells, or submit runs.
    No local solver is required to inspect settings or existing results.

    Install ``photonhub[viewer]`` for viewer dependencies. Published wheels carry
    the compiled UI; users need neither Node.js nor the desktop application.
    ``port=0`` selects a free loopback port. The browser opens after the service
    is ready. Pass ``open_browser=False`` to use the returned ``Viewer.url``.

    By default this blocks until Ctrl-C (like a plotting window). In a notebook
    or interactive session use ``viewer = ph.view(sim, block=False)`` and later
    ``viewer.close()``. The service stops when its Python process exits.
    """
    from .components import Simulation
    from .data import RunResult

    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("port must be an integer between 0 and 65535")
    for name in ("fastapi", "uvicorn", "plotly"):
        if importlib.util.find_spec(name) is None:
            raise ImportError(
                'The browser viewer requires optional dependencies; '
                'install them with `python -m pip install "photonhub[viewer]"`.')
    assets = _ui_directory(ui_dir)
    simulation = None
    result_path = None
    if isinstance(target, Simulation):
        simulation = target
    elif isinstance(target, RunResult):
        # Preserve HDF5's source file rather than reopening its parent folder.
        result_path = target._source
    elif isinstance(target, (str, Path)):
        path = Path(target).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_file() and path.suffix.lower() == ".json" and path.name != "manifest.json":
            simulation = Simulation.from_file(path)
        else:
            result_path = path
    else:
        raise TypeError("view() expects a Simulation, RunResult, or saved file/directory path")

    import uvicorn
    from .viz.server import _create_listening_socket, create_app

    workspace = tempfile.TemporaryDirectory(prefix="photonhub-viewer-")
    listener = None
    viewer = None
    try:
        listener = _create_listening_socket(port)
        app = create_app(
            result_path, simulation=simulation, ui_dir=assets,
            run_root=workspace.name, inspection_only=True)
        server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=listener.getsockname()[1],
            log_level="warning", proxy_headers=False))
        viewer = Viewer(server, listener, workspace)
        viewer._start()
        if open_browser:
            webbrowser.open(viewer.url)
        if block:
            print(f"PhotonHub viewer: {viewer.url} (Ctrl-C to stop)")
            viewer.wait()
        return viewer
    except BaseException:
        if viewer is not None:
            viewer.close()
        else:
            if listener is not None:
                listener.close()
            workspace.cleanup()
        raise
