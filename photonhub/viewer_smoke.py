"""Check an installed SDK viewer with ``python -m photonhub.viewer_smoke``.

Run after installing ``photonhub[viewer]`` on a clean machine. This checks the
packaged frontend and local HTTP API without Node.js, a browser binary, a
source checkout, a solver, or cloud access. Its tiny recorded fixture is
synthetic transport data, not a numerical validation of the solver.
"""

from __future__ import annotations

import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import socket
import tempfile
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import build_opener, ProxyHandler, Request

import numpy as np

import photonhub as ph


class _Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths: list[str] = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        path = attributes.get("src") if tag == "script" else (
            attributes.get("href") if tag == "link" and attributes.get("rel") == "stylesheet" else None)
        if path:
            self.paths.append(path)


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    """Check installed assets, settings/results reads, API limits and cleanup."""
    assets = Path(ph.__file__).resolve().parent / "viz" / "_ui"
    for name in ("index.html", "VIEWER-LICENSE.txt", "THIRD-PARTY-NOTICES.txt"):
        _require((assets / name).is_file(), f"Installed viewer asset is missing: {name}")
    _require("Apache License" in (assets / "VIEWER-LICENSE.txt").read_text(encoding="utf-8"),
             "The browser UI license is missing")
    _require("Copyright (c) 2023 shadcn" in (assets / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8"),
             "Source-derived UI component attribution is missing")

    opener = build_opener(ProxyHandler({}))

    def request(viewer, path, method="GET"):
        req = Request(urljoin(viewer.url, path), method=method)
        try:
            with opener.open(req, timeout=30) as response:
                return response.status, response.read()
        except HTTPError as exc:
            return exc.code, exc.read()

    def get_json(viewer, path):
        status, body = request(viewer, path)
        _require(status == 200, f"{path}: HTTP {status}: {body[:300]!r}")
        return json.loads(body)

    sim = ph.Simulation(
        size_um=(0.2, 0.2, 0.2), grid=ph.UniformMesh(dl_um=0.05),
        boundaries=ph.Boundaries(x="periodic", y="periodic", z="periodic"))
    expected = sim.to_wire_dict()

    def inspect(target, result=False, check_assets=False):
        with ph.view(target, open_browser=False, block=False, ui_dir=assets) as viewer:
            port = urlsplit(viewer.url).port
            get_json(viewer, "/api/health")
            if check_assets:
                status, body = request(viewer, "/")
                _require(status == 200, "Packaged index.html was not served")
                parser = _Assets()
                parser.feed(body.decode("utf-8"))
                _require(any(path.endswith(".js") for path in parser.paths), "No browser JavaScript in index.html")
                for path in parser.paths + ["/VIEWER-LICENSE.txt", "/THIRD-PARTY-NOTICES.txt"]:
                    status, body = request(viewer, path)
                    _require(status == 200 and len(body) > 0, f"Packaged asset could not be loaded: {path}")
            if result:
                session = get_json(viewer, "/api/session")
                _require(session["result_id"] and session["monitors"][0]["name"] == "probe", "Recorded monitor is missing")
                settings = get_json(viewer, "/api/result/spec")
                _require(settings["available"] and settings["geometry_status"] == "matched", "Recorded settings failed provenance")
                _require(settings["spec"] == expected, "Recorded settings changed")
                plot = get_json(viewer, "/api/monitor/probe/timeseries?field=Ez")
                _require(bool(plot["data"]), "Recorded timeseries plot is empty")
                get_json(viewer, "/api/result/checks")
                get_json(viewer, "/api/scene")
            else:
                _require(get_json(viewer, "/api/preview/status")["spec"] == expected, "Simulation settings changed")
                get_json(viewer, "/api/preview/scene")
                get_json(viewer, "/api/preview/eps?axis=z&pos=0.1")
            for path in ("/api/run", "/api/cloud/run", "/api/workspace/save", "/api/notebook/run-all"):
                _require(request(viewer, path, "POST")[0] == 403, f"Mutation was enabled: {path}")
            for path in ("/api/cloud/status", "/api/cloud/jobs", "/api/solver", "/api/notebook"):
                _require(request(viewer, path)[0] == 403, f"Non-viewer API was enabled: {path}")
        viewer.close()  # Explicit close remains safe after the context manager.
        with socket.socket() as probe:
            probe.settimeout(2)
            _require(probe.connect_ex(("127.0.0.1", port)) != 0, "Viewer listener remained open after close()")

    with tempfile.TemporaryDirectory(prefix="photonhub-viewer-smoke-") as tmp:
        directory = Path(tmp) / "recorded"
        directory.mkdir()
        settings = directory / "sim.json"
        sim.to_file(settings)
        np.array([0.0, 1.0, 0.0], dtype="<f4").tofile(directory / "probe.bin")
        (directory / "manifest.json").write_text(json.dumps({
            "manifest_version": "1", "schema_version": ph.SCHEMA_VERSION,
            "run": {"steps_run": 3, "dt_s": 1e-17},
            "grid": {"shape": [4, 4, 4], "dl_um": 0.05, "size_um": [0.2] * 3},
            "provenance": {"input_sha256": hashlib.sha256(settings.read_bytes()).hexdigest()},
            "monitors": [{
                "name": "probe", "type": "field_time", "file": "probe.bin",
                "dtype": "float32", "shape": [3, 1], "dims": ["sample", "component"],
                "components": ["Ez"], "sample_steps": [1, 2, 3], "dt_s": 1e-17,
            }],
        }), encoding="utf-8")
        h5 = ph.convert_to_hdf5(directory, Path(tmp) / "recorded.h5")
        before = {path.name: path.read_bytes() for path in directory.iterdir()}
        inspect(sim, check_assets=True)
        inspect(settings)
        for target in (directory, directory / "manifest.json", ph.RunResult(directory), h5, ph.RunResult(h5)):
            inspect(target, result=True)
        _require({path.name: path.read_bytes() for path in directory.iterdir()} == before,
                 "Inspection modified recorded files")
    print(f"Viewer smoke OK: PhotonHub {ph.__version__} from {Path(ph.__file__).resolve()}")
    print("Packaged assets, simulation/settings, raw/HDF5 results, read-only API, and shutdown passed.")


if __name__ == "__main__":
    main()
