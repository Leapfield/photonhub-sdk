"""Bundle the compiled browser UI into wheels, sdists, and the SDK mirror.

Only maintainers building from the monorepo need npm. The sdist and mirror
carry the same precompiled files as the wheel and build without Node.js.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def viewer_files(directory: Path) -> list[Path]:
    """Select runtime assets and notices; never publish build stamps or maps."""
    required = [directory / name for name in (
        "index.html", "VIEWER-LICENSE.txt", "THIRD-PARTY-NOTICES.txt")]
    for path in required:
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"The SDK source archive is missing its compiled browser UI or notices: {path.name}")
    allowed_assets = {".js", ".css", ".woff", ".woff2", ".ttf", ".svg", ".png", ".jpg", ".webp", ".ico"}
    assets = sorted(path for path in (directory / "assets").rglob("*")
                    if path.is_file() and not path.is_symlink()
                    and path.suffix.lower() in allowed_assets
                    and not any(part.startswith(".") for part in path.relative_to(directory).parts))
    if not any(path.suffix == ".js" for path in assets):
        raise RuntimeError("The SDK source archive is missing its compiled browser JavaScript")
    return [*required, *assets]


def _licenses(ui: Path) -> str:
    packages = json.loads((ui / "package-lock.json").read_text())["packages"]
    notices = ["PhotonHub browser viewer: third-party notices\n",
               (ui / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")]
    for location, metadata in sorted(packages.items()):
        if not location or metadata.get("dev") or metadata.get("devOptional"):
            continue
        name = location.rsplit("node_modules/", 1)[-1]
        directory = ui / location
        files = sorted(path for path in directory.rglob("*") if path.is_file() and re.match(
            r"^(licen[cs]e|copying|notice|copyright|authors)(?:[._-]|$)", path.name, re.I))
        if not files and name == "react-remove-scroll-bar":
            files = [ui / "node_modules/react-remove-scroll/LICENSE"]
        if not files:
            raise RuntimeError(f"Viewer dependency {name} has no installed license text")
        notices.append(f"\n{'=' * 72}\n{name} {metadata['version']}\n")
        for path in files:
            notices.append(f"\n--- {path.relative_to(ui).as_posix()} ---\n")
            notices.append(path.read_text(encoding="utf-8"))
    return "\n".join(notices)


def build_viewer(output: Path | None = None) -> Path:
    package_root = Path(__file__).resolve().parent
    ui = package_root.parent / "desktop" / "ui"
    if ui.is_dir():
        npm = shutil.which("npm")
        if npm is None:
            raise RuntimeError("Building the SDK from the monorepo requires npm for its browser UI")
        lock_hash = hashlib.sha256((ui / "package-lock.json").read_bytes()).hexdigest()
        lock_stamp = ui / "node_modules" / ".photonhub-lock"
        if not lock_stamp.is_file() or lock_stamp.read_text() != lock_hash:
            subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=ui, check=True)
            lock_stamp.write_text(lock_hash)
        sources = sorted(path for path in [*ui.iterdir(), *(ui / "src").rglob("*")] if path.is_file()
                         and path.suffix in {".ts", ".tsx", ".css", ".html", ".json", ".js"})
        digest = hashlib.sha256()
        for path in sources:
            digest.update(path.relative_to(ui).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
        for path in (Path(__file__), ui / "LICENSE", ui / "THIRD-PARTY-NOTICES.txt"):
            digest.update(path.read_bytes())
        source_hash = digest.hexdigest()
        bundled = ui / "dist"
        stamp = bundled / ".photonhub-source"
        if (not stamp.is_file() or stamp.read_text() != source_hash
                or not (bundled / "index.html").is_file()
                or not (bundled / "THIRD-PARTY-NOTICES.txt").is_file()
                or not (bundled / "VIEWER-LICENSE.txt").is_file()):
            subprocess.run([npm, "run", "build"], cwd=ui, check=True)
            (bundled / "THIRD-PARTY-NOTICES.txt").write_text(_licenses(ui), encoding="utf-8")
            shutil.copyfile(ui / "LICENSE", bundled / "VIEWER-LICENSE.txt")
            stamp.write_text(source_hash)
    else:
        bundled = package_root / "photonhub" / "viz" / "_ui"
    files = viewer_files(bundled)
    if output is not None:
        for path in files:
            destination = output / path.relative_to(bundled)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
        return output
    return bundled


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(build_viewer(args.output))
else:
    from hatchling.builders.hooks.plugin.interface import BuildHookInterface

    class CustomBuildHook(BuildHookInterface):
        def initialize(self, version, build_data):
            # Private solver runtimes install from a raw SDK-only source copy.
            # They have no browser frontend or npm and explicitly omit the UI.
            # Published source archives must always retain the complete UI.
            if self.target_name == "wheel" and os.environ.get("PHOTONHUB_BUILD_VIEWER") == "0":
                return
            if version != "editable":
                bundled = build_viewer()
                # In an sdist or mirror these files already live in the package.
                # Force-including them again would create duplicate wheel paths.
                if bundled != Path(self.root) / "photonhub" / "viz" / "_ui":
                    for path in viewer_files(bundled):
                        relative = path.relative_to(bundled).as_posix()
                        build_data["force_include"][str(path)] = f"photonhub/viz/_ui/{relative}"
