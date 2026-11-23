"""The HDF5 encoding of a field.

The file holds the document of ``_field_io`` with its arrays as datasets:
root attributes ``format = "photonhub-field"``, ``format_version = 1`` and
``meta_json`` (the JSON document of ``_field_io.field_to_document`` without
its arrays); datasets ``values``, ``coords_um/<axis>`` and, for a grid of
cells, ``edges_um/<axis>``. The arrays are stored as they are, so a field
saved here and the same field saved as ``.json`` load to equal fields.

``h5py`` is imported when a file is written or read, and without it the
``ImportError`` names the ``photonhub[hdf5]`` extra.

``_field_io`` calls the two functions below by these names for a ``.h5`` or
``.hdf5`` path.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import _field_io
from ._errors import MultiphysicsError
from .fields import Field, SampleGrid

__all__ = ["load_hdf5", "save_hdf5"]

_META = "meta_json"
_VALUES = "values"
_COORDS = "coords_um"
_EDGES = "edges_um"


def _h5py():
    """The ``h5py`` module, imported at the first file."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "a field is saved to and loaded from an HDF5 file with h5py, which is not installed; "
            "install it with: pip install 'photonhub[hdf5]', or use a .json path, which needs "
            "nothing more") from exc
    return h5py


def _meta(field) -> dict:
    """The document of ``field`` without its arrays: every key of
    ``_field_io.field_to_document`` but the values, and the grid without its
    coordinates and edges."""
    return {
        "format": _field_io.FIELD_FORMAT,
        "format_version": _field_io.FIELD_FORMAT_VERSION,
        "quantity": field.quantity,
        "unit": field.unit,
        "components": list(field.components),
        "grid": {"axes": list(field.grid.axes), "fixed_um": dict(field.grid.fixed_um)},
        "index_order": [*field.grid.axes, *(["component"] if field.components else [])],
        "checks": _field_io.checks_to_document(field.checks),
        "provenance": _field_io.provenance_to_document(field.provenance),
    }


def save_hdf5(field: Field, path: Path) -> Path:
    """Write ``field`` to the HDF5 file ``path`` and return the path. The
    folder is created when it does not exist, and a file already there is
    replaced."""
    h5py = _h5py()
    path = Path(path)
    try:
        text = json.dumps(_meta(field), sort_keys=True, allow_nan=False)
    except ValueError as exc:
        raise ValueError(
            f"cannot write {path.name}: it holds a number that is not finite (a check's value or "
            "tolerance, or a setting), and the document of a field carries finite numbers only") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = field.grid
    with h5py.File(path, "w") as file:
        file.attrs["format"] = _field_io.FIELD_FORMAT
        file.attrs["format_version"] = _field_io.FIELD_FORMAT_VERSION
        file.attrs[_META] = text
        file.create_dataset(_VALUES, data=field.values)
        for axis, coords in zip(grid.axes, grid.coords_um):
            file.create_dataset(f"{_COORDS}/{axis}", data=coords)
        for axis, edges in zip(grid.axes, grid.edges_um or ()):
            file.create_dataset(f"{_EDGES}/{axis}", data=edges)
    return path


def _attribute(file, name):
    """A root attribute as a plain Python value, or ``None`` when the file
    has none of that name."""
    value = file.attrs.get(name)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _array(file, name: str) -> np.ndarray:
    """The dataset ``name`` of ``file`` as an array of numbers."""
    item = file[name]
    if not hasattr(item, "dtype") or not hasattr(item, "shape"):
        raise ValueError(f"{name} is a group, not a dataset")
    array = np.asarray(item[()])
    if array.dtype.kind not in "fciu":
        raise ValueError(f"the dataset {name} holds {array.dtype}, not numbers")
    return array


def _read(file, source: str) -> Field:
    found = {"format": _attribute(file, "format"), "format_version": _attribute(file, "format_version")}
    versions = (_field_io.FIELD_FORMAT_VERSION,)
    _field_io.require_format(found, _field_io.FIELD_FORMAT, versions, source=source)
    try:
        text = _attribute(file, _META)
        if not isinstance(text, str):
            raise ValueError(f"it has no {_META} attribute")
        meta = json.loads(text)
        _field_io.require_format(meta, _field_io.FIELD_FORMAT, versions, source=f"the {_META} of {source}")
        axes = tuple(meta["grid"]["axes"])
        coords = tuple(_array(file, f"{_COORDS}/{axis}") for axis in axes)
        edges = tuple(_array(file, f"{_EDGES}/{axis}") for axis in axes) if _EDGES in file else None
        grid = SampleGrid(axes=axes, coords_um=coords, fixed_um=dict(meta["grid"].get("fixed_um") or {}),
                          edges_um=edges)
        components = tuple(meta["components"])
        order = [*grid.axes, *(["component"] if components else [])]
        if list(meta["index_order"]) != order:
            raise ValueError(f"index_order {meta['index_order']!r} is not {order!r}")
        return Field(quantity=meta["quantity"], unit=meta["unit"], grid=grid, values=_array(file, _VALUES),
                     components=components, checks=_field_io.checks_from_document(meta["checks"]),
                     provenance=_field_io.provenance_from_document(meta["provenance"]))
    except MultiphysicsError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        what = f"no {exc}" if isinstance(exc, KeyError) else str(exc)
        raise MultiphysicsError(
            "multiphysics-file-format",
            f"{source} says it is {_field_io.FIELD_FORMAT!r} version {_field_io.FIELD_FORMAT_VERSION} "
            f"but does not hold such a field: {what}") from exc


def load_hdf5(path: Path) -> Field:
    """The field stored in the HDF5 file ``path``. A file that is not HDF5,
    an unknown format or version, and content that is not such a field raise
    the file-format error."""
    h5py = _h5py()
    path = Path(path)
    try:
        file = h5py.File(path, "r")
    except (FileNotFoundError, PermissionError, IsADirectoryError):
        raise
    except OSError as exc:
        raise MultiphysicsError(
            "multiphysics-file-format",
            f"{path.name} is not an HDF5 file ({exc}); this package reads the HDF5 files it "
            "wrote") from exc
    with file:
        return _read(file, path.name)
