"""Storage of a :class:`~photonhub.multiphysics.fields.Field`.

One document, two encodings, chosen by the file's suffix:

- ``.json``: the document itself, written with sorted keys, one trailing
  newline and no NaN, so two saves of one field are byte-equal.
- ``.h5`` or ``.hdf5``: the same document with its arrays as datasets
  (``_field_hdf5``).

Any other suffix is refused. :func:`field_to_document` and
:func:`field_from_document` are the pair a result uses to embed a field in a
document of its own; the check, provenance and JSON helpers below serve such
a result too.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ._errors import MultiphysicsError
from .fields import Check, Field, Provenance, SampleGrid

__all__ = [
    "FIELD_FORMAT", "FIELD_FORMAT_VERSION", "checks_from_document", "checks_to_document",
    "field_from_document", "field_to_document", "load_field", "provenance_from_document",
    "provenance_to_document", "read_json", "require_format", "save_field", "write_json",
]

FIELD_FORMAT = "photonhub-field"
FIELD_FORMAT_VERSION = 1

_JSON_SUFFIXES = (".json",)
_HDF5_SUFFIXES = (".h5", ".hdf5")
_CHECK_KEYS = ("name", "value", "tolerance", "passed", "detail")
_PROVENANCE_KEYS = ("inputs_sha256", "photonhub_version", "backend", "backend_version", "settings")


def require_format(document, name: str, versions, *, source: str = "the document") -> None:
    """Raise the file-format error unless ``document`` is a mapping whose
    ``format`` is ``name`` and whose ``format_version`` is one of
    ``versions``. The message says what was found and what is read."""
    reads = f"this package reads {name!r} version {', '.join(str(v) for v in versions)}"
    if not isinstance(document, dict):
        raise MultiphysicsError(
            "multiphysics-file-format",
            f"{source} holds a {type(document).__name__}, not a document with a format; {reads}")
    found, version = document.get("format"), document.get("format_version")
    if found != name or type(version) is not int or version not in versions:
        raise MultiphysicsError(
            "multiphysics-file-format",
            f"{source} has format {found!r} version {version!r}; {reads}")


def checks_to_document(checks) -> list:
    """The checks as a list of plain mappings, one per check."""
    return [{key: getattr(check, key) for key in _CHECK_KEYS} for check in checks]


def checks_from_document(items) -> tuple:
    """The checks :func:`checks_to_document` wrote."""
    return tuple(Check(**{key: item[key] for key in _CHECK_KEYS}) for item in items)


def provenance_to_document(provenance):
    """The provenance as a plain mapping, or ``None``."""
    if provenance is None:
        return None
    document = {key: getattr(provenance, key) for key in _PROVENANCE_KEYS}
    document["settings"] = dict(provenance.settings)
    return document


def provenance_from_document(document):
    """The provenance :func:`provenance_to_document` wrote."""
    if document is None:
        return None
    return Provenance(**{key: document[key] for key in _PROVENANCE_KEYS})


def field_to_document(field) -> dict:
    """The field as one self-describing document of plain JSON types. A
    complex field stores its real and imaginary parts apart; a real one has
    ``values_imag`` null. ``index_order`` names the axes of the value arrays."""
    values = field.values
    return {
        "format": FIELD_FORMAT,
        "format_version": FIELD_FORMAT_VERSION,
        "quantity": field.quantity,
        "unit": field.unit,
        "components": list(field.components),
        "grid": field.grid.to_dict(),
        "values_real": values.real.tolist(),
        "values_imag": values.imag.tolist() if np.iscomplexobj(values) else None,
        "index_order": [*field.grid.axes, *(["component"] if field.components else [])],
        "checks": checks_to_document(field.checks),
        "provenance": provenance_to_document(field.provenance),
    }


def field_from_document(doc) -> Field:
    """The field :func:`field_to_document` describes. An unknown format or
    version, or content that is not such a document, raises the file-format
    error."""
    return _field_from(doc, "the document")


def _field_from(document, source: str) -> Field:
    """:func:`field_from_document`, naming ``source`` in its errors."""
    require_format(document, FIELD_FORMAT, (FIELD_FORMAT_VERSION,), source=source)
    try:
        grid = SampleGrid.from_dict(document["grid"])
        components = tuple(document["components"])
        order = [*grid.axes, *(["component"] if components else [])]
        if list(document["index_order"]) != order:
            raise ValueError(f"index_order {document['index_order']!r} is not {order!r}")
        real = np.asarray(document["values_real"], dtype=np.float64)
        if document["values_imag"] is None:
            values = real
        else:
            imag = np.asarray(document["values_imag"], dtype=np.float64)
            if imag.shape != real.shape:
                raise ValueError(f"values_real has shape {real.shape} and values_imag {imag.shape}")
            values = np.empty(real.shape, dtype=np.complex128)
            values.real = real
            values.imag = imag
        return Field(quantity=document["quantity"], unit=document["unit"], grid=grid, values=values,
                     components=components, checks=checks_from_document(document["checks"]),
                     provenance=provenance_from_document(document["provenance"]))
    except MultiphysicsError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        what = f"no {exc}" if isinstance(exc, KeyError) else str(exc)
        raise MultiphysicsError(
            "multiphysics-file-format",
            f"{source} says it is {FIELD_FORMAT!r} version {FIELD_FORMAT_VERSION} but does not hold "
            f"such a field: {what}") from exc


def write_json(path, document) -> Path:
    """Write ``document`` to ``path`` the one way every document of the
    package is written: sorted keys, one-space indent, one trailing newline,
    no NaN. The folder is created when it does not exist."""
    path = Path(path)
    try:
        text = json.dumps(document, indent=1, sort_keys=True, allow_nan=False) + "\n"
    except ValueError as exc:
        raise ValueError(
            f"cannot write {path.name}: it holds a number that is not finite (a check's value or "
            "tolerance, or a setting), and a JSON document carries finite numbers only") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def read_json(path):
    """The JSON content of ``path``. A file that is not JSON raises the
    file-format error."""
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MultiphysicsError(
            "multiphysics-file-format",
            f"{path.name} is not a JSON document ({exc}); this package reads the JSON documents "
            "it wrote") from exc


def _encoding(path: Path, action: str) -> str:
    suffix = path.suffix.lower()
    if suffix in _JSON_SUFFIXES:
        return "json"
    if suffix in _HDF5_SUFFIXES:
        return "hdf5"
    found = repr(suffix) if suffix else "no suffix"
    raise ValueError(
        f"cannot {action} {path.name!r}: the suffix decides the encoding, .json or "
        f".h5/.hdf5 (the latter needs the photonhub[hdf5] extra), and {found} is neither")


def save_field(field, path) -> Path:
    """Write ``field`` to ``path`` in the encoding its suffix names and
    return the path."""
    path = Path(path)
    if _encoding(path, "save a field to") == "json":
        return write_json(path, field_to_document(field))
    from . import _field_hdf5

    return _field_hdf5.save_hdf5(field, path)


def load_field(path) -> Field:
    """The field stored at ``path``, in the encoding its suffix names."""
    path = Path(path)
    if _encoding(path, "load a field from") == "json":
        return _field_from(read_json(path), path.name)
    from . import _field_hdf5

    return _field_hdf5.load_hdf5(path)
