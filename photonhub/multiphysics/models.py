"""Device models: what a circuit needs from an active device, in one
self-describing JSON document.

A :class:`DeviceModel` is the active counterpart of ``SMatrixModel``, which
stays the passive case: typed ports, tables against the excitation, a small
equivalent circuit for the dynamics, the ranges the tables cover and where
it all came from. A recipe's result writes one with ``to_model()``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

import numpy as np

from ._errors import MultiphysicsError
from ._field_io import (
    checks_from_document,
    checks_to_document,
    read_json,
    require_format,
    write_json,
)
from .fields import Check, _plain

if TYPE_CHECKING:
    import xarray

__all__ = ["DeviceModel"]

_FORMAT = "photonhub-device-model"
_FORMAT_VERSION = 1
_PORT_KINDS = ("optical", "electrical")


def _table(name: str, table) -> xarray.DataArray:
    """``table`` as a one- or more-dimensional labelled array of finite real
    numbers, every dimension with its coordinate. A complex array is
    refused: the document holds real numbers, and saving one would drop its
    imaginary part."""
    import xarray as xr

    if not isinstance(table, xr.DataArray):
        raise TypeError(f"DeviceModel.tables[{name!r}] must be an xarray.DataArray")
    if table.ndim == 0 or any(dim not in table.coords for dim in table.dims):
        raise ValueError(f"DeviceModel.tables[{name!r}] needs at least one dimension, each with its coordinate")
    if np.iscomplexobj(table.values):
        raise ValueError(f"DeviceModel.tables[{name!r}] holds complex numbers, and the model's document holds real "
                         "ones only: saving it would drop the imaginary part. Give the real and the imaginary part "
                         "as two real tables (a modulator gives its phase per length and its loss).")
    if not np.all(np.isfinite(np.asarray(table.values, dtype=np.float64))):
        raise ValueError(f"DeviceModel.tables[{name!r}] must hold finite real numbers")
    return table.copy(deep=True)


def _table_to_document(table) -> dict:
    return {
        "dims": list(table.dims),
        "coords": {dim: np.asarray(table.coords[dim].values, dtype=np.float64).tolist() for dim in table.dims},
        "coord_units": {dim: table.coords[dim].attrs.get("units") for dim in table.dims},
        "values": np.asarray(table.values, dtype=np.float64).tolist(),
        "units": table.attrs.get("units"),
    }


def _table_from_document(name: str, document: dict):
    import xarray as xr

    dims = list(document["dims"])
    coords = {dim: (dim, np.asarray(document["coords"][dim], dtype=np.float64),
                    {"units": document["coord_units"][dim]} if document["coord_units"].get(dim) else {})
              for dim in dims}
    attrs = {"units": document["units"]} if document.get("units") else {}
    return xr.DataArray(np.asarray(document["values"], dtype=np.float64), dims=dims, coords=coords, name=name,
                        attrs=attrs)


@dataclass(frozen=True, eq=False)
class DeviceModel:
    """A device as a circuit sees it.

    ``kind`` names the device (``"phase_shifter"``,
    ``"depletion_modulator"``). ``ports`` holds ``(name, kind)`` pairs: the
    optical ports by the names the layout and the simulation give them, and
    the electrical terminals by the names the recipe gives them (a heater by
    its structure's name, a modulator's ``anode`` and ``cathode``); ``kind``
    is ``"optical"`` or ``"electrical"``. ``tables`` maps a name to a
    labelled array of real numbers against the excitation: a heater's
    ``phase_rad`` over ``power_mw``, a modulator's figures over ``bias_v``.
    A complex quantity goes in as two real tables; a complex table is
    refused, since its file would keep the real part only. ``circuit`` holds
    the small equivalent circuit, numbers in SI units in their names: a
    modulator's ``series_resistance_ohm_m``; a heater's
    ``time_constant_s``, the time at which its guide's warming after a step
    crosses ``1 - 1/e`` of its rise. That response has many poles: a
    one-pole circuit with this time matches the crossing, not the whole
    response, whose slowest pole is longer.
    ``validity`` says what the tables cover: the range of each table's axes
    and the conditions they hold at. ``provenance`` holds the digests of the
    result, the simulation and the process (``None`` until a process
    exists) and the PhotonHub version. ``checks`` are the result's checks,
    the summary of what was verified.

    ``save`` writes one JSON document, ``"format": "photonhub-device-model"``,
    and two saves of one model are byte-equal; ``load`` reads it back."""

    kind: str
    ports: tuple[tuple[str, str], ...]
    tables: Mapping[str, xarray.DataArray]
    circuit: Mapping[str, float] = field(default_factory=dict)
    validity: Mapping[str, object] = field(default_factory=dict)
    provenance: Mapping[str, object] = field(default_factory=dict)
    checks: tuple[Check, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError("DeviceModel.kind must name the device")
        ports = []
        for item in tuple(self.ports):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise TypeError(f"DeviceModel.ports holds (name, kind) pairs, got {item!r}")
            name, kind = item
            if not isinstance(name, str) or not name:
                raise ValueError(f"a port of the device model needs a name, got {name!r}")
            if kind not in _PORT_KINDS:
                raise ValueError(f"port {name!r} is of kind {kind!r}; the kinds are {list(_PORT_KINDS)}")
            ports.append((name, kind))
        if len({name for name, _kind in ports}) != len(ports):
            raise ValueError("each port of the device model has its own name")
        if not isinstance(self.tables, Mapping):
            raise TypeError("DeviceModel.tables must map a name to an xarray.DataArray")
        tables = {str(name): _table(str(name), table) for name, table in self.tables.items()}
        circuit = {}
        for name, value in dict(self.circuit).items():
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"DeviceModel.circuit[{name!r}] must be finite")
            circuit[str(name)] = value
        checks = tuple(self.checks)
        if any(not isinstance(check, Check) for check in checks):
            raise TypeError("DeviceModel.checks must hold Check objects")
        set_ = object.__setattr__
        set_(self, "ports", tuple(ports))
        set_(self, "tables", tables)
        set_(self, "circuit", circuit)
        set_(self, "validity", _plain(self.validity, "DeviceModel.validity"))
        set_(self, "provenance", _plain(self.provenance, "DeviceModel.provenance"))
        set_(self, "checks", checks)

    def _document(self) -> dict:
        return {
            "format": _FORMAT, "format_version": _FORMAT_VERSION, "kind": self.kind,
            "ports": [{"name": name, "kind": kind} for name, kind in self.ports],
            "tables": {name: _table_to_document(table) for name, table in self.tables.items()},
            "circuit": dict(self.circuit), "validity": self.validity, "provenance": self.provenance,
            "checks": checks_to_document(self.checks),
        }

    def save(self, path) -> Path:
        """Write the model to ``path`` as one JSON document (suffix
        ``.json``) and return the path."""
        path = Path(path)
        if path.suffix.lower() != ".json":
            raise ValueError(f"cannot save a device model to {path.name!r}: the model is one JSON document, so "
                             "the file needs the suffix .json")
        return write_json(path, self._document())

    @classmethod
    def load(cls, path) -> DeviceModel:
        """The model :meth:`save` wrote to ``path``."""
        path = Path(path)
        document = read_json(path)
        require_format(document, _FORMAT, (_FORMAT_VERSION,), source=path.name)
        try:
            return cls(kind=document["kind"],
                       ports=tuple((p["name"], p["kind"]) for p in document["ports"]),
                       tables={name: _table_from_document(name, table) for name, table in document["tables"].items()},
                       circuit=document["circuit"], validity=document["validity"],
                       provenance=document["provenance"], checks=checks_from_document(document["checks"]))
        except (KeyError, TypeError, ValueError) as exc:
            what = f"no {exc}" if isinstance(exc, KeyError) else str(exc)
            raise MultiphysicsError(
                "multiphysics-file-format",
                f"{path.name} says it is {_FORMAT!r} version {_FORMAT_VERSION} but does not hold such a model: "
                f"{what}") from exc
