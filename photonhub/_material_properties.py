"""Material properties for the physics beyond optics, each with its source.

A library material may carry optional property groups: thermal (conductivity,
volumetric heat capacity, thermo-optic coefficient), semiconductor (the
carrier-plasma fits that apply to it, and the intrinsic density and the
mobilities a junction solve reads) and electrical (electrical conductivity
and static permittivity). Every number is a :class:`CitedValue`:
the value, the paper with its table or figure, and the conditions it holds
for. Nothing here reaches the wire document of a simulation.

The five types are exported from ``photonhub.multiphysics``. :data:`LIBRARY`
holds the groups of the built-in materials by entry name, and
:func:`material_of` reads which library material a resolved medium or
background came from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .materials import Material

__all__ = [
    "LIBRARY", "CitedValue", "ElectricalProperties", "MaterialProperties", "SemiconductorProperties",
    "ThermalProperties", "material_of",
]


@dataclass(frozen=True)
class CitedValue:
    """A number with its source.

    ``reference`` names the paper with its table or figure, or is the word
    ``"exact"`` for a value that is exact by definition (vacuum).
    ``conditions`` says what the value holds for: temperature, wavelength,
    film or bulk."""

    value: float
    reference: str
    conditions: str = ""

    def __post_init__(self) -> None:
        value = float(self.value)
        if not math.isfinite(value):
            raise ValueError("CitedValue.value must be finite")
        if not isinstance(self.reference, str) or not self.reference.strip():
            raise ValueError("CitedValue.reference must name the source of the value")
        if not isinstance(self.conditions, str):
            raise TypeError("CitedValue.conditions must be a string")
        object.__setattr__(self, "value", value)


def _cited_or_none(owner: str, name: str, value) -> None:
    if value is not None and not isinstance(value, CitedValue):
        raise TypeError(f"{owner}.{name} must be a CitedValue (the value with its source) or None, "
                        f"got {type(value).__name__}")


@dataclass(frozen=True)
class ThermalProperties:
    """Thermal properties of a material: the thermal conductivity in
    W/(m K), the volumetric heat capacity in J/(m^3 K) and the thermo-optic
    coefficient dn/dT in 1/K. An absent value is ``None``."""

    conductivity_w_per_m_k: CitedValue | None = None
    heat_capacity_j_per_m3_k: CitedValue | None = None
    dn_dt_per_k: CitedValue | None = None

    def __post_init__(self) -> None:
        for name in ("conductivity_w_per_m_k", "heat_capacity_j_per_m3_k", "dn_dt_per_k"):
            _cited_or_none("ThermalProperties", name, getattr(self, name))


@dataclass(frozen=True)
class SemiconductorProperties:
    """Semiconductor properties of a material. ``carrier_models`` names the
    carrier-plasma fits that apply to it, by their names in
    ``photonhub.perturbation.CARRIER_MODELS``.

    The junction solve reads the rest: ``intrinsic_density_cm3``, the
    intrinsic carrier density at the temperature the value's conditions name;
    and the two mobilities in cm^2/(V s), which the series resistance of a
    modulator reads (give the values for the doping of the device). The
    static permittivity is an electrical property
    (:class:`ElectricalProperties`). An absent value is ``None``; a value
    given is positive."""

    carrier_models: tuple[str, ...] = ()
    intrinsic_density_cm3: CitedValue | None = None
    electron_mobility_cm2_per_v_s: CitedValue | None = None
    hole_mobility_cm2_per_v_s: CitedValue | None = None

    def __post_init__(self) -> None:
        if isinstance(self.carrier_models, str):
            raise TypeError("SemiconductorProperties.carrier_models must be a tuple of model names, "
                            "not one string")
        models = tuple(self.carrier_models)
        if any(not isinstance(m, str) or not m for m in models):
            raise TypeError("SemiconductorProperties.carrier_models must hold model names")
        object.__setattr__(self, "carrier_models", models)
        for name in _SEMICONDUCTOR_VALUES:
            value = getattr(self, name)
            _cited_or_none("SemiconductorProperties", name, value)
            if value is not None and not value.value > 0.0:
                raise ValueError(f"SemiconductorProperties.{name} must be positive, got {value.value}")


# the numbers of the semiconductor group, each positive when given
_SEMICONDUCTOR_VALUES = ("intrinsic_density_cm3", "electron_mobility_cm2_per_v_s", "hole_mobility_cm2_per_v_s")


@dataclass(frozen=True)
class ElectricalProperties:
    """Electrical properties of a material: ``conductivity_s_per_m``, the
    electrical conductivity in S/m, and ``static_permittivity``, the relative
    permittivity at low frequency, which the junction solve reads for a
    semiconductor and for the insulators around it. An absent value is
    ``None``; a conductivity given is not negative and a permittivity given
    is positive."""

    conductivity_s_per_m: CitedValue | None = None
    static_permittivity: CitedValue | None = None

    def __post_init__(self) -> None:
        for name in ("conductivity_s_per_m", "static_permittivity"):
            _cited_or_none("ElectricalProperties", name, getattr(self, name))
        if self.conductivity_s_per_m is not None and self.conductivity_s_per_m.value < 0.0:
            raise ValueError("ElectricalProperties.conductivity_s_per_m must not be negative, got "
                             f"{self.conductivity_s_per_m.value}")
        if self.static_permittivity is not None and not self.static_permittivity.value > 0.0:
            raise ValueError("ElectricalProperties.static_permittivity must be positive, got "
                             f"{self.static_permittivity.value}")


@dataclass(frozen=True)
class MaterialProperties:
    """The property groups a material carries. A group it does not carry is
    ``None``."""

    thermal: ThermalProperties | None = None
    semiconductor: SemiconductorProperties | None = None
    electrical: ElectricalProperties | None = None

    def __post_init__(self) -> None:
        if self.thermal is not None and not isinstance(self.thermal, ThermalProperties):
            raise TypeError("MaterialProperties.thermal must be a ThermalProperties or None")
        if self.semiconductor is not None and not isinstance(self.semiconductor, SemiconductorProperties):
            raise TypeError("MaterialProperties.semiconductor must be a SemiconductorProperties or None")
        if self.electrical is not None and not isinstance(self.electrical, ElectricalProperties):
            raise TypeError("MaterialProperties.electrical must be an ElectricalProperties or None")


#: The property groups of the built-in materials, by library entry name.
#: Each number is the printed value of the table its reference names, at the
#: row and the column its conditions name. These values were read from the
#: cited papers themselves, not from the refractiveindex.info database that
#: ``materials.py`` credits for its data files. A value whose paper has not
#: been read is not here: a region of that material is given its properties
#: with ``Material.with_properties``.
LIBRARY: dict[str, MaterialProperties] = {
    "Vacuum": MaterialProperties(thermal=ThermalProperties(dn_dt_per_k=CitedValue(0.0, "exact"))),
    "Si": MaterialProperties(
        thermal=ThermalProperties(dn_dt_per_k=CitedValue(
            1.87e-4,
            "B. J. Frey, D. B. Leviton, T. J. Madison, Temperature-dependent refractive index of "
            "silicon and germanium, Proc. SPIE 6273, 62732J (2006), doi:10.1117/12.672850, Table 4",
            "1.5 um, 295 K, the warmest column of the table; bulk crystal, optical-grade silicon "
            "prisms, the absolute index by minimum deviation. The value is the derivative of a fit "
            "at the warm end of the measured range, good to about 5 %. It holds near room "
            "temperature and near 1.5 um, and it rises with temperature.")),
        semiconductor=SemiconductorProperties(
            carrier_models=("nedeljkovic2011_1550", "soref_bennett1987_1550"))),
    "SiO2": MaterialProperties(
        thermal=ThermalProperties(dn_dt_per_k=CitedValue(
            8.57e-6,
            "D. B. Leviton, B. J. Frey, Temperature-dependent absolute refractive index "
            "measurements of synthetic fused silica, Proc. SPIE 6273, 62732K (2006), "
            "doi:10.1117/12.672853, Table 6",
            "1.5 um, 300 K; bulk synthetic fused silica prisms cut from one boule of a commercial "
            "grade, which the paper names; the absolute index by minimum deviation. The value is "
            "the derivative of a fit at the warm end of the measured range, good to about 5 %. It "
            "holds near room temperature and near 1.5 um, and it rises with temperature. It is for "
            "bulk glass: a deposited or thermally grown oxide film can read higher."))),
}


def material_of(medium_or_background) -> Material | None:
    """The library material a medium or a background was resolved from, or
    ``None``: a medium or a background built by hand, or read from a file,
    has none. So has one pickled by an SDK from before the reference: it
    loads with no private state, which is read here as an empty one."""
    private = getattr(medium_or_background, "__pydantic_private__", None) or {}
    return private.get("_material")
