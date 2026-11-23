"""Couplings to optics: a temperature or a carrier field becomes a change of
the optical index.

A coupling takes the domain and a field, because the material constants it
needs live in the domain's properties and a field loaded from disk does not
carry them. The field may be on any grid, and the result is an
:class:`~photonhub.multiphysics.IndexChange` on that grid: the coupling
applies its model at the field's own samples and resamples nothing. A
region's term holds the model's result at every sample of the field: the
thermo-optic coefficient of the region times the temperature rise there, or
the carrier fit's index and absorption change at the densities there. The
shipped route (``ph.mapped_medium``) forms its change the same way, at a
map's nodes, and the mode solver reads between them.

Which of a term's samples count depends on the field, and the coupling says
which kind its field is; the result carries that per term, and nothing is
guessed from the numbers. A temperature is continuous across the faces of a
region: every sample is data, and ``thermo_optic`` marks its terms so. Free
carriers live in the regions that carry them: a sample outside such a
region holds no data of it, and the terms of ``carrier_plasma`` are of that
kind. Where a region is remains the consumer's to read: ``mode_shift`` reads
a region's change between the samples at the mode solver's own sampling of
the region, between all the samples for the first kind and from the
region's own samples, continued to its faces, for the second. The consumer
forms the permittivity change at its own wavelength.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from typing import Callable, Sequence

import numpy as np

from ... import perturbation as _kit
from .._errors import MultiphysicsError
from .._regions import BACKGROUND
from ..fields import Field, Provenance, _content_sha256
from ..index_change import IndexChange, _across_faces

__all__ = ["carrier_plasma", "thermo_optic"]

_CARRIERS = ("electrons", "holes")


def _carrier_band_um() -> tuple[float, float]:
    """The band of wavelengths, in microns, where the kit's carrier fits
    hold: the one place the package reads it, for the coupling's index
    change and for a recipe that refuses a wavelength outside it."""
    return tuple(_kit._CARRIER_BAND_UM)


def _chosen_regions(domain, regions, default: Callable[[], tuple]) -> tuple:
    """The regions a coupling works on: ``default()`` without ``regions``,
    else the names given, each once, in the order given. A name the domain
    does not know is refused."""
    if regions is None:
        return default()
    if isinstance(regions, str):
        raise TypeError("regions must be a sequence of region names, not one string; "
                        f"write regions=[{regions!r}]")
    chosen = tuple(dict.fromkeys(regions))
    names = tuple(domain.names)
    for region in chosen:
        if region not in names:
            raise MultiphysicsError(
                "multiphysics-unknown-structure",
                f"no region is named {region!r}; the regions are {list(names)}")
    return chosen


def _real_values(field: Field, what: str) -> np.ndarray:
    if np.iscomplexobj(field.values):
        raise ValueError(f"{what} must be real, got complex values")
    return field.values


def _provenance(name: str, domain, field: Field, regions: tuple, settings: dict) -> Provenance:
    """The provenance of a coupling's result.

    ``inputs_sha256`` is the SHA-256 of one JSON record, written with sorted
    keys, no spaces and UTF-8: the coupling's name, the domain's own digest
    (``domain.sha256``), the digest of the field's content (what it is, its
    grid and its values, byte for byte), the regions the coupling worked on,
    in order, and the settings it used. The settings are also recorded beside
    the digest, in ``settings``."""
    from ... import __version__

    record = {
        "coupling": name,
        "domain_sha256": domain.sha256,
        "field_sha256": _content_sha256(field.quantity, field.unit, field.grid, field.values, field.components),
        "regions": list(regions),
        "settings": settings,
    }
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return Provenance(inputs_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                      photonhub_version=__version__, backend=f"coupling:{name}",
                      backend_version=__version__, settings=settings)


def thermo_optic(domain, temperature: Field, *, reference_temperature_k: float = 300.0,
                 regions: Sequence[str] | None = None) -> IndexChange:
    """The index change of a temperature field, first order in temperature:
    ``dn_dt_per_k * (T - reference_temperature_k)`` in each region.

    ``temperature`` is a field of quantity ``"temperature"`` in ``"K"``, on
    any grid. ``regions`` names the regions to change; without it every
    region of the domain is changed, the background included, and each must
    carry ``dn_dt_per_k``. One exception: a background of permittivity
    exactly 1 with no value is vacuum, its change is zero, and the result's
    ``provenance.settings`` records ``background_read_as_vacuum``. The
    reference temperature used is recorded there too.

    The result is on the temperature's own grid: a region's term holds its
    coefficient times the rise at every sample of the field (see the module
    text). A temperature is continuous across the faces of a region, so
    every sample is data and the terms say so: ``mode_shift`` reads a
    region's change between all the samples, those outside the region
    included."""
    if not isinstance(temperature, Field):
        raise TypeError("thermo_optic takes a Field of quantity 'temperature' in 'K'")
    if temperature.quantity != "temperature" or temperature.unit != "K" or temperature.components:
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            "thermo_optic takes a scalar field of quantity 'temperature' in 'K'; got quantity "
            f"{temperature.quantity!r} in {temperature.unit!r}"
            + (f" with the components {list(temperature.components)}" if temperature.components else ""),
            "Give the temperature in kelvin as Field('temperature', 'K', grid, values), or with "
            "Field.from_map(map, quantity='temperature', unit='K').")
    reference = float(reference_temperature_k)
    if not math.isfinite(reference):
        raise ValueError(f"reference_temperature_k must be a finite temperature in kelvin, got {reference}")
    # the rise at the field's own samples
    rise = _real_values(temperature, "the temperature") - reference
    chosen = _chosen_regions(domain, regions, lambda: tuple(domain.names))
    settings = {"reference_temperature_k": reference}
    terms = []
    for region in chosen:
        try:
            dn_dt = domain.property_of(region, "dn_dt_per_k")
        except MultiphysicsError as exc:
            vacuum = (exc.id == "multiphysics-missing-property" and region == BACKGROUND
                      and domain.sim.background.permittivity == 1.0)
            if not vacuum:
                raise
            # a background of permittivity exactly 1 with no value is vacuum
            dn_dt = 0.0
            settings["background_read_as_vacuum"] = True
        if isinstance(dn_dt, bool) or not isinstance(dn_dt, numbers.Real) or not math.isfinite(dn_dt):
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"region {region!r} has the dn_dt_per_k {dn_dt!r}; thermo_optic takes one finite number "
                "per region",
                "Give the region one isotropic dn_dt_per_k, or leave it out with regions=[...].")
        # a temperature is continuous across the faces of a region: every sample of it is data
        terms.append((region, "dn", _across_faces(float(dn_dt) * rise)))
    return IndexChange(temperature.grid, tuple(terms),
                       provenance=_provenance("thermo_optic", domain, temperature, chosen, settings))


def carrier_plasma(domain, carriers: Field, *, model: str,
                   regions: Sequence[str] | None = None) -> IndexChange:
    """The index and absorption change of a carrier-density field, from the
    named carrier-plasma fit.

    ``carriers`` is a field of quantity ``"carrier_density"`` in ``"cm^-3"``
    with the components ``"electrons"`` and ``"holes"``, the densities in
    excess of the base medium; a component that is not there is zero.
    ``model`` names a fit of ``photonhub.perturbation.CARRIER_MODELS``.
    ``regions`` names the regions to change and they are used as given;
    without it every region whose ``"carrier_models"`` property holds the
    model is changed. The result is valid in the fit's band,
    ``wlen_range_um``.

    The fit is applied at the field's own samples, where the shipped route
    applies it to a map, and the result is on the field's own grid: a
    region's two terms hold the fit's index and absorption change at every
    sample (see the module text). Carriers live in the regions that carry
    them, so what the field holds at a sample outside a region is not data
    of that region, and the terms are of that kind: ``mode_shift`` reads a
    region's change from the samples that lie in the region or on its
    faces, and continues it from them to the faces."""
    if not isinstance(carriers, Field):
        raise TypeError("carrier_plasma takes a Field of quantity 'carrier_density' in 'cm^-3'")
    components = carriers.components
    if (carriers.quantity != "carrier_density" or carriers.unit != "cm^-3" or not components
            or any(name not in _CARRIERS for name in components)):
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            "carrier_plasma takes a field of quantity 'carrier_density' in 'cm^-3' with the components "
            f"'electrons' and 'holes', or one of them; got quantity {carriers.quantity!r} in "
            f"{carriers.unit!r} with the components {list(components)}",
            "Give the densities per cubic centimetre with Field.from_map({'electrons': map, 'holes': map}, "
            "quantity='carrier_density', unit='cm^-3').")
    if model not in _kit.CARRIER_MODELS:
        raise ValueError(f"unknown carrier model {model!r}; the models are {sorted(_kit.CARRIER_MODELS)}")
    _real_values(carriers, "the carrier densities")
    names = tuple(domain.names)

    def carrying_the_model() -> tuple:
        found = tuple(region for region in names if model in domain.property_of(region, "carrier_models"))
        if not found:
            raise MultiphysicsError(
                "multiphysics-missing-property",
                f"no region lists the carrier model {model!r} among its carrier_models; the regions "
                f"are {list(names)}",
                "Give the region a material that carries the model, or name the regions to change: "
                "regions=[...].")
        return found

    chosen = _chosen_regions(domain, regions, carrying_the_model)

    # the fit at the field's own samples, as the shipped route applies it at a map's nodes
    density = {name: carriers.values[..., components.index(name)] if name in components
               else np.zeros(carriers.grid.shape) for name in _CARRIERS}
    dn, dalpha_per_cm = _kit.carrier_plasma(density["electrons"], density["holes"], model)
    terms = []
    for region in chosen:
        terms += [(region, "dn", dn), (region, "dalpha_per_m", dalpha_per_cm * 100.0)]
    return IndexChange(carriers.grid, tuple(terms), wlen_range_um=_carrier_band_um(),
                       provenance=_provenance("carrier_plasma", domain, carriers, chosen, {"model": model}))
