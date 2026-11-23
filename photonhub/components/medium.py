"""Background medium and boundary conditions."""

from typing import Any, Optional

from pydantic import BaseModel, Field, PrivateAttr

from .base import BoundaryKind, FrozenModel


class Background(FrozenModel):
    """Homogeneous, nonmagnetic background; scalar relative permittivity."""

    permittivity: float = Field(default=1.0, ge=1.0)
    # The materials-library entry this background was resolved from (a library
    # entry or a library medium given as the Simulation's background), or None
    # for one built by hand or read from a file. Client-side only, as on
    # Medium: in no dump, no schema and no wire document. Read it with
    # ``photonhub._material_properties.material_of``.
    _material: Optional[Any] = PrivateAttr(default=None)

    def __eq__(self, other) -> bool:
        """Two backgrounds are equal when they are of one type and their
        fields are equal: the library material a background was resolved
        from does not take part."""
        if not isinstance(other, BaseModel):
            return NotImplemented
        return type(self) is type(other) and self.__dict__ == other.__dict__


class Boundaries(FrozenModel):
    """Per axis, both faces share one condition.

    Default is ``pml`` on all three axes: an open (radiating) domain is the
    common case, so a Simulation that does not set ``boundaries`` is absorbing
    on every face. Set an axis to ``periodic`` for a transversely-infinite /
    Bloch problem (and for the transverse axes of a plane-wave source), ``pec``
    for a hard mirror, or ``absorber`` for the adiabatic-absorber fallback when
    a structure crosses the boundary and the PML would diverge. ``bloch`` (schema 1.18) is the phase-shifted periodic wrap for
    oblique plane waves / band structure, pair it with
    ``Simulation.bloch_k_per_um`` (CPU solver only in this release).
    """

    x: BoundaryKind = "pml"
    y: BoundaryKind = "pml"
    z: BoundaryKind = "pml"
