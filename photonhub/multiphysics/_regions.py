"""Regions: which region a structure belongs to, and a region's optical
permittivity.

A region is what a user names: a role, a mask and a property are given per
region. One rule decides it, here, for the cross-section, for the code that
sums absorbed power and for tests:

1. A named structure is in the region of its name. Structures that share a
   name are one region.
2. An unnamed structure is ``"structure_<i>"``, ``i`` its position in
   ``sim.structures``.
3. A guide extension that a ``domain=`` fit added behind a port is unnamed.
   Where it continues a host structure it is in the host's region; the fit
   keeps the host's position in its own record. One that continues nothing
   falls under rule 2.
4. Every ``extra`` structure must be named.
5. A name equal to ``"background"``, or of the form ``structure_<digits>``,
   is refused: it would collide with a name this rule makes.

The list of regions is ``"background"`` first, then the names in order of
first appearance. A simulation read from a file has no fit record, so its
extensions are ordinary unnamed structures.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Sequence

from ..analysis.near_field import _complex_eps
from ..components.structures import Medium
from ..constants import c0, eps0
from ._errors import MultiphysicsError

if TYPE_CHECKING:
    from ..components.structures import Structure

__all__ = ["BACKGROUND", "region_optical_permittivity", "structure_regions"]

#: The region no structure covers.
BACKGROUND = "background"

_MADE_NAME = re.compile(r"structure_\d+")


def _extension_hosts(sim) -> dict:
    """``{position of an extension: position of its host}``, read from the
    record a ``domain=`` fit keeps of the media it stands for.

    The record names structures by position and holds the medium each one
    held when it was made. A position whose structure holds another medium
    object is not the structure the record meant, and names nothing; that is
    the record's own rule for the port mode solve."""
    record = getattr(sim, "_medium_aliases", None)
    if not record:
        return {}
    structures = sim.structures
    count = min(len(structures), len(record.held))

    def holds(position) -> bool:
        return (0 <= position < count and record.held[position] is not None
                and structures[position].medium is record.held[position])

    hosts = {}
    for position, names in record.entries:
        if not holds(position):
            continue
        for name in names:
            # a position among the names is the host the extension continues
            if isinstance(name, int) and not isinstance(name, bool) and name != position and holds(name):
                hosts[position] = name
                break
    return hosts


def _refuse_made_name(name: str, where: str) -> None:
    if name == BACKGROUND or _MADE_NAME.fullmatch(name):
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"{where} is named {name!r}, which is a region name this package makes itself "
            f"({BACKGROUND!r} for the background, 'structure_<i>' for an unnamed structure); the "
            "two would be one region",
            "Give the structure another name.")


def structure_regions(sim, extra: Sequence[Structure] = ()) -> tuple[str, ...]:
    """The region of each structure, by position: ``sim.structures``, then
    ``extra``. See the module text for the rule."""
    structures = tuple(sim.structures)
    hosts = _extension_hosts(sim)
    regions = []
    for position, structure in enumerate(structures):
        if structure.name is not None:
            _refuse_made_name(structure.name, f"structure {position} of the simulation")
            regions.append(structure.name)
        else:
            regions.append(f"structure_{position}")
    # an unnamed extension takes its host's region; a host is one of the
    # structures the user gave, never an extension, so one pass is enough
    for position, host in hosts.items():
        if structures[position].name is None:
            regions[position] = regions[host]
    for index, structure in enumerate(extra):
        if structure.name is None:
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"extra structure {index} has no name; an extra structure is addressed by its name "
                "alone, because it has no position in the simulation",
                "Give every extra structure a name.")
        _refuse_made_name(structure.name, f"extra structure {index}")
        regions.append(structure.name)
    return tuple(regions)


def region_optical_permittivity(sim, region: str, wlen_um: float,
                                extra: Sequence[Structure] = ()):
    """The complex relative permittivity of ``region`` at ``wlen_um``, under
    the ``exp(-i omega t)`` convention (a positive imaginary part absorbs).

    For a structure region it is the medium's complete permittivity at that
    frequency. The real part is ``medium.permittivity_at_hz``, poles
    included. The imaginary part is the loss of every damped Lorentz and
    Drude pole plus ``sigma / (omega * eps0)`` for the conductivity, so a
    metal from a pole fit reads its absorption and the real part is never
    returned alone. It is a tuple of three for a diagonal medium. The
    background has the simulation's background permittivity. Structures of
    one region that hold different media, and a medium given by a
    permittivity grid or a perfect conductor, are refused."""
    wlen_um = float(wlen_um)
    if not (math.isfinite(wlen_um) and wlen_um > 0.0):
        raise ValueError(f"wlen_um must be a positive, finite wavelength in microns, got {wlen_um}")
    structures = tuple(sim.structures) + tuple(extra)
    regions = structure_regions(sim, extra)
    if region == BACKGROUND:
        return complex(sim.background.permittivity)
    members = [i for i, name in enumerate(regions) if name == region]
    if not members:
        known = [BACKGROUND, *dict.fromkeys(regions)]
        raise MultiphysicsError(
            "multiphysics-unknown-structure",
            f"no region is named {region!r}; the regions are {known}")
    media = [structures[i].medium for i in members]
    for i, medium in zip(members, media):
        if not isinstance(medium, Medium):
            raise MultiphysicsError(
                "multiphysics-unsupported-input",
                f"structure {i} of region {region!r} holds the library material "
                f"{getattr(medium, 'name', type(medium).__name__)!r}, not a medium: a library "
                "material has no single permittivity until it is resolved at a wavelength",
                "Give the structure medium=material.medium(wlen_um=...), or put it in the simulation, "
                "which resolves it.")
    medium = media[0]
    different = [i for i, other in zip(members[1:], media[1:]) if other != medium]
    if different:
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"the structures of region {region!r} hold different media: structure {members[0]} and "
            f"structure(s) {different} differ; a region has one optical permittivity",
            "Give structures with different media different names.")
    if medium.permittivity_data is not None:
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"region {region!r} holds a medium given by a permittivity grid (permittivity_data), "
            "which has no single permittivity",
            "Use a medium with a scalar or diagonal permittivity for this region.")
    if medium.pec:
        raise MultiphysicsError(
            "multiphysics-unsupported-input",
            f"region {region!r} is a perfect conductor (PEC), which has no finite permittivity",
            "Use a medium with a finite permittivity for this region.")
    freq_hz = c0 / (wlen_um * 1e-6)
    if medium.permittivity_xyz is not None:
        # a diagonal medium carries no pole: its only loss is the conductivity
        loss = 1j * float(medium.conductivity_s_per_m) / (2.0 * math.pi * freq_hz * eps0)
        return tuple(float(value) + loss for value in medium.permittivity_xyz)
    # The real part is the medium's own value, the one the mode solver reads,
    # to the bit. The imaginary part comes from the SDK's evaluation of the
    # complete pole model: every pole's loss and the conductivity term.
    return complex(medium.permittivity_at_hz(freq_hz), _complex_eps(medium, freq_hz).imag)
