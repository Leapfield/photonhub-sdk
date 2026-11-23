"""Geometry/material structures.

``structures`` is an ordered list; materials are sampled on the mesh per E component
at that component's own Yee point and the LAST structure containing the
point wins (containment is closed). Geometries may extend beyond the domain, only the part inside the grid matters, so no domain check applies here.
"""

import json
import math
from typing import Annotated, Any, Literal, Optional, Tuple, Union

import warnings

from pydantic import (AliasChoices, BaseModel, Field, PlainValidator, PrivateAttr, ValidationInfo, field_validator,
                      model_validator)
from pydantic.json_schema import SkipJsonSchema

from .base import AxisName, FrozenModel, NonNegativeUm, PositiveUm, Vec3Um
from .._compat import caller_stacklevel


# hard per-medium pole budget (lorentz + poles + drude
# combined); mirrors the engine's kMaxAdePoles.
MAX_ADE_POLES = 6


class LorentzPole(FrozenModel):
    """One Lorentz pole of a frequency-dependent (dispersive) medium.
    Under the engine's e^{-i omega t} convention the pole
    contributes

        chi(omega) = delta_eps * omega0^2
                     / (omega0^2 - omega^2 - i*gamma*omega)

    where omega0 = 2*pi*resonance_frequency_hz and gamma = 2*pi*linewidth_hz
    (both stored as ordinary Hz on the wire; the engine multiplies by 2*pi).
    ``delta_eps`` is the oscillator strength (the static contribution of this
    pole, delta of eps(0)). A medium carries up to ``MAX_ADE_POLES`` poles
    combined across ``lorentz``/``poles``/``drude``.

    Passivity (Im eps >= 0 for omega > 0) requires delta_eps >= 0 and
    gamma >= 0; the engine validates these. ``gamma = 0`` (a lossless,
    undamped resonance) is allowed. Stability needs
    omega0*dt < 2 per pole and, over all the medium's poles, the
    discrete-Nyquist bound eps_inf - sum delta_eps*x/(1-x) - sum
    (wp*dt/2)^2 >= courant^2 with x = (omega0*dt/2)^2; the engine rejects a
    spec that fails it and names the largest stable courant."""

    resonance_frequency_hz: float = Field(gt=0.0)  # f0 = omega0 / 2pi
    delta_eps: float = Field(ge=0.0)               # oscillator strength
    linewidth_hz: float = Field(default=0.0, ge=0.0)  # gamma / 2pi


class DrudePole(FrozenModel):
    """One Drude (free-carrier) term of a dispersive medium,
    the metal/plasmonics building block. Under e^{-i omega t} it contributes

        chi(omega) = -wp^2 / (omega^2 + i*gamma*omega)

    with wp = 2*pi*plasma_frequency_hz and gamma = 2*pi*linewidth_hz (the
    collision rate; 0 = collisionless plasma). Below the plasma frequency the
    real permittivity goes strongly NEGATIVE, and the medium reflects like a
    metal. The engine realizes it as the omega0 = 0 ADE pole with strength
    wp^2. It lowers the medium's permittivity at the time-step Nyquist by
    (wp*dt/2)^2, so a metal fit with eps_inf near 1 needs a fine grid or a
    low courant (the engine rejects a spec that fails the
    bound and names the largest stable courant)."""

    plasma_frequency_hz: float = Field(gt=0.0)        # wp / 2pi
    linewidth_hz: float = Field(default=0.0, ge=0.0)  # gamma / 2pi


class PermittivityArray(FrozenModel):
    """Node-based permittivity data grid for a custom medium (schema 1.18). ``shape`` = (nx, ny, nz), each >= 2; ``values`` is
    the flat C-order (x-major) array of nx*ny*nz node values, each >= 1.
    Node [0, 0, 0] sits ON the structure box's low corner and
    [nx-1, ny-1, nz-1] on the high corner; the engine trilinear-interpolates
    at its Yee sample points. Prefer :meth:`Medium.from_eps_array`.

    Schema 1.22 adds ``coords_um``, which places the nodes by their own
    coordinates (any geometry; constant extrapolation beyond the outermost
    node), and a per-node ``conductivity_s_per_m``. Build those with
    :func:`photonhub.mapped_medium` from an imported map.
    CPU solver only in this release: a GPU run carrying custom media is
    refused before it starts."""

    shape: Tuple[int, int, int]
    values: Tuple[float, ...] = Field(min_length=8, repr=False)
    # Schema 1.22 — optional node coordinates per axis (microns, wire frame;
    # the client's frame translation moves them with the structure). When
    # set, the grid is placed by its coordinates instead of spanning the box:
    # any geometry may carry it, each axis strictly increasing with
    # ``shape[a]`` entries, and a sample beyond the outermost node takes that
    # node's value. None omitted from the wire (byte-back-compat).
    coords_um: Optional[Tuple[Tuple[float, ...], Tuple[float, ...],
                              Tuple[float, ...]]] = Field(default=None,
                                                          repr=False)
    # Schema 1.22 — optional per-node conductivity (S/m, >= 0), same C order
    # and length as ``values``, interpolated with the same weights. The
    # medium's scalar ``conductivity_s_per_m`` must then be 0. None omitted
    # from the wire (byte-back-compat).
    conductivity_s_per_m: Optional[Tuple[float, ...]] = Field(default=None,
                                                              repr=False)

    @model_validator(mode="after")
    def _consistent(self) -> "PermittivityArray":
        if any(n < 2 for n in self.shape):
            raise ValueError(
                f"permittivity_data shape must be >= 2 per axis (node-based "
                f"trilinear grid), got {self.shape}")
        want = self.shape[0] * self.shape[1] * self.shape[2]
        if want > (1 << 24):
            raise ValueError(
                f"permittivity_data carries {want} nodes — exceeds the "
                "16.7M inline-wire cap")
        if len(self.values) != want:
            raise ValueError(
                f"permittivity_data values length {len(self.values)} != "
                f"shape product {want} (C order, x-major)")
        bad = next((v for v in self.values
                    if not (v >= 1.0) or v != v or v in (float("inf"),)),
                   None)
        if bad is not None:
            raise ValueError(
                f"permittivity_data values must be finite and >= 1, "
                f"found {bad}")
        if self.coords_um is not None:
            for a, (axis, c) in enumerate(zip("xyz", self.coords_um)):
                if len(c) != self.shape[a]:
                    raise ValueError(
                        f"permittivity_data coords_um[{a}] ({axis}) has "
                        f"{len(c)} entries, shape says {self.shape[a]}")
                if not all(math.isfinite(v) for v in c):
                    raise ValueError(
                        f"permittivity_data coords_um[{a}] ({axis}) must be "
                        "finite")
                if any(not (c[i + 1] > c[i]) for i in range(len(c) - 1)):
                    raise ValueError(
                        f"permittivity_data coords_um[{a}] ({axis}) must be "
                        "strictly increasing")
        if self.conductivity_s_per_m is not None:
            if len(self.conductivity_s_per_m) != want:
                raise ValueError(
                    f"permittivity_data conductivity_s_per_m length "
                    f"{len(self.conductivity_s_per_m)} != shape product "
                    f"{want} (C order, x-major)")
            bad = next((v for v in self.conductivity_s_per_m
                        if not (v >= 0.0) or not math.isfinite(v)), None)
            if bad is not None:
                raise ValueError(
                    "permittivity_data conductivity_s_per_m values must be "
                    f"finite and >= 0, found {bad}")
        return self

    @property
    def has_coords(self) -> bool:
        """True when the grid is placed by ``coords_um``, not by the box."""
        return self.coords_um is not None


class Medium(FrozenModel):
    """Isotropic nonmagnetic medium: scalar relative permittivity plus an
    electric conductivity entering the lossy Ca/Cb update. ``sigma = 0`` gives the lossless update.

    A non-dispersive medium leaves ``lorentz``/``poles``/``drude`` unset and
    the fields are omitted from the wire entirely (back-compat: schema < 1.9
    documents and every existing scene round-trip byte-identically). With any
    poles supplied, ``permittivity`` is the high-frequency limit eps_inf
    and the medium is dispersive (the ADE polarization
    update engages only in cells carrying poles). The engine consumes the
    poles in WIRE ORDER, ``lorentz`` first, then ``poles``, then ``drude``, up to ``MAX_ADE_POLES`` combined."""

    permittivity: float = Field(ge=1.0)
    conductivity_s_per_m: float = Field(default=0.0, ge=0.0)
    # the legacy single Lorentz pole (additive/back-compat;
    # kept alongside the lists so schema 1.9-1.16 documents parse unchanged).
    lorentz: Optional[LorentzPole] = None
    # Schema 1.17 — additional Lorentz poles and Drude terms (additive;
    # None/empty are equivalent and omitted from the wire, so every existing
    # document round-trips byte-identically).
    poles: Optional[Tuple[LorentzPole, ...]] = None
    drude: Optional[Tuple[DrudePole, ...]] = None
    # Schema 1.18 — optional DIAGONAL permittivity tensor (eps_xx, eps_yy,
    # eps_zz), each >= 1: uniaxial/biaxial crystals on the axis-aligned
    # principal frame (LiNbO3: ordinary on two axes, extraordinary on the
    # optic axis). When set, ``permittivity`` is required by the wire but
    # IGNORED (write e.g. the mean). v1 exclusions: no dispersion poles, no
    # pec, and the engine requires subpixel=False (the Simulation default
    # flips off automatically for anisotropic scenes). None omitted from the
    # wire (byte-back-compat).
    permittivity_xyz: Optional[Tuple[float, float, float]] = None
    # Schema 1.17 — perfect electric conductor STRUCTURE material: every E component whose Yee point falls inside is pinned to 0
    # (staircased hard mirror — the structure analogue of the 'pec' outer
    # boundary). ``permittivity`` is required by the wire but ignored (write 1);
    # conductivity and dispersion poles are contradictions and rejected.
    # None/False are equivalent and omitted from the wire (byte-back-compat).
    pec: Optional[bool] = None
    # Schema 1.18 — optional spatially-varying ISOTROPIC permittivity:
    # a node-based data grid spanning the structure's
    # Box extent, trilinear-interpolated at the engine's sample points.
    # When set, ``permittivity`` is required by the wire but IGNORED (write
    # e.g. the mean). Build with :meth:`Medium.from_eps_array`. v1
    # exclusions: Box geometry only, no dispersion poles, no pec, no
    # permittivity_xyz, subpixel off (Simulation auto-flips), CPU solver
    # only. None omitted from the wire (byte-back-compat).
    permittivity_data: Optional["PermittivityArray"] = None
    # The materials-library entry this medium was resolved from
    # (``Material.medium``, a fit's ``.medium``), or None for a medium built by
    # hand or read from a file. Client-side only: a private attribute is in no
    # dump, no schema and no wire document, and the hash reads fields alone.
    # Read it with ``photonhub._material_properties.material_of``.
    _material: Optional[Any] = PrivateAttr(default=None)

    def __eq__(self, other) -> bool:
        """Two media are equal when they are of one type and their fields
        are equal: the library material a medium was resolved from does not
        take part."""
        if not isinstance(other, BaseModel):
            return NotImplemented
        return type(self) is type(other) and self.__dict__ == other.__dict__

    @model_validator(mode="after")
    def _aniso_rules(self) -> "Medium":
        if self.permittivity_xyz is not None:
            if any(not (e >= 1.0) for e in self.permittivity_xyz):
                raise ValueError(
                    "permittivity_xyz components must each be >= 1, got "
                    f"{self.permittivity_xyz}")
            if self.is_dispersive:
                raise ValueError(
                    "anisotropic media cannot carry dispersion poles "
                    "(anisotropic dispersion is deferred)")
            if self.pec:
                raise ValueError("permittivity_xyz contradicts pec")
        return self

    @model_validator(mode="after")
    def _custom_data_rules(self) -> "Medium":
        if self.permittivity_data is not None:
            if self.is_dispersive:
                raise ValueError(
                    "custom media cannot carry dispersion poles (not yet "
                    "supported)")
            if self.pec:
                raise ValueError("permittivity_data contradicts pec")
            if self.permittivity_xyz is not None:
                raise ValueError(
                    "permittivity_data contradicts permittivity_xyz "
                    "(anisotropic custom media are deferred)")
            if (self.permittivity_data.conductivity_s_per_m is not None
                    and self.conductivity_s_per_m != 0.0):
                raise ValueError(
                    "a permittivity_data grid that carries "
                    "conductivity_s_per_m needs the medium's scalar "
                    "conductivity_s_per_m = 0 (one source of loss)")
        return self

    @property
    def is_anisotropic(self) -> bool:
        """True when diagonal ``permittivity_xyz`` is supplied."""
        return self.permittivity_xyz is not None

    @property
    def is_custom(self) -> bool:
        """True when a node-based ``permittivity_data`` grid is supplied."""
        return self.permittivity_data is not None

    @classmethod
    def from_eps_array(cls, values, *, conductivity_s_per_m: float = 0.0
                       ) -> "Medium":
        """A custom medium from a 3-D array of permittivity node values.
        ``values`` is any (nx, ny, nz) nested sequence /
        numpy array with nx, ny, nz >= 2 and every value >= 1; node [0,0,0]
        sits on the structure box's low corner, node [-1,-1,-1] on the high
        corner, C order on the wire. ``permittivity`` is set to the mean
        (the wire requires it; the engine ignores it)."""
        import numpy as _np

        arr = _np.asarray(values, dtype=float)
        if arr.ndim != 3:
            raise ValueError(
                f"from_eps_array needs a 3-D (nx, ny, nz) array, got shape "
                f"{arr.shape}")
        return cls(
            permittivity=max(1.0, float(arr.mean())),
            conductivity_s_per_m=conductivity_s_per_m,
            permittivity_data=PermittivityArray(
                shape=tuple(int(n) for n in arr.shape),
                values=tuple(float(v) for v in arr.reshape(-1))),
        )

    @model_validator(mode="after")
    def _pec_excludes_other_response(self) -> "Medium":
        if self.pec is False:
            object.__setattr__(self, "pec", None)  # canonical omitted form
        if self.pec:
            if self.is_dispersive:
                raise ValueError(
                    "a PEC medium cannot carry dispersion poles (it is the "
                    "infinite-conductivity limit already)")
            if self.conductivity_s_per_m != 0.0:
                raise ValueError(
                    "a PEC medium cannot carry a finite conductivity")
        return self

    @model_validator(mode="after")
    def _pole_budget(self) -> "Medium":
        # canonicalize empty lists to None (the omitted-from-wire form)
        if self.poles is not None and len(self.poles) == 0:
            object.__setattr__(self, "poles", None)
        if self.drude is not None and len(self.drude) == 0:
            object.__setattr__(self, "drude", None)
        n = ((1 if self.lorentz is not None else 0)
             + len(self.poles or ()) + len(self.drude or ()))
        if n > MAX_ADE_POLES:
            raise ValueError(
                f"medium carries {n} dispersion poles (lorentz + poles + "
                f"drude combined); the engine supports at most "
                f"{MAX_ADE_POLES}")
        return self

    @property
    def is_dispersive(self) -> bool:
        """True when the medium carries any ADE pole (Lorentz or Drude)."""
        return (self.lorentz is not None or bool(self.poles)
                or bool(self.drude))

    def all_lorentz_poles(self) -> Tuple[LorentzPole, ...]:
        """Every Lorentz pole in wire order (legacy ``lorentz`` first)."""
        head = (self.lorentz,) if self.lorentz is not None else ()
        return head + tuple(self.poles or ())

    def permittivity_at_hz(self, freq_hz: float) -> float:
        """Real relative permittivity ``Re eps(omega)`` at ``freq_hz`` under
        the pole model, for a non-dispersive medium this is just
        ``permittivity``; with poles, ``permittivity`` alone is only the
        high-frequency limit eps_inf and is the WRONG value to hand a mode
        solver or any other frequency-anchored consumer (a Si pole fit reads
        ~9.6 instead of ~12.1 at 1.55 um). Sums every Lorentz and Drude term;
        can go NEGATIVE for a metal below its plasma frequency. Raises at an
        exactly undamped Lorentz resonance, where eps diverges."""
        if not self.is_dispersive:
            return float(self.permittivity)
        if not freq_hz > 0.0:
            raise ValueError(f"freq_hz must be > 0, got {freq_hz}")
        w = 2.0 * math.pi * float(freq_hz)
        eps = float(self.permittivity)
        for p in self.all_lorentz_poles():
            w0 = 2.0 * math.pi * p.resonance_frequency_hz
            g = 2.0 * math.pi * p.linewidth_hz
            det = w0 * w0 - w * w
            den = det * det + (g * w) ** 2
            if den == 0.0:
                raise ValueError(
                    "permittivity_at_hz evaluated exactly ON an undamped "
                    f"Lorentz resonance (freq_hz = {freq_hz:g} = resonance, "
                    "linewidth 0): eps diverges there")
            eps += p.delta_eps * w0 * w0 * det / den
        for d in (self.drude or ()):
            wp = 2.0 * math.pi * d.plasma_frequency_hz
            g = 2.0 * math.pi * d.linewidth_hz
            eps += -(wp * wp) / (w * w + g * g)
        return float(eps)


class Box(FrozenModel):
    """Axis-aligned box: full extents ``size_um`` centered on ``center_um``."""

    type: Literal["box"] = "box"
    center_um: Vec3Um
    size_um: Tuple[PositiveUm, PositiveUm, PositiveUm]


class Sphere(FrozenModel):
    type: Literal["sphere"] = "sphere"
    center_um: Vec3Um
    radius_um: PositiveUm


class Cylinder(FrozenModel):
    """Annular sector / solid disk / ring. ``axis`` is the
    extrusion (= propagation) axis; the two transverse axes carry the radial
    test. ``inner_radius_um = 0`` is a solid disk; a full 2*pi sweep is a
    ring/cylinder (no angular test). A 90-degree waveguide bend is an annulus
    with a 90-degree sweep. The curved sidewall is exact (faceting-free).
    Angles are in radians, measured by ``atan2(v, u)`` in the transverse
    (u, v) plane. Curved subpixel averaging is not supported."""

    type: Literal["cylinder"] = "cylinder"
    axis: AxisName
    center_um: Vec3Um
    radius_um: PositiveUm
    inner_radius_um: NonNegativeUm = 0.0
    length_um: PositiveUm
    # Angles are radians; the wire key stays ``angle_start``/``angle_stop`` and
    # is listed first so the generated schema keeps it (CONTRIBUTING.md, Names).
    angle_start_rad: float = Field(
        default=0.0, validation_alias=AliasChoices("angle_start", "angle_start_rad"),
        serialization_alias="angle_start")
    angle_stop_rad: float = Field(
        default=2.0 * math.pi,
        validation_alias=AliasChoices("angle_stop", "angle_stop_rad"),
        serialization_alias="angle_stop")

    @property
    def angle_start(self) -> float:
        """Deprecated spelling of :attr:`angle_start_rad`."""
        warnings.warn("Cylinder.angle_start was renamed to angle_start_rad; the old "
                      "name will be removed in a future release",
                      DeprecationWarning, stacklevel=caller_stacklevel())
        return self.angle_start_rad

    @property
    def angle_stop(self) -> float:
        """Deprecated spelling of :attr:`angle_stop_rad`."""
        warnings.warn("Cylinder.angle_stop was renamed to angle_stop_rad; the old "
                      "name will be removed in a future release",
                      DeprecationWarning, stacklevel=caller_stacklevel())
        return self.angle_stop_rad

    @model_validator(mode="after")
    def _check(self) -> "Cylinder":
        if not (self.inner_radius_um < self.radius_um):
            raise ValueError(
                f"inner_radius_um ({self.inner_radius_um}) must be < "
                f"radius_um ({self.radius_um})"
            )
        sweep = self.angle_stop_rad - self.angle_start_rad
        if not (0.0 < sweep <= 2.0 * math.pi + 1e-9):
            raise ValueError(
                "angle_stop_rad - angle_start_rad must be in (0, 2*pi], got "
                f"{sweep} (start={self.angle_start_rad}, stop={self.angle_stop_rad})"
            )
        return self


class Polygon(FrozenModel):
    """Polygon cross-section extruded along ``axis`` with optional slanted
    sidewalls. ``vertices_um`` are the ordered (u, v) polygon
    in the two transverse axes (u = lower-indexed, v = higher-indexed),
    counter-clockwise. ``sidewall_angle > 0`` (radians) narrows the
    cross-section toward +axis; the given vertices live at ``reference_plane``.
    Curved and polygon subpixel averaging are not supported."""

    type: Literal["polyslab"] = "polyslab"
    axis: AxisName
    vertices_um: Tuple[Tuple[float, float], ...] = Field(min_length=3)
    slab_bounds_um: Tuple[float, float]
    sidewall_angle: float = 0.0
    reference_plane: Literal["bottom", "middle", "top"] = "middle"

    @model_validator(mode="after")
    def _check(self) -> "Polygon":
        lo, hi = self.slab_bounds_um
        if not (hi > lo):
            raise ValueError(f"slab_bounds_um hi ({hi}) must be > lo ({lo})")
        if not (abs(self.sidewall_angle) < math.pi / 2.0):
            raise ValueError(
                f"sidewall_angle ({self.sidewall_angle}) must be in "
                "(-pi/2, pi/2)"
            )
        return self


GeometryType = Annotated[
    Union[Box, Sphere, Cylinder, Polygon], Field(discriminator="type")
]
StructureName = Annotated[str, Field(min_length=1)]


def is_material(value) -> bool:
    """True for a materials-library ``Material`` (duck-typed: it has the
    ``n(wlen_um)`` index and the ``medium(...)`` fit factory)."""
    return (type(value).__name__ == "Material" and callable(getattr(value, "medium", None))
            and callable(getattr(value, "n", None)))


def _material_entry(value):
    if is_material(value):
        return value
    raise ValueError("nor is it a materials-library entry (ph.materials.<name>)")


# A materials-library entry, which the client resolves (a Structure's medium,
# the Simulation background) and which never reaches the wire or the schema.
# The only other member of the unions it sits in is the wire model, so a dict
# or a number is validated as that model (and fails with its errors)
# instead of passing through as an unchecked value.
MaterialEntry = SkipJsonSchema[Annotated[Any, PlainValidator(_material_entry)]]


class Structure(FrozenModel):
    """One geometry filled with one medium; list order is paint order
    (last wins). ``name`` is optional authoring/display
    metadata and never changes mesh sampling or paint-order semantics."""

    geometry: GeometryType
    # A materials-library entry (``ph.materials.Si``) may stand here on the
    # client: the Simulation resolves it to the constant index at its band
    # centre (setup layer phase 5). It never reaches the wire or the schema.
    medium: Union[Medium, MaterialEntry]
    name: Optional[StructureName] = None

    @field_validator("medium", mode="before")
    @classmethod
    def _medium_or_material(cls, v, info: ValidationInfo):
        # Duck-typed: materials.py imports Medium from here, the reverse import
        # would cycle. A fit object (PoleFit/LorentzFit) carries its engine
        # Medium as a property — coerce it losslessly. A Material is a fit
        # FACTORY whose .medium needs arguments: it is kept as it is for the
        # Simulation to resolve at its band centre; anything else is a Medium.
        fitted = getattr(v, "medium", None)
        if isinstance(fitted, Medium) and not isinstance(v, Medium):
            return fitted
        if is_material(v):
            return v
        if isinstance(v, dict) and info.mode == "json" and (info.context or {}).get("wire_ingest"):
            # Strict ingestion takes a JSON array for a tuple field, but this
            # validator has turned the arrays of a medium into Python lists,
            # which strict mode refuses. Validate the object as the JSON it was,
            # so its typing stays exactly the engine's.
            return Medium.model_validate_json(json.dumps(v), strict=True)
        if isinstance(v, Medium) or isinstance(v, dict):
            return v                       # a dict validates as a Medium, and only as one
        raise ValueError(
            f"medium must be a Medium, a fit, or a materials-library entry; got {type(v).__name__}")

    @model_validator(mode="after")
    def _custom_medium_needs_box(self) -> "Structure":
        # the data grid spans the structure's Box extent, unless it is placed
        # by its own node coordinates (schema 1.22), which any geometry takes.
        if getattr(self.medium, "is_custom", False) and (
                self.geometry.type != "box"
                and not self.medium.permittivity_data.has_coords):
            raise ValueError(
                "permittivity_data (custom media) without coords_um requires "
                f"a Box geometry — got '{self.geometry.type}'")
        return self
