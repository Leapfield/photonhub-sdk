"""Which device each multiphysics feature runs on.

The table is the package's own. The solver's own table of CPU-only features
(``photonhub.capabilities``) holds one row per engine refusal and takes none
of these.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["DEVICE_SUPPORT", "DeviceSupport"]

_DEVICES = ("cpu", "gpu")


@dataclass(frozen=True)
class DeviceSupport:
    """One feature of the package: its ``name``, the ``devices`` it runs on
    (``"cpu"``, ``"gpu"``) and a ``note``."""

    name: str
    devices: tuple[str, ...]
    note: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("DeviceSupport.name must be a non-empty string")
        if isinstance(self.devices, str):
            raise TypeError("DeviceSupport.devices must be a tuple of device names, not one string")
        devices = tuple(self.devices)
        if not devices:
            raise ValueError(f"DeviceSupport.devices of {self.name!r} must name at least one device")
        if any(device not in _DEVICES for device in devices) or len(set(devices)) != len(devices):
            raise ValueError(f"DeviceSupport.devices of {self.name!r} must hold 'cpu' or 'gpu', each "
                             f"once, got {devices!r}")
        object.__setattr__(self, "devices", devices)
        object.__setattr__(self, "note", str(self.note))


#: The features of the package and the devices each runs on.
DEVICE_SUPPORT: tuple[DeviceSupport, ...] = (
    DeviceSupport(
        "photodetector_fdtd", ("cpu", "gpu"),
        "The optical run of a photodetector recipe is an ordinary FDTD run: it adds a field monitor "
        "and flux planes, which both solvers record. The absorbed power is summed on the host "
        "afterwards."),
    DeviceSupport(
        "permittivity_array_fdtd", ("cpu",),
        "A simulation whose medium is given by a permittivity array (permittivity_data) runs on "
        "the CPU solver only in this release; a GPU run that carries one is refused before it "
        "starts."),
    DeviceSupport(
        "mode_shift", ("cpu",),
        "The change of a mode's effective index is computed on the host, from the mode solver's "
        "own fields; no solver device is involved."),
    DeviceSupport(
        "heat_solve", ("cpu",),
        "A heat problem, its steady temperature and its step response, is solved on the host by the "
        "native finite-volume core; no solver device is involved, and a device other than the CPU is "
        "refused."),
    DeviceSupport(
        "phase_shifter", ("cpu",),
        "A phase shifter's heat solves, its step response and its mode readout run on the host, on the "
        "native finite-volume core and the mode solver; no solver device is involved, and a device other "
        "than the CPU is refused."),
    DeviceSupport(
        "junction_solve", ("cpu",),
        "The reverse-biased junction is solved on the host by the native finite-volume core; no solver "
        "device is involved."),
    DeviceSupport(
        "depletion_modulator", ("cpu",),
        "The depletion-modulator recipe solves its junction and reads the mode's change on the host; it "
        "runs no FDTD."),
)
