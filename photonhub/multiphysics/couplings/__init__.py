"""Couplings: one field becomes another.

To optics, a temperature or a carrier field becomes a change of the optical
index. From optics, the recorded light becomes absorbed power and a
generation rate.
"""

from __future__ import annotations

from .from_optics import absorbed_power, generation_rate
from .to_optics import carrier_plasma, thermo_optic

__all__ = ["absorbed_power", "carrier_plasma", "generation_rate", "thermo_optic"]
