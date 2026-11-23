"""Device recipes: a declared plan over runs, problems, couplings and
consumers, with named figures of merit."""

from __future__ import annotations

from .depletion_modulator import DepletionModulator
from .phase_shifter import PhaseShifter
from .photodetector import Photodetector, PhotodetectorResult

__all__ = ["DepletionModulator", "PhaseShifter", "Photodetector", "PhotodetectorResult"]
