"""Physical constants the package needs beyond ``photonhub.constants``.

All three are exact by definition in the SI (BIPM, The International System
of Units, 9th edition, 2019). The speed of light and the vacuum permittivity
come from ``photonhub.constants``, never from here.
"""

from __future__ import annotations

__all__ = ["BOLTZMANN_J_PER_K", "ELEMENTARY_CHARGE_C", "PLANCK_J_S"]

#: The Planck constant, in joule seconds.
PLANCK_J_S = 6.62607015e-34
#: The elementary charge, in coulombs.
ELEMENTARY_CHARGE_C = 1.602176634e-19
#: The Boltzmann constant, in joules per kelvin.
BOLTZMANN_J_PER_K = 1.380649e-23
