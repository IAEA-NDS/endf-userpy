############################################################
#
# Author(s):       Daniel Lopez Aldama
# Email:           dlopezaldama@gmail.com
# Creation date:   2026/12/07
# Last modified:   2026/12/07
# License:         MIT
# Copyright (c) 2026 International Atomic Energy Agency (IAEA)
#
############################################################

"""GENDF tapes of GROUPR (gendf flavor) and GAMINR (gamendf flavor):

  header       MF1/MT451: temperature, sigma zeros, group structures
  vectors      MF3, MF12, MF13 group cross sections, fluxes, ratios
  matrices     MF6, MF16, MF21-26 transfer matrices
  spectra      MF5 fission and delayed neutron spectra
  photoatomic  MF23 and MF26 of GAMINR
"""

from . import header
from . import vectors
from . import matrices
from . import spectra
from . import photoatomic

__all__ = ["header", "vectors", "matrices", "spectra", "photoatomic"]
