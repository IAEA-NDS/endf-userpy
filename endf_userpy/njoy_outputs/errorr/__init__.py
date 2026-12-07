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

"""ERRORR covariance tapes (errorr flavor of endf-parserpy):

  header       MF1/MT451: material, groups, form, kind of tape
  averages     MF3 cross sections, nu-bar, mu-bar, Legendre moments,
               MF5 fission spectrum
  subsections  rows of a covariance subsection <-> full matrix
  mf33         MF33 (mfcov 31 and 33): cross sections and nu-bar
  mf34         MF34 (mfcov 34): Legendre moments
  mf35         MF35 (mfcov 35): fission spectrum
  mf40         MF40 (mfcov 40): radionuclide production
"""

from . import header
from . import averages
from . import subsections
from . import mf33
from . import mf34
from . import mf35
from . import mf40

__all__ = ["header", "averages", "subsections", "mf33", "mf34", "mf35",
           "mf40"]
