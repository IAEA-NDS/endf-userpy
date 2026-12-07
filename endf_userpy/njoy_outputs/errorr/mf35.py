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

"""MF35 of an ERRORR tape (mfcov=35): covariance of the fission
spectrum of MF5 at the incident energy EFMEAN.

MF35 recipe (errorr flavor of endf-parserpy):

  [MAT, 35, MT/ ZA, AWR, 0, 0, 0, NK] HEAD
  for k=1 to NK:
      (subsection[k])
          [MAT, 35, MT/ 0.0, 0.0, MAT1, MT1, 0, NG] CONT
          repeat [i=1]:
            [MAT, 35, MT/ 0.0, 0.0, NG1[i], IG1[i], NG1[i], IG[i] /
                {COV[i,j]}{j=1 to NG1[i]}] LIST
          until IG[i] == NG
      (/subsection[k])
  endfor
  SEND

A normalized spectrum has a covariance matrix whose rows sum to zero
(zero-sum rule) in absolute form.
"""

from typing import Dict, List

import numpy as np

from ..tapes import get_section, list_mt
from ..linalg import correlation_from_covariance, std_from_variance
from .header import is_relative_cov
from .averages import get_fission_spectrum
from .subsections import subsection_to_matrix


def get_MF35_MT_list(mat: List[Dict]) -> List[int]:
    """
    MT numbers of MF35 (18).
    """

    return list_mt(mat, 35)


def get_spectrum_cov(mat: List[Dict], mt: int = 18,
                     absolute: bool = False, irelco: int = None
                     ) -> np.ndarray:
    """
    Covariance matrix [NG, NG] of the fission spectrum of MF5/MT:
      absolute=False : as on the tape
      absolute=True  : absolute (a relative matrix is multiplied by chi)
    """

    section = get_section(mat, 35, mt)
    COV = None
    # subsection of the spectrum with itself
    for k in section['subsection']:
        sub = section['subsection'][k]
        if sub['MT1'] == mt and sub['MAT1'] in (0, section['MAT']):
            COV = subsection_to_matrix(sub)
    if COV is None:
        raise KeyError(f"MF35/MT{mt} has no subsection of MT{mt}")
    if absolute and is_relative_cov(mat, irelco):
        chi = get_fission_spectrum(mat, mt)
        COV = COV * np.outer(chi, chi)
    return COV


def get_spectrum_std(mat: List[Dict], mt: int = 18,
                     absolute: bool = False, irelco: int = None
                     ) -> np.ndarray:
    """
    Standard deviation of the spectrum in each group.
    """

    COV = get_spectrum_cov(mat, mt, absolute, irelco)
    return std_from_variance(np.diag(COV))


def get_spectrum_correlations(mat: List[Dict], mt: int = 18) -> np.ndarray:
    """
    Correlation matrix of the spectrum.
    """

    return correlation_from_covariance(get_spectrum_cov(mat, mt))


def zero_sum_check(mat: List[Dict], mt: int = 18,
                   irelco: int = None) -> np.ndarray:
    """
    Sums of the rows of the absolute covariance matrix divided by the
    largest absolute element: close to zero for a normalized spectrum.
    """

    COV = get_spectrum_cov(mat, mt, True, irelco)
    largest = np.max(np.abs(COV))
    if largest == 0.0:
        return np.zeros(COV.shape[0])
    return np.sum(COV, axis=1) / largest
