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

"""Fission spectra of a GENDF tape of GROUPR (MF5):

  MF5/MT18   fission spectrum chi by the short-cut method (mfd=5,
             mtd=18): CHI[j] in secondary groups IG2LO+j-1
  MF5/MT455  delayed neutron spectra: LAMBDA[k] (1/s) and CHID[k,j] of
             each family k, secondary groups from 1

and the fission spectrum from the transfer matrix MF6/MT18 weighted
with the production of the incident groups.
"""

from typing import Dict, List, Tuple

import numpy as np

from ..tapes import get_section, has_section
from .header import get_number_of_groups
from .matrices import get_transfer_matrix, outgoing_spectrum


def has_chi(mat: List[Dict]) -> bool:
    """
    True if the material has MF5/MT18.
    """

    return has_section(mat, 5, 18)


def get_chi(mat: List[Dict]) -> np.ndarray:
    """
    Fission spectrum chi of MF5/MT18 in each neutron group (sum 1).
    """

    section = get_section(mat, 5, 18)
    ng = get_number_of_groups(mat)
    chi = np.zeros(ng)
    first = section['IG2LO'] - 1
    for j in section['CHI']:
        chi[first + j - 1] = section['CHI'][j]
    return chi


def has_delayed_spectra(mat: List[Dict]) -> bool:
    """
    True if the material has MF5/MT455.
    """

    return has_section(mat, 5, 455)


def get_delayed_spectra(mat: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Delayed neutron spectra of MF5/MT455:
    (lambda [NL] decay constants in 1/s, chid [NL, NG] spectra).
    GROUPR writes the spectrum of each family times the probability of
    the family: the sum over all families and groups is 1 (see
    delayed_family_fractions).
    """

    section = get_section(mat, 5, 455)
    nl = section['NL']
    ng = get_number_of_groups(mat)
    lam = np.zeros(nl)
    chid = np.zeros((nl, ng))
    for k in range(1, nl+1):
        lam[k-1] = section['LAMBDA'][k]
    # CHID[k,j]: family k, secondary group j
    for k in section['CHID']:
        for j in section['CHID'][k]:
            chid[k-1, j-1] = section['CHID'][k][j]
    return lam, chid


def chi_from_matrix(mat: List[Dict], weights: np.ndarray,
                    mt: int = 18, iz: int = 0) -> np.ndarray:
    """
    Fission spectrum from the transfer matrix MF6/MT (nu*sigma_f from
    group g to group h) for a weight of the incident groups (e.g. the
    flux): sum_g w_g M[g,h] / sum, normalized to 1.
    """

    M = get_transfer_matrix(mat, mt, 6, iz, 0)
    return outgoing_spectrum(M, weights)


def delayed_family_fractions(chid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    From the delayed spectra of GROUPR (each one times the probability
    of its family): (fractions [NL], normalized spectra [NL, NG]).
    """

    fractions = np.sum(chid, axis=1)
    spectra = np.zeros(chid.shape)
    for k in range(chid.shape[0]):
        if fractions[k] > 0.0:
            spectra[k, :] = chid[k, :] / fractions[k]
    return fractions, spectra
