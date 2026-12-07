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

"""Photo-atomic group data of a GENDF tape of GAMINR (gamendf flavor):

  MF23  group cross sections: MT501 total, 502 coherent, 504
        incoherent, 516 pair production, 522 photoelectric, 525
        heating (eV-b); records FLUX[i], SIGMA[i] of group IG[i]
  MF26  transfer matrices: MT502, 504, 516; records FLUX[i,il],
        MATRIX[i,j,il] from group IG[i] to IG2LO[i]+j-1

Groups: EGN of MF1/MT451 (photon groups), from 0 in the arrays.
"""

from typing import Dict, List

import numpy as np

from ..tapes import get_section, list_mt


# photo-atomic reactions of GAMINR
PHOTOATOMIC_REACTIONS = {
    501: "total",
    502: "coherent",
    504: "incoherent",
    516: "pair production",
    522: "photoelectric",
    525: "heating",
    602: "photoelectric (ENDF-5)",
    621: "heating (ENDF-5)",
}


def get_MT_list(mat: List[Dict], mf: int = 23) -> List[int]:
    """
    MT numbers of MF23 (cross sections) or MF26 (matrices).
    """

    return list_mt(mat, mf)


def get_cross_section(mat: List[Dict], mt: int) -> np.ndarray:
    """
    Photo-atomic group cross section of MF23/MT (barn; heating in
    eV-b for MT525), NGI values.
    """

    section = get_section(mat, 23, mt)
    ngi = section['NGI']
    xs = np.zeros(ngi)
    for i in section['SIGMA']:
        g = section['IG'][i] - 1
        xs[g] = section['SIGMA'][i]
    return xs


def get_flux(mat: List[Dict], mt: int = 501) -> np.ndarray:
    """
    Group flux (weight) of the groups written in MF23/MT.
    """

    section = get_section(mat, 23, mt)
    flux = np.zeros(section['NGI'])
    for i in section['FLUX']:
        g = section['IG'][i] - 1
        flux[g] = section['FLUX'][i]
    return flux


def get_transfer_matrix(mat: List[Dict], mt: int, il: int = 0
                        ) -> np.ndarray:
    """
    Photon transfer matrix [NGI, NGI] (barn) of MF26/MT for the
    Legendre order il (from 0).
    """

    section = get_section(mat, 26, mt)
    ngi = section['NGI']
    M = np.zeros((ngi, ngi))
    if il >= section['NL']:
        return M
    for i in section['MATRIX']:
        g = section['IG'][i] - 1
        first = section['IG2LO'][i] - 1
        row = section['MATRIX'][i]
        for j in row:
            M[g, first + j - 1] = row[j][il+1]
    return M


def get_legendre_order(mat: List[Dict], mt: int) -> int:
    """
    Highest Legendre order (NL-1) of MF26/MT.
    """

    return get_section(mat, 26, mt)['NL'] - 1
