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

"""MF1/MT451 of an ERRORR covariance tape: material, temperature, group
structure, form of the covariances and kind of tape.

MF1/MT451 recipe (errorr flavor of endf-parserpy):

  [MAT, 1, MT/ ZA, AWR, IVER, IRELCO, ITAPE, 0 ] CONT
  [MAT, 1, MT/ TEMPIN, 0.0, NG, 0, NG+1, 0 / {EG[i]}{i=1 to NG+1}] LIST
  SEND

ITAPE: -11 MF3+MF33 (mfcov 31, 33) or MF3+MF34 (mfcov 34),
       -12 MF5+MF35 (mfcov 35), -14 MF3+MF40 (mfcov 40).
IRELCO: LANL NJOY2016 writes 0 whatever the form of the covariances;
NJOY2016-IAEA/NDS writes the irelco of the ERRORR input.
"""

from typing import Dict, List, Optional

import numpy as np

from ..tapes import get_section, list_mf
from ..groups import dict_to_array


# kinds of ERRORR tapes (ITAPE of MF1/MT451)
TAPE_KINDS = {
    -11: "cross sections (MF33) or angular distributions (MF34)",
    -12: "fission spectrum (MF35)",
    -14: "radionuclide production (MF40)",
}


def get_header(mat: List[Dict]) -> Dict:
    """
    The section MF1/MT451 of an ERRORR tape.
    """

    return get_section(mat, 1, 451)


def get_material(mat: List[Dict]) -> int:
    """
    MAT number of the material.
    """

    return get_header(mat)['MAT']


def get_ZA(mat: List[Dict]) -> int:
    """
    ZA of the material.
    """

    return int(get_header(mat)['ZA'])


def get_AWR(mat: List[Dict]) -> float:
    """
    Atomic weight ratio of the material.
    """

    return get_header(mat)['AWR']


def get_cov_fmt(mat: List[Dict]) -> int:
    """
    Format of the evaluation (IVER: 6 for ENDF-6).
    """

    return get_header(mat)['IVER']


def get_cov_temp(mat: List[Dict]) -> float:
    """
    Temperature (K) of the processed data.
    """

    return get_header(mat)['TEMPIN']


def get_number_of_groups(mat: List[Dict]) -> int:
    """
    Number of energy groups.
    """

    return get_header(mat)['NG']


def get_cov_energy_grid(mat: List[Dict]) -> np.ndarray:
    """
    Group bounds (eV, NG+1 values, ascending).
    """

    return dict_to_array(get_header(mat)['EG'])


def is_relative_cov(mat: List[Dict], irelco: Optional[int] = None) -> bool:
    """
    True if the covariances of the tape are relative.
      irelco : value to be used instead of the tape (LANL NJOY2016
               writes IRELCO=0 in MF1 also for relative covariances;
               give here the irelco of the ERRORR input)
    """

    if irelco is not None:
        return bool(irelco)
    return bool(get_header(mat)['IRELCO'])


def get_tape_kind(mat: List[Dict]) -> int:
    """
    Kind of ERRORR tape (ITAPE): -11, -12 or -14. On a tape read with
    older recipes (no ITAPE in MF1), the kind is inferred from the
    covariance file present.
    """

    header = get_header(mat)
    if 'ITAPE' in header:
        return header['ITAPE']
    mfs = list_mf(mat)
    if 35 in mfs:
        return -12
    if 40 in mfs:
        return -14
    return -11


def get_covariance_files(mat: List[Dict]) -> List[int]:
    """
    Covariance files (MF31-40) of the material.
    """

    mfs = []
    for mf in list_mf(mat):
        if mf >= 31 and mf <= 40:
            mfs.append(mf)
    return mfs
