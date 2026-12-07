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

"""MF1/MT451 of a GENDF tape (GROUPR, flavor gendf; GAMINR, flavor
gamendf): temperature, sigma zero values and group structures.

GROUPR (gendf flavor):
  [MAT, 1, 451/ ZA, AWR, 0, NZ, -1, NTW] HEAD
  [MAT, 1, 451/ TEMPIN, 0.0, NGN, NGG, NTW+NZ+NGN+NGG+2, 0/
      {TITLE[i]}{i=1 to NTW} {SIGZ[i]}{i=1 to NZ}
      {EGN[i]}{i=1 to NGN+1} {EGG[i]}{i=1 to NGG+1} ] LIST

GAMINR (gamendf flavor):
  [MAT, 1, 451/ ZA, AWR, 0, 1, -1, NTW] HEAD
  [MAT, 1, 451/ 0.0, 0.0, NGN, 0, NTW+NGN+3, 0/
      {TITLE[i]}{i=1 to NTW} SIGZ {EGN[i]}{i=1 to NGN+1} 0.0 ] LIST

EGN: neutron groups (GAMINR: photon groups), EGG: photon groups of
GROUPR (MF16). Groups are numbered from 1 in the order of increasing
energy.
"""

from typing import Dict, List

import numpy as np

from ..tapes import get_section
from ..groups import dict_to_array


def get_header(mat: List[Dict]) -> Dict:
    """
    The section MF1/MT451 of a GENDF material.
    """

    return get_section(mat, 1, 451)


def get_temperature(mat: List[Dict]) -> float:
    """
    Temperature (K) of the multigroup data (0 for GAMINR).
    """

    return get_header(mat).get('TEMPIN', 0.0)


def get_temperatures(materials: List[List[Dict]]) -> List[float]:
    """
    Temperatures of the materials of a GENDF tape (one material per
    temperature).
    """

    temps = []
    for mat in materials:
        temps.append(get_temperature(mat))
    return temps


def select_temperature(materials: List[List[Dict]], temp: float,
                       tol: float = 0.1) -> List[Dict]:
    """
    The material of a GENDF tape at a temperature (K), within tol.
    """

    for mat in materials:
        if abs(get_temperature(mat) - temp) <= tol:
            return mat
    raise KeyError(f"No material at {temp} K: {get_temperatures(materials)}")


def get_sigma_zeros(mat: List[Dict]) -> np.ndarray:
    """
    Sigma zero values (barn); the first one is usually the infinite
    dilution (1e10).
    """

    sigz = get_header(mat)['SIGZ']
    # GAMINR: one value, not a dictionary
    if not isinstance(sigz, dict):
        return np.array([sigz])
    return dict_to_array(sigz)


def get_neutron_groups(mat: List[Dict]) -> np.ndarray:
    """
    Bounds of the first group structure (eV, ascending): the neutron
    groups of GROUPR, the photon groups of GAMINR.
    """

    return dict_to_array(get_header(mat)['EGN'])


def get_photon_groups(mat: List[Dict]) -> np.ndarray:
    """
    Bounds of the photon groups of GROUPR (MF16), empty if NGG = 0.
    """

    header = get_header(mat)
    if header.get('NGG', 0) == 0:
        return np.zeros(0)
    return dict_to_array(header['EGG'])


def get_number_of_groups(mat: List[Dict]) -> int:
    """
    Number of groups of the first structure (NGN).
    """

    return get_header(mat)['NGN']


def get_number_of_photon_groups(mat: List[Dict]) -> int:
    """
    Number of photon groups of GROUPR (NGG, 0 if none).
    """

    return get_header(mat).get('NGG', 0)


def secondary_groups(mat: List[Dict], mf: int) -> np.ndarray:
    """
    Bounds of the secondary groups of a transfer matrix of file MF:
    photon groups for MF16, otherwise the first structure.
    """

    if mf == 16:
        return get_photon_groups(mat)
    return get_neutron_groups(mat)
