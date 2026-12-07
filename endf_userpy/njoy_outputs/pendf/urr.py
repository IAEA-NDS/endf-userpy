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

"""Unresolved resonance range data of a PENDF tape: Bondarenko
self-shielded cross sections (MF2/MT152 of UNRESR or PURR) and
probability tables (MF2/MT153 of PURR)."""

from typing import Dict, List

import numpy as np

from ..tapes import get_section, has_section


# reactions of MF2/MT152 and the names of their arrays
BONDARENKO_REACTIONS = {
    "total": "STOT",
    "elastic": "SELAS",
    "fission": "SFIS",
    "capture": "SCAP",
    "transport": "STRN",
}


# reactions of MF2/MT153 and the names of their arrays
PROBABILITY_TABLE_REACTIONS = {
    "probability": "PROB",
    "total": "TOTL",
    "elastic": "ELAS",
    "fission": "FISS",
    "capture": "CAPT",
    "heating": "HEAT",
}


def _matrix(values: Dict, n1: int, n2: int) -> np.ndarray:
    """
    Array [n1, n2] from a parser dictionary {i: {j: v}} (indices from 1).
    """

    a = np.zeros((n1, n2))
    for i in range(1, n1+1):
        for j in range(1, n2+1):
            a[i-1, j-1] = values[i][j]
    return a


def has_bondarenko_table(mat: List[Dict]) -> bool:
    """
    True if the material has MF2/MT152.
    """

    return has_section(mat, 2, 152)


def get_bondarenko_table(mat: List[Dict]) -> Dict:
    """
    Bondarenko table of MF2/MT152:
      'TEMP'  : temperature (K)
      'LSSF'  : 0 self-shielded cross sections, 1 factors to be applied
                to MF3
      'SIGZ'  : sigma zero values (barn), NSIGZ
      'E'     : energy nodes (eV), NUNR
      'total', 'elastic', 'fission', 'capture', 'transport':
                arrays [NUNR, NSIGZ] (barn)
    """

    section = get_section(mat, 2, 152)
    nsigz = section['NSIGZ']
    nunr = section['NUNR']

    table = {}
    table['TEMP'] = section['TEMZ']
    table['LSSF'] = section['LSSF']
    table['SIGZ'] = np.array([section['SIGZ'][j] for j in range(1, nsigz+1)])
    table['E'] = np.array([section['EUNR'][i] for i in range(1, nunr+1)])
    for name in BONDARENKO_REACTIONS:
        key = BONDARENKO_REACTIONS[name]
        table[name] = _matrix(section[key], nunr, nsigz)
    return table


def self_shielding_factors(table: Dict, reaction: str) -> np.ndarray:
    """
    Self-shielding factors f[i, j] = sigma(E_i, sigz_j) / sigma(E_i, inf)
    of a reaction of a Bondarenko table (the first sigma zero is the
    infinite dilution); 0 where the infinite dilution value is 0.
    """

    values = table[reaction]
    infinite = values[:, 0]
    factors = np.zeros(values.shape)
    for i in range(values.shape[0]):
        if infinite[i] != 0.0:
            factors[i, :] = values[i, :] / infinite[i]
    return factors


def has_probability_tables(mat: List[Dict]) -> bool:
    """
    True if the material has MF2/MT153.
    """

    return has_section(mat, 2, 153)


def get_probability_tables(mat: List[Dict]) -> Dict:
    """
    Probability tables of MF2/MT153:
      'TEMP'   : temperature (K)
      'LSSF'   : 0 cross sections, 1 factors to be applied to MF3
      'IINEL', 'IABSO' : MT of the competitive inelastic and absorption
      'E'      : energy nodes (eV), NUNR
      'probability', 'total', 'elastic', 'fission', 'capture', 'heating':
                 arrays [NUNR, NBIN]
    """

    section = get_section(mat, 2, 153)
    nbin = section['NBIN']
    nunr = section['NUNR']

    tables = {}
    tables['TEMP'] = section['TEMZ']
    tables['LSSF'] = section['LSSF']
    tables['IINEL'] = section['IINEL']
    tables['IABSO'] = section['IABSO']
    tables['E'] = np.array([section['EUNR'][i] for i in range(1, nunr+1)])
    for name in PROBABILITY_TABLE_REACTIONS:
        key = PROBABILITY_TABLE_REACTIONS[name]
        tables[name] = _matrix(section[key], nunr, nbin)
    return tables


def bondarenko_from_probability_tables(tables: Dict, reaction: str,
                                       sigz: np.ndarray,
                                       bondarenko: Dict = None
                                       ) -> np.ndarray:
    """
    Bondarenko cross sections from the probability tables (narrow
    resonance flux 1/(sigma_t + sigma_0)):

        sigma_x(sigz) = sum_j p_j s_xj/(s_tj + sigz)
                        / sum_j p_j/(s_tj + sigz)

    Returns an array [NUNR, len(sigz)] (barn).
    With LSSF=1 the tables are factors: the cross sections of the bins
    are the factors times the infinite dilution cross sections, taken
    from the Bondarenko table of MF2/MT152 (argument bondarenko, same
    energy nodes).
    """

    p = tables['probability']
    st = tables['total']
    sx = tables[reaction]

    # factors: cross sections of the bins from the infinite dilution
    if tables['LSSF'] == 1:
        if bondarenko is None:
            raise ValueError("LSSF=1: the Bondarenko table is needed")
        if len(bondarenko['E']) != len(tables['E']):
            raise ValueError("The energy nodes of MT152 and MT153 differ")
        total_inf = bondarenko['total'][:, 0]
        reaction_inf = bondarenko[reaction][:, 0]
        st = st * total_inf[:, np.newaxis]
        sx = sx * reaction_inf[:, np.newaxis]

    sigz = np.asarray(sigz, dtype=float)
    result = np.zeros((p.shape[0], len(sigz)))
    for i in range(p.shape[0]):
        for k in range(len(sigz)):
            w = p[i, :] / (st[i, :] + sigz[k])
            if np.sum(w) > 0.0:
                result[i, k] = np.sum(w * sx[i, :]) / np.sum(w)
    return result
