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

"""Group-to-group transfer matrices of a GENDF tape of GROUPR: MF6
(neutrons), MF16 (photons), MF21-26 (protons, deuterons, tritons, He-3,
alphas, residual nuclei).

Records of a section (gendf flavor of endf-parserpy):
  spectrum record (IG = 0, at most one): SPEC[j,iz,il], secondary
      groups IG2LOSPEC+j-1
  production records (IG2LO = 0): FLUXPROD[k,iz,il], PROD[k,iz,il],
      incident group IGPROD[k]; the row of the matrix is PROD*SPEC
      (fission neutrons and photons of fission and capture at low
      incident energies)
  matrix records: FLUX[i,iz,il], MATRIX[i,j,iz,il], incident group
      IG[i], secondary groups IG2LO[i]+j-1

The matrix returned is full: element [g, h] is the cross section
(barn) from incident group g to secondary group h (indices from 0),
for one sigma zero and one Legendre order; the rows of the production
records are built from PROD and SPEC. The Legendre components are those
of the angular distribution without the factor (2l+1)/2.
"""

from typing import Dict, List, Optional

import numpy as np

from ..tapes import get_section, list_mt
from .header import secondary_groups


# MF numbers of the transfer matrices of GROUPR and the particle
MATRIX_FILES = {
    6: "neutron",
    16: "photon",
    21: "proton",
    22: "deuteron",
    23: "triton",
    24: "He-3",
    25: "alpha",
    26: "residual",
}


def get_MT_list(mat: List[Dict], mf: int = 6) -> List[int]:
    """
    MT numbers of the transfer matrices of file MF.
    """

    return list_mt(mat, mf)


def number_of_secondary_groups(mat: List[Dict], mf: int) -> int:
    """
    Number of secondary groups of the matrices of file MF.
    """

    return len(secondary_groups(mat, mf)) - 1


def get_matrix_section(mat: List[Dict], mt: int, mf: int = 6,
                       product: Optional[float] = None) -> Dict:
    """
    The section MF/MT of a transfer matrix.
    """

    return get_section(mat, mf, mt, product)


def get_legendre_order(mat: List[Dict], mt: int, mf: int = 6) -> int:
    """
    Highest Legendre order of the matrix (NL-1).
    """

    return get_matrix_section(mat, mt, mf)['NL'] - 1


def get_transfer_matrix(mat: List[Dict], mt: int, mf: int = 6,
                        iz: int = 0, il: int = 0,
                        product: Optional[float] = None) -> np.ndarray:
    """
    Full transfer matrix [NGI, NG2] (barn) of MF/MT for the sigma zero
    iz and the Legendre order il (indices from 0), with the rows of the
    constant-spectrum part (production records times spectrum).
    """

    section = get_matrix_section(mat, mt, mf, product)
    ngi = section['NGI']
    ng2 = number_of_secondary_groups(mat, mf)
    nz = section['NZ']
    if iz >= nz:
        iz = 0
    M = np.zeros((ngi, ng2))

    # matrix records
    if 'MATRIX' in section:
        for i in section['MATRIX']:
            g = section['IG'][i] - 1
            first = section['IG2LO'][i] - 1
            row = section['MATRIX'][i]
            for j in row:
                M[g, first + j - 1] = row[j][iz+1][il+1]

    # constant spectrum: production records times the spectrum
    if 'PROD' in section and 'SPEC' in section:
        first = section['IG2LOSPEC'] - 1
        spec = section['SPEC']
        for k in section['PROD']:
            g = section['IGPROD'][k] - 1
            prod = section['PROD'][k][iz+1][il+1]
            for j in spec:
                M[g, first + j - 1] = M[g, first + j - 1] + \
                    prod * spec[j][iz+1][il+1]
    return M


def get_matrix_flux(mat: List[Dict], mt: int, mf: int = 6,
                    iz: int = 0, il: int = 0,
                    product: Optional[float] = None) -> np.ndarray:
    """
    Group flux of the incident groups written in MF/MT (production
    records included).
    """

    section = get_matrix_section(mat, mt, mf, product)
    ngi = section['NGI']
    nz = section['NZ']
    if iz >= nz:
        iz = 0
    flux = np.zeros(ngi)
    if 'FLUX' in section:
        for i in section['FLUX']:
            g = section['IG'][i] - 1
            flux[g] = section['FLUX'][i][iz+1][il+1]
    if 'FLUXPROD' in section:
        for k in section['FLUXPROD']:
            g = section['IGPROD'][k] - 1
            flux[g] = section['FLUXPROD'][k][iz+1][il+1]
    return flux


def get_all_orders(mat: List[Dict], mt: int, mf: int = 6, iz: int = 0,
                   product: Optional[float] = None) -> np.ndarray:
    """
    Transfer matrices of all the Legendre orders, array [NL, NGI, NG2].
    """

    nl = get_matrix_section(mat, mt, mf, product)['NL']
    ngi = get_matrix_section(mat, mt, mf, product)['NGI']
    ng2 = number_of_secondary_groups(mat, mf)
    matrices = np.zeros((nl, ngi, ng2))
    for il in range(nl):
        matrices[il] = get_transfer_matrix(mat, mt, mf, iz, il, product)
    return matrices


def production_cross_section(M: np.ndarray) -> np.ndarray:
    """
    Production cross section of each incident group: the sum of the
    row of the P0 matrix (barn; multiplicity times cross section).
    """

    return np.sum(M, axis=1)


def mean_cosine(M0: np.ndarray, M1: np.ndarray) -> np.ndarray:
    """
    Mean cosine of the secondary particles of each incident group:
    sum of the P1 row / sum of the P0 row.
    """

    p0 = np.sum(M0, axis=1)
    p1 = np.sum(M1, axis=1)
    mu = np.zeros(len(p0))
    for g in range(len(p0)):
        if p0[g] != 0.0:
            mu[g] = p1[g] / p0[g]
    return mu


def outgoing_spectrum(M: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Spectrum of the secondary particles for a weight of the incident
    groups (e.g. a group flux): sum_g w_g M[g, h], normalized to 1.
    """

    spectrum = np.asarray(weights) @ M
    total = np.sum(spectrum)
    if total > 0.0:
        spectrum = spectrum / total
    return spectrum


def outgoing_spectrum_of_group(M: np.ndarray, g: int) -> np.ndarray:
    """
    Normalized spectrum of the secondary particles of incident group g
    (row g of the P0 matrix divided by its sum).
    """

    row = M[g, :].copy()
    total = np.sum(row)
    if total > 0.0:
        row = row / total
    return row


def mean_secondary_energy(M: np.ndarray, egb2: np.ndarray) -> np.ndarray:
    """
    Mean energy (eV) of the secondary particles of each incident group,
    with the midpoint of each secondary group (arithmetic mean of its
    bounds).
    """

    egb2 = np.asarray(egb2)
    mid = 0.5 * (egb2[:-1] + egb2[1:])
    p0 = np.sum(M, axis=1)
    mean = np.zeros(M.shape[0])
    for g in range(M.shape[0]):
        if p0[g] != 0.0:
            mean[g] = np.sum(M[g, :] * mid) / p0[g]
    return mean
