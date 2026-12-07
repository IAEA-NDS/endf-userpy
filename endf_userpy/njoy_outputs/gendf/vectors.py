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

"""Group cross sections ("vectors") of a GENDF tape of GROUPR: MF3
(cross sections, ratio quantities, nuclide productions) and MF12, MF13
(photon production).

Records of a section (gendf flavor of endf-parserpy), one per incident
group written, group IG[i]:
  FLUX[i,iz,il]   group flux (weight), moment il-1, sigma zero iz
  SIGMA[i,iz,il]  group cross section (barn)
  RATIO[i,iz,il]  ratio quantity (NG2 = 3: MT251-253, 452, 455, 456)
MF12 and MF13 may have, before these records, production records
(groups IGPROD[k] below an energy of GROUPR: FLUXPROD, PROD) and a
spectrum record (SPEC).

The groups not written (below the threshold, above the evaluation,
zero) are zero in the arrays returned. Indices of the arrays: group g
(from 0), sigma zero iz (from 0), Legendre order l (from 0).
"""

from typing import Dict, List, Optional

import numpy as np

from ..tapes import get_section, list_mt, list_products
from .header import get_number_of_groups


def get_MT_list(mat: List[Dict], mf: int = 3) -> List[int]:
    """
    MT numbers of the vectors of file MF (3, 12 or 13).
    """

    return list_mt(mat, mf)


def get_products(mat: List[Dict], mt: int, mf: int = 3) -> List[float]:
    """
    Products (IZAM) of MF3/MT: nuclide productions of GROUPR
    (0.0 for a cross section).
    """

    return list_products(mat, mf, mt)


def _records_to_array(section: Dict, name: str, ig_name: str,
                      ngi: int) -> np.ndarray:
    """
    Array [NGI, NZ, NL] of the records `name` (FLUX, SIGMA, RATIO,
    FLUXPROD, PROD) of a section; groups not written are zero.
    """

    nz = section['NZ']
    nl = section['NL']
    array = np.zeros((ngi, nz, nl))
    if name not in section:
        return array
    for i in section[name]:
        g = section[ig_name][i] - 1
        for iz in range(1, nz+1):
            for il in range(1, nl+1):
                array[g, iz-1, il-1] = section[name][i][iz][il]
    return array


def get_vector(mat: List[Dict], mt: int, mf: int = 3,
               product: Optional[float] = None) -> Dict:
    """
    All the data of a vector section, as arrays [NGI, NZ, NL]:
      'FLUX'  : group flux of the groups written
      'SIGMA' : group cross section (production records included for
                MF12 and MF13)
      'RATIO' : ratio quantity (zeros if not a ratio)
      'NL', 'NZ', 'NGI', 'IZAM', 'LRFLAG', 'TEMPIN'
    """

    section = get_section(mat, mf, mt, product)
    ngi = section['NGI']

    vector = {}
    vector['NL'] = section['NL']
    vector['NZ'] = section['NZ']
    vector['NGI'] = ngi
    vector['IZAM'] = section['IZAM']
    vector['LRFLAG'] = section['LRFLAG']
    vector['TEMPIN'] = section.get('TEMPIN', 0.0)
    vector['FLUX'] = _records_to_array(section, 'FLUX', 'IG', ngi)
    vector['SIGMA'] = _records_to_array(section, 'SIGMA', 'IG', ngi)
    vector['RATIO'] = _records_to_array(section, 'RATIO', 'IG', ngi)

    # production records of MF12 and MF13 (low incident energies)
    if 'PROD' in section:
        flux_prod = _records_to_array(section, 'FLUXPROD', 'IGPROD', ngi)
        prod = _records_to_array(section, 'PROD', 'IGPROD', ngi)
        vector['FLUX'] = vector['FLUX'] + flux_prod
        vector['SIGMA'] = vector['SIGMA'] + prod
    return vector


def get_cross_section(mat: List[Dict], mt: int, mf: int = 3,
                      iz: int = 0, il: int = 0,
                      product: Optional[float] = None) -> np.ndarray:
    """
    Group cross section (barn) of MF/MT, NGI values:
      iz : index of the sigma zero (0: the first, usually infinite
           dilution)
      il : Legendre order (0: the cross section; il > 0 for the
           Legendre moments of the total cross section MT1)
    """

    vector = get_vector(mat, mt, mf, product)
    if iz >= vector['NZ']:
        iz = 0
    return vector['SIGMA'][:, iz, il]


def get_self_shielded(mat: List[Dict], mt: int, il: int = 0,
                      product: Optional[float] = None) -> np.ndarray:
    """
    Self-shielded cross sections [NGI, NZ] of MF3/MT for all the sigma
    zero values (a section with NZ = 1 is repeated in every column).
    """

    vector = get_vector(mat, mt, 3, product)
    ngi = vector['NGI']
    nz_mat = len(get_section(mat, 1, 451)['SIGZ'])
    values = np.zeros((ngi, nz_mat))
    for iz in range(nz_mat):
        if iz < vector['NZ']:
            values[:, iz] = vector['SIGMA'][:, iz, il]
        else:
            values[:, iz] = vector['SIGMA'][:, 0, il]
    return values


def get_flux(mat: List[Dict], mt: int = 1, mf: int = 3, iz: int = 0,
             il: int = 0) -> np.ndarray:
    """
    Group flux (weighting function integrated over the group) written
    with MF/MT (MT1 has it in every group of the material).
    """

    vector = get_vector(mat, mt, mf)
    if iz >= vector['NZ']:
        iz = 0
    return vector['FLUX'][:, iz, il]


def get_ratio(mat: List[Dict], mt: int, iz: int = 0) -> np.ndarray:
    """
    Ratio quantity of MF3/MT (mu-bar MT251, xi MT252, gamma MT253,
    nu-bar MT452, 455, 456), NGI values.
    """

    vector = get_vector(mat, mt, 3)
    if iz >= vector['NZ']:
        iz = 0
    return vector['RATIO'][:, iz, 0]


def get_thresholds(mat: List[Dict], mf: int = 3) -> Dict[int, int]:
    """
    First group (from 0) with a non-zero cross section of each MT of
    file MF.
    """

    thresholds = {}
    for mt in get_MT_list(mat, mf):
        # a section of several products: the first one
        products = get_products(mat, mt, mf)
        xs = get_cross_section(mat, mt, mf, product=products[0]
                               if len(products) > 1 else None)
        nonzero = np.nonzero(xs)[0]
        thresholds[mt] = int(nonzero[0]) if len(nonzero) > 0 else -1
    return thresholds


def reaction_rate(xs: np.ndarray, flux: np.ndarray) -> float:
    """
    Reaction rate sum_g sigma_g phi_g.
    """

    return float(np.sum(xs * flux))


def check_sum(mat: List[Dict], mt_total: int, mts: List[int],
              iz: int = 0) -> np.ndarray:
    """
    Relative difference per group between the cross section of
    mt_total and the sum of those of mts (0 where mt_total is 0).
    """

    total = get_cross_section(mat, mt_total, iz=iz)
    parts = np.zeros(get_number_of_groups(mat))
    for mt in mts:
        parts = parts + get_cross_section(mat, mt, iz=iz)
    diff = np.zeros(len(total))
    for g in range(len(total)):
        if total[g] != 0.0:
            diff[g] = parts[g] / total[g] - 1.0
    return diff
