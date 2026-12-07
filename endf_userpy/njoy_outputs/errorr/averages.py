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

"""Mean values of an ERRORR tape: group cross sections, nu-bar and
mu-bar (MF3), Legendre moments (MF3/MT291-299 of NJOY2016-IAEA/NDS) and
the fission spectrum (MF5).

MF3 recipe (errorr flavor of endf-parserpy):

  if MT >= 291 and MT <= 299:
      [MAT, 3, MT/ ZA, 0.0?, LMIN, LEGORD, NG, 0 /
        {AL[LMIN,i]}{i=1 to NG}] LIST
      for l=LMIN+1 to LEGORD:
          [MAT, 3, MT/ ZA, 0.0?, l, LEGORD, NG, 0 /
            {AL[l,i]}{i=1 to NG}] LIST
      endfor
  else:
      [MAT, 3, MT/ ZA, IZAM, IZAP, LFS, NG, 0 /
        {SIG[i]}{i=1 to NG}] LIST
  endif
  SEND

MF5 recipe:

  [MAT, 5, MT/ 0.0, EFMEAN, 0, 0, NG, 0 / {CHI[i]}{i=1 to NG}] LIST
  SEND

MT numbers of the mean values:
  MT452, 455, 456  nu-bar (total, delayed, prompt; mfcov=31)
  MT251 (MT254)    mu-bar of the elastic scattering (of the first
                   inelastic level, MT51)
  MT291 (MT292)    laboratory Legendre moments a_l of MT2 (MT51)
  MT295 (MT296)    Legendre components sigma*a_l (barn) of MT2 (MT51)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..tapes import get_section, list_mt, list_products, has_section
from ..groups import dict_to_array


def is_legendre_mt(mt: int) -> bool:
    """
    True for the MTs of the Legendre moments (MT291-299), given with
    one LIST record per order.
    """

    return mt >= 291 and mt <= 299


def get_MF3_MT_reactions_list(mat: List[Dict]) -> List[int]:
    """
    Retrieve the list of reactions available in MF3 on an ERRORR
    output tape
    """

    return list_mt(mat, 3)


def get_MF3_products(mat: List[Dict], mt: int) -> List[float]:
    """
    Products (IZAM) of MF3/MT on a radionuclide production tape
    (0.0 for a cross section of the other tapes).
    """

    return list_products(mat, 3, mt)


def get_averaged_cross_section(mat: List[Dict], mt: int,
                               product: Optional[float] = None
                               ) -> np.ndarray:
    """
    Group cross section (barn), nu-bar or mu-bar of MF3/MT, NG values
      product : IZAM of the product on a radionuclide production tape
    For MT291-299 (Legendre moments) use get_legendre_moments.
    """

    if is_legendre_mt(mt):
        raise ValueError(f"MT{mt}: use get_legendre_moments")
    section = get_section(mat, 3, mt, product)
    return dict_to_array(section['SIG'], section['NG'])


def get_product_data(mat: List[Dict], mt: int,
                     product: Optional[float] = None) -> Dict:
    """
    Product data of MF3/MT on a radionuclide production tape:
    {'IZAM', 'IZAP', 'LFS'}.
    """

    section = get_section(mat, 3, mt, product)
    data = {}
    data['IZAM'] = section['IZAM']
    data['IZAP'] = section['IZAP']
    data['LFS'] = section['LFS']
    return data


def get_legendre_moments(mat: List[Dict], mt: int
                         ) -> Tuple[List[int], np.ndarray]:
    """
    Legendre moments of MF3/MT:
      MT291-299 : orders LMIN to LEGORD (a_l, or sigma*a_l for MT295-296)
      MT251, 254: order 1 (mu-bar)
    Returns (orders, array [number of orders, NG]).
    """

    section = get_section(mat, 3, mt)

    # mu-bar: one order
    if not is_legendre_mt(mt):
        ng = section['NG']
        values = dict_to_array(section['SIG'], ng)
        return [1], values[np.newaxis, :]

    # moments from LMIN to LEGORD
    lmin = section['LMIN']
    legord = section['LEGORD']
    ng = section['NG']
    orders = list(range(lmin, legord+1))
    moments = np.zeros((len(orders), ng))
    for k in range(len(orders)):
        moments[k, :] = dict_to_array(section['AL'][orders[k]], ng)
    return orders, moments


def get_nubar(mat: List[Dict], mt: int = 452) -> np.ndarray:
    """
    Group nu-bar of an mfcov=31 tape (MT452 total, 455 delayed,
    456 prompt).
    """

    return get_averaged_cross_section(mat, mt)


def has_fission_spectrum(mat: List[Dict]) -> bool:
    """
    True if the tape has a fission spectrum (MF5, mfcov=35).
    """

    return has_section(mat, 5, 18)


def get_fission_spectrum(mat: List[Dict], mt: int = 18) -> np.ndarray:
    """
    Group fission spectrum chi of MF5/MT (fraction in each group,
    sum 1).
    """

    section = get_section(mat, 5, mt)
    return dict_to_array(section['CHI'], section['NG'])


def get_efmean(mat: List[Dict], mt: int = 18) -> float:
    """
    Incident energy (eV) of the fission spectrum of MF5/MT.
    """

    return get_section(mat, 5, mt)['EFMEAN']
