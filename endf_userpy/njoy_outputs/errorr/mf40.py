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

"""MF40 of an ERRORR tape (mfcov=40): covariances of the radionuclide
production cross sections of MF3 (one MF3 and one MF40 section per
product, told apart by IZAM).

MF40 recipe (errorr flavor of endf-parserpy):

  [MAT, 40, MT/ ZA, IZAM, IZAP, LFS, 0, NK] HEAD
  for k=1 to NK:
      (subsection[k])
          [MAT, 40, MT/ 0.0, IZAM1, MAT1, MT1, 0, NG] CONT
          repeat [i=1]:
            [MAT, 40, MT/ 0.0, 0.0, NG1[i], IG1[i], NG1[i], IG[i] /
                {COV[i,j]}{j=1 to NG1[i]}] LIST
          until IG[i] == NG
      (/subsection[k])
  endfor
  SEND

IZAM: product (ZA*10+LFS, ZZZAAA.SSS or -1); IZAM1: product of the
second reaction (0 for an MF3 cross section). IZAP, LFS and IZAM1 may
be 0 on a tape with a single product per reaction.

A product is referred to by its IZAM (see list_products); a subsection
by (MT1, IZAM1) and, for another material, MAT1.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..tapes import get_section, list_mt, list_products
from ..linalg import correlation_matrix, std_from_variance
from .header import is_relative_cov
from .averages import get_averaged_cross_section
from .subsections import subsection_to_matrix


def get_MF40_MT_list(mat: List[Dict]) -> List[int]:
    """
    MT numbers of MF40.
    """

    return list_mt(mat, 40)


def get_MF40_products(mat: List[Dict], mt: int) -> List[float]:
    """
    Products (IZAM) of MF40/MT, in the order of the tape.
    """

    return list_products(mat, 40, mt)


def get_MF40_section(mat: List[Dict], mt: int,
                     product: Optional[float] = None) -> Dict:
    """
    The section MF40/MT of a product (IZAM; not needed if MT has only
    one product).
    """

    return get_section(mat, 40, mt, product)


def get_product_name(izam: float) -> str:
    """
    A readable name of a product: "ZA=29064 LFS=0" from ZA*10+LFS,
    "ZA=29064 level=1" from ZZZAAA.SSS, "fission products" for -1.
    """

    if izam < 0:
        return "fission products"
    if abs(izam - round(izam)) > 1.0e-6:
        za = int(izam)
        level = int(round((izam - za) * 1000.0))
        return f"ZA={za} level={level}"
    za = int(round(izam)) // 10
    lfs = int(round(izam)) % 10
    return f"ZA={za} LFS={lfs}"


def get_subsections_dict(mat: List[Dict], mt: int,
                         product: Optional[float] = None
                         ) -> Dict[Tuple[int, int, float], int]:
    """
    Dictionary {(MAT1, MT1, IZAM1): subsection index} of MF40/MT of a
    product (MAT1 = 0 for the same material, as on the tape).
    """

    sub_dict = {}
    d_sub = get_MF40_section(mat, mt, product)['subsection']
    for k in d_sub:
        sub = d_sub[k]
        sub_dict[(sub['MAT1'], sub['MT1'], sub['IZAM1'])] = k
    return sub_dict


def find_subsection(mat: List[Dict], mt: int, product: Optional[float],
                    mt1: int, izam1: Optional[float] = None,
                    mat1: int = 0) -> Dict:
    """
    The subsection (MAT1, MT1, IZAM1) of MF40/MT of a product.
      izam1 : product of the second reaction (None: the only subsection
              of MT1)
    """

    section = get_MF40_section(mat, mt, product)
    found = []
    for k in section['subsection']:
        sub = section['subsection'][k]
        same_mat = sub['MAT1'] == mat1 or (mat1 == 0 and
                                           sub['MAT1'] == section['MAT'])
        if not same_mat or sub['MT1'] != mt1:
            continue
        if izam1 is None or abs(sub['IZAM1'] - izam1) < 1.0e-6:
            found.append(sub)
    if len(found) == 0:
        raise KeyError(f"MF40/MT{mt} product {product}: no subsection "
                       f"MT1={mt1} IZAM1={izam1}")
    if len(found) > 1:
        raise KeyError(f"MF40/MT{mt} product {product}: several "
                       f"subsections of MT1={mt1}, give IZAM1")
    return found[0]


def get_product_cov(mat: List[Dict], mt: int, product: Optional[float],
                    mt1: int, izam1: Optional[float] = None,
                    mat1: int = 0) -> np.ndarray:
    """
    Covariance matrix [NG, NG] between the production cross section of
    a product of MT (rows) and that of the product IZAM1 of MT1
    (columns), as on the tape.
    """

    sub = find_subsection(mat, mt, product, mt1, izam1, mat1)
    return subsection_to_matrix(sub)


def get_product_var(mat: List[Dict], mt: int,
                    product: Optional[float] = None) -> np.ndarray:
    """
    Variances of the production cross section of a product of MT
    (its subsection with itself: MT1 = MT and IZAM1 = IZAM, or the only
    subsection of MT1 = MT when IZAM1 is 0).
    """

    section = get_MF40_section(mat, mt, product)
    izam = section['IZAM']
    for k in section['subsection']:
        sub = section['subsection'][k]
        if sub['MT1'] != mt:
            continue
        if sub['MAT1'] not in (0, section['MAT']):
            continue
        if abs(sub['IZAM1'] - izam) < 1.0e-6 or sub['IZAM1'] == 0.0:
            return np.diag(subsection_to_matrix(sub)).copy()
    raise KeyError(f"MF40/MT{mt} product {product}: no variances")


def get_product_std(mat: List[Dict], mt: int,
                    product: Optional[float] = None,
                    absolute: bool = False, irelco: int = None
                    ) -> np.ndarray:
    """
    Standard deviation of the production cross section of a product:
      absolute=True : absolute (barn), a relative std is multiplied by
                      the production cross section of MF3
    """

    std = std_from_variance(get_product_var(mat, mt, product))
    if absolute and is_relative_cov(mat, irelco):
        std = std * get_averaged_cross_section(mat, mt, product)
    return std


def get_product_correlations(mat: List[Dict], mt: int,
                             product: Optional[float], mt1: int,
                             izam1: Optional[float] = None) -> np.ndarray:
    """
    Correlation matrix between the production cross sections of a
    product of MT and of the product IZAM1 of MT1 (same material).
    """

    COV = get_product_cov(mat, mt, product, mt1, izam1)
    STD = std_from_variance(get_product_var(mat, mt, product))
    # the product of the second reaction
    if izam1 is None or izam1 == 0.0:
        products1 = get_MF40_products(mat, mt1)
        product1 = products1[0] if len(products1) == 1 else None
    else:
        product1 = izam1
    STD1 = std_from_variance(get_product_var(mat, mt1, product1))
    return correlation_matrix(COV, STD, STD1)
