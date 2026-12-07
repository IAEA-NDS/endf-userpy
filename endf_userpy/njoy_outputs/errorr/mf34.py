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

"""MF34 of an ERRORR tape (mfcov=34): covariances of the laboratory
Legendre moments of the angular distributions.

MF34 recipe (errorr flavor of endf-parserpy):

  [MAT, 34, MT/ ZA, AWR, 0, IRELCO, NL, NBLK] HEAD
  for k=1 to NBLK:
      (subsection[k])
          [MAT, 34, MT/ 0.0, 0.0, MT1, L, L1, NG] CONT
          repeat [i=1]:
            [MAT, 34, MT/ 0.0, 0.0, NG1[i], IG1[i], NG1[i], IG[i] /
                {COV[i,j]}{j=1 to NG1[i]}] LIST
          until IG[i] == NG
      (/subsection[k])
  endfor
  SEND

Here a subsection is a block of Legendre orders (L, L1) of the same
reaction (MT1 = MT), L <= L1.

MT numbers (NJOY2016-IAEA/NDS for all but MT251):
  MT251 (MT254) covariance of mu-bar (a_1) of MT2 (MT51): block (1,1)
  MT291 (MT292) covariances of a_l: blocks (L,L1), 1 <= L <= L1 <= NL;
                with il0=1 also the blocks (0,L1), cov(a_0, a_L1) with
                a_0 = delta sigma / sigma; with il0=2 also the block
                (0,0), the relative covariance of the cross section
  MT295 (MT296) covariances of sigma*a_l (il0=2), 0 <= L <= L1 <= NL

The form (relative or absolute) is IRELCO of the HEAD record of the
section (also on LANL tapes, whose MF1 has IRELCO=0).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..tapes import get_section, list_mt
from ..linalg import correlation_matrix, block_matrix, std_from_variance
from .averages import get_legendre_moments
from .subsections import subsection_to_matrix


def get_MF34_MT_list(mat: List[Dict]) -> List[int]:
    """
    MT numbers of MF34 (251, 254, 291-299).
    """

    return list_mt(mat, 34)


def get_MF34_section(mat: List[Dict], mt: int) -> Dict:
    """
    The section MF34/MT.
    """

    return get_section(mat, 34, mt)


def is_relative_mf34(mat: List[Dict], mt: int) -> bool:
    """
    True if the covariances of MF34/MT are relative (IRELCO of the
    HEAD record of the section).
    """

    return bool(get_MF34_section(mat, mt)['IRELCO'])


def get_highest_order(mat: List[Dict], mt: int) -> int:
    """
    Highest Legendre order NL of MF34/MT (legord of ERRORR).
    """

    return get_MF34_section(mat, mt)['NL']


def get_blocks_dict(mat: List[Dict], mt: int) -> Dict[Tuple[int, int], int]:
    """
    Dictionary {(L, L1): subsection index} of the blocks of MF34/MT.
    """

    blocks = {}
    d_sub = get_MF34_section(mat, mt)['subsection']
    for k in d_sub:
        blocks[(d_sub[k]['L'], d_sub[k]['L1'])] = k
    return blocks


def get_orders_list(mat: List[Dict], mt: int) -> List[Tuple[int, int]]:
    """
    Blocks (L, L1) of MF34/MT in the order of the tape.
    """

    return list(get_blocks_dict(mat, mt).keys())


def get_legendre_orders(mat: List[Dict], mt: int) -> List[int]:
    """
    Legendre orders present in the blocks of MF34/MT (ascending).
    """

    orders = []
    for L, L1 in get_orders_list(mat, mt):
        if L not in orders:
            orders.append(L)
        if L1 not in orders:
            orders.append(L1)
    return sorted(orders)


def has_block(mat: List[Dict], mt: int, L: int, L1: int) -> bool:
    """
    True if MF34/MT has the block (L, L1) (or (L1, L)).
    """

    blocks = get_blocks_dict(mat, mt)
    return (L, L1) in blocks or (L1, L) in blocks


def get_block_cov(mat: List[Dict], mt: int, L: int, L1: int) -> np.ndarray:
    """
    Covariance matrix [NG, NG] between the moments of orders L (rows)
    and L1 (columns) of MF34/MT, as on the tape; the block (L1, L)
    transposed if only it is given.
    """

    blocks = get_blocks_dict(mat, mt)
    d_sub = get_MF34_section(mat, mt)['subsection']
    if (L, L1) in blocks:
        return subsection_to_matrix(d_sub[blocks[(L, L1)]])
    if (L1, L) in blocks:
        return subsection_to_matrix(d_sub[blocks[(L1, L)]]).T
    raise KeyError(f"MF34/MT{mt} has no block ({L},{L1})")


def get_order_var(mat: List[Dict], mt: int, L: int) -> np.ndarray:
    """
    Variances of the moment of order L (diagonal of the block (L, L));
    zeros if the block is not on the tape (e.g. L=0 with il0=1: the
    variance of a_0 is the relative variance of the cross section,
    MF33 of another tape).
    """

    if not has_block(mat, mt, L, L):
        ng = get_section(mat, 1, 451)['NG']
        return np.zeros(ng)
    return np.diag(get_block_cov(mat, mt, L, L)).copy()


def get_order_std(mat: List[Dict], mt: int, L: int,
                  absolute: bool = False) -> np.ndarray:
    """
    Standard deviation of the moment of order L in each group:
      absolute=False : as on the tape
      absolute=True  : absolute (a relative std is multiplied by the
                       moment of MF3)
    """

    std = std_from_variance(get_order_var(mat, mt, L))
    if absolute and is_relative_mf34(mat, mt):
        orders, moments = get_legendre_moments(mat, mt)
        if L in orders:
            std = std * np.abs(moments[orders.index(L)])
    return std


def get_block_correlations(mat: List[Dict], mt: int, L: int, L1: int,
                           var0: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Correlation matrix between the moments of orders L and L1.
      var0 : variances of order 0 if the tape has no block (0,0)
             (il0=1: the relative variances of the cross section,
             from MF33 of a tape of the same groups)
    """

    COV = get_block_cov(mat, mt, L, L1)
    var = get_order_var(mat, mt, L)
    var1 = get_order_var(mat, mt, L1)
    if var0 is not None and L == 0:
        var = np.asarray(var0)
    if var0 is not None and L1 == 0:
        var1 = np.asarray(var0)
    return correlation_matrix(COV, std_from_variance(var),
                              std_from_variance(var1))


def get_full_matrix(mat: List[Dict], mt: int) -> Tuple[List[int], np.ndarray]:
    """
    Covariance matrix of all the orders of MF34/MT as one symmetric
    block matrix (orders ascending, NG rows each).
    Returns (orders, matrix [n_orders*NG, n_orders*NG]).
    """

    ng = get_section(mat, 1, 451)['NG']
    orders = get_legendre_orders(mat, mt)
    blocks = {}
    for L, L1 in get_orders_list(mat, mt):
        blocks[(L, L1)] = get_block_cov(mat, mt, L, L1)
    sizes = [ng] * len(orders)
    return orders, block_matrix(blocks, orders, sizes)


def get_absolute_block_cov(mat: List[Dict], mt: int, L: int, L1: int
                           ) -> np.ndarray:
    """
    Absolute covariance between the moments of orders L and L1
    (a relative block is multiplied by the moments of MF3).
    """

    COV = get_block_cov(mat, mt, L, L1)
    if not is_relative_mf34(mat, mt):
        return COV
    orders, moments = get_legendre_moments(mat, mt)
    if L not in orders or L1 not in orders:
        raise KeyError(f"MF3/MT{mt} has no moments of orders {L}, {L1}")
    a = moments[orders.index(L)]
    a1 = moments[orders.index(L1)]
    return COV * np.outer(a, a1)
