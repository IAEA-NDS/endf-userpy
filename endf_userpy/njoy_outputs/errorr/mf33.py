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

"""MF33 of an ERRORR tape: covariances of the group cross sections
(mfcov=33, with the contribution of the resonance parameters of MF32)
and of nu-bar (mfcov=31, MT452, 455, 456 in MF33).

MF33 recipe (errorr flavor of endf-parserpy):

  var MAT:  Material number
  var MT:   Reaction number according to ENDF conventions
  var ZA:   ZA = (1000.0 * Z) + A = ZA number
  var AWR:  Ratio of the mass of the material to that of the neutron
  var MTL:  Non-zero value of MTL is used as a flag to indicate that
            reaction MT is one component of the evaluator-defined lumped
            reaction MTL; in this case, no covariance information
            subsections are given for reaction MT and NK=0.
  var NK:   Number of subsections (MAT,MT; MAT1,MT1)
  var subsection/*/MAT1:     MAT number of the second reaction (0: MAT)
  var subsection/*/MT1:      MT number of the second reaction
  var subsection/*/NG:       Number of energy groups
  var subsection/*/NG1[i]:   Number of consecutive groups of row i
  var subsection/*/IG1[i]:   First group of (MAT1,MT1) of row i
  var subsection/*/IG[i]:    Group of (MAT,MT) of row i
  var subsection/*/COV[i,j]: Covariance between group IG[i] of (MAT,MT)
                             and group IG1[i]+j-1 of (MAT1,MT1)

  [MAT, 33, MT/ ZA, AWR, 0, MTL, 0, NK] CONT
  for k=1 to NK:
     (subsection[k])
         [MAT, 33, MT/ 0.0, 0.0, MAT1, MT1, 0, NG] CONT
         repeat [i=1]:
           [MAT, 33, MT/ 0.0, 0.0, NG1[i], IG1[i], NG1[i], IG[i] /
              {COV[i,j]}{j=1 to NG1[i]}] LIST
         until IG[i] == NG
     (/subsection[k])
  endfor
  SEND

The entry MAT1=0 is a flag to indicate that MAT1=MAT. The last row of
the covariance matrix is always given explicitly, even if it contains
only zeros.

A subsection is referred to by its index k or by the tuple (MAT1, MT1)
(MAT1 = 0 or MAT for the same material).
"""

from functools import singledispatch
from typing import Dict, List, Tuple, Union

import numpy as np

from ..tapes import get_section, list_mt
from ..linalg import correlation_matrix, block_matrix, std_from_variance
from .header import get_material, is_relative_cov
from .averages import get_averaged_cross_section
from .subsections import subsection_to_matrix


def get_MF33_MT_reactions_list(mat: List[Dict]) -> List[int]:
    """
    Retrieve the list of reactions available in MF33 on an ERRORR
    output tape
    """

    return list_mt(mat, 33)


def get_MF33_section(mat: List[Dict], mt: int) -> Dict:
    """
    The section MF33/MT.
    """

    return get_section(mat, 33, mt)


def get_MTL_lumped_reaction(mat: List[Dict], mt: int) -> int:
    """
    Retrieve the lumped reaction number in MF33 (0: not lumped)
    """

    return get_MF33_section(mat, mt)['MTL']


def get_NK_subsections_number(mat: List[Dict], mt: int) -> int:
    """
    Retrieve the number of subsections for one mt section in MF33
    """

    return get_MF33_section(mat, mt)['NK']


def is_mt_lumped(mat: List[Dict], mt: int) -> bool:
    """
    Return True if a reaction with mt number is lumped into
    a lumped reaction
    """

    return bool(get_MTL_lumped_reaction(mat, mt))


def get_lumped_reactions_dict(mat: List[Dict]) -> Dict[int, List[int]]:
    """
    Get the MT numbers of the component reactions included in the
    MTL lumped reaction defined by the evaluator
    {MTL1 : [list1 of MTs], MTL2 : [list2 of MTs], ... }
    """

    lumped = {}
    for mt in get_MF33_MT_reactions_list(mat):
        mtl = get_MTL_lumped_reaction(mat, mt)
        if mtl != 0:
            lumped.setdefault(mtl, []).append(mt)
    return lumped


def get_mt_subsections_sub_dict(mat: List[Dict], mt: int
                                ) -> Dict[Tuple[int, int], int]:
    """
    Prepare a dictionary:

      keys : (MAT1, MT1) tuple (MAT1 = MAT for the same material)
      values : subsection index

    it is useful for accessing a subsection using the (MAT1, MT1) tuple
    """

    sub_dict = {}
    if is_mt_lumped(mat, mt):
        return sub_dict
    matd = get_material(mat)
    d_sub = get_MF33_section(mat, mt).get('subsection', {})
    for i in d_sub:
        matx = d_sub[i]['MAT1']
        mat1 = matx if matx != 0 else matd
        t = (mat1, d_sub[i]['MT1'])
        sub_dict[t] = i
    return sub_dict


def get_subsection_index(sub_dict: Dict, t: Tuple[int, int]) -> int:
    """
    Get the subsection index for a given (MAT1, MT1) tuple
    """

    if t not in sub_dict:
        raise KeyError(f"Subsection {t} not found")
    return sub_dict[t]


def get_subsection_MAT1_MT1_data(sub_dict: Dict, index: int
                                 ) -> Tuple[int, int]:
    """
    Get the (MAT1, MT1) tuple from a subsection index
    """

    sub_inv = {i: t for t, i in sub_dict.items()}
    if index not in sub_inv:
        raise KeyError(f"Subsection index={index} not found")
    return sub_inv[index]


def get_subsection_alias(mat: List[Dict], mt: int,
                         isub: Union[int, Tuple[int, int]]) -> Dict:
    """
    Prepare an alias for a given subsection in section mt.
    The subsection can be referred to by the index or by the
    (MAT1, MT1) tuple (MAT1 = 0 for the same material).
    """

    if is_mt_lumped(mat, mt):
        raise KeyError(f"Incorrect argument: MT{mt} is a lumped reaction")

    matd = get_material(mat)
    d_sub = get_MF33_section(mat, mt).get('subsection', {})

    # subsection by its index
    if isinstance(isub, int):
        if isub not in d_sub:
            raise KeyError(
                f"Subsection [MAT,MT,isub] = [{matd},{mt};{isub}] not found"
            )
        return d_sub[isub]

    # subsection by (MAT1, MT1)
    mat1, mt1 = isub
    matx = mat1 if mat1 != 0 else matd
    sub_dict = get_mt_subsections_sub_dict(mat, mt)
    if (matx, mt1) not in sub_dict:
        raise KeyError(
            f"Subsection [MAT,MT;MAT1,MT1] = [{matd},{mt};{mat1},{mt1}] "
            "not found"
        )
    return d_sub[sub_dict[(matx, mt1)]]


def has_subsection(mat: List[Dict], mt: int, mt1: int, mat1: int = 0
                   ) -> bool:
    """
    True if MF33/MT has the subsection (MAT1, MT1).
    """

    if is_mt_lumped(mat, mt):
        return False
    matd = get_material(mat)
    matx = mat1 if mat1 != 0 else matd
    return (matx, mt1) in get_mt_subsections_sub_dict(mat, mt)


def get_subsection_cov(mat: List[Dict], mt: int,
                       isub: Union[int, Tuple[int, int]]) -> np.ndarray:
    """
    Get the covariance matrix [NG, NG] of one subsection
    MF33/MT/'subsection[k]' (as on the tape: relative or absolute)
    """

    return subsection_to_matrix(get_subsection_alias(mat, mt, isub))


def get_subsection_var(mat: List[Dict], mt: int) -> np.ndarray:
    """
    Get the variances of reaction MT (diagonal of the subsection
    (MAT, MT); zeros if the section has no such subsection)
    """

    if not has_subsection(mat, mt, mt):
        ng = get_section(mat, 1, 451)['NG']
        return np.zeros(ng)
    cov = get_subsection_cov(mat, mt, (0, mt))
    return np.diag(cov).copy()


def get_std(mat: List[Dict], mt: int, absolute: bool = False,
            irelco: int = None) -> np.ndarray:
    """
    Standard deviation of reaction MT in each group:
      absolute=False : as on the tape (relative or absolute)
      absolute=True  : absolute (barn), a relative std is multiplied by
                       the cross section of MF3
      irelco         : form of the tape, if MF1 does not give it
                       (LANL NJOY2016)
    """

    std = std_from_variance(get_subsection_var(mat, mt))
    if absolute and is_relative_cov(mat, irelco):
        std = std * get_averaged_cross_section(mat, mt)
    return std


def get_correlations(mat: List[Dict], mt: int, mt1: int,
                     mat_1: List[Dict] = None) -> np.ndarray:
    """
    Correlation matrix of the subsection (MT; MT1):
      mat_1 : the material of MT1 for a cross-material subsection
              (None: the same material)
    """

    if mat_1 is None:
        return get_one_mat_correlations(mat, mt, mt1)
    return get_two_mats_correlations(mat, mat_1, mt, mt1)


@singledispatch
def get_subsection_correlations(arg, *args) -> np.ndarray:
    """
    Prepare the correlation matrix of one subsection:
      get_subsection_correlations(mat, mt, mt1) for one material
      get_subsection_correlations(mat, mat_1, mt, mt1) for a
      cross-material subsection
    """

    raise TypeError("First argument must be a material (list of sections)")


@get_subsection_correlations.register
def _(mat: list, *args) -> np.ndarray:
    """
    Implementation of get_subsection_correlations using singledispatch
    """

    nargs = len(args)
    if nargs == 3 and isinstance(args[0], list):
        return get_two_mats_correlations(mat, args[0], args[1], args[2])
    if nargs == 2:
        return get_one_mat_correlations(mat, args[0], args[1])
    raise TypeError("Input parameters errors")


def get_one_mat_correlations(mat: List[Dict], mt: int, mt1: int
                             ) -> np.ndarray:
    """
    Get the correlations for a subsection with MAT1 == MAT
    """

    COV = get_subsection_cov(mat, mt, (0, mt1))
    STD = std_from_variance(get_subsection_var(mat, mt))
    STD1 = std_from_variance(get_subsection_var(mat, mt1))
    return correlation_matrix(COV, STD, STD1)


def get_two_mats_correlations(mat: List[Dict], mat_1: List[Dict],
                              mt: int, mt1: int) -> np.ndarray:
    """
    Get the correlations for a subsection with MAT1 != MAT
    """

    mat1 = get_material(mat_1)
    COV = get_subsection_cov(mat, mt, (mat1, mt1))
    STD = std_from_variance(get_subsection_var(mat, mt))
    STD1 = std_from_variance(get_subsection_var(mat_1, mt1))
    return correlation_matrix(COV, STD, STD1)


def get_absolute_cov(mat: List[Dict], mt: int, mt1: int,
                     irelco: int = None) -> np.ndarray:
    """
    Absolute covariance matrix (barn^2) of the subsection (MT; MT1)
    of the same material (a relative matrix is multiplied by the cross
    sections of MF3).
    """

    COV = get_subsection_cov(mat, mt, (0, mt1))
    if is_relative_cov(mat, irelco):
        xs = get_averaged_cross_section(mat, mt)
        xs1 = get_averaged_cross_section(mat, mt1)
        COV = COV * np.outer(xs, xs1)
    return COV


def get_covariance_matrix(mat: List[Dict], mts: List[int],
                          absolute: bool = False,
                          irelco: int = None) -> np.ndarray:
    """
    Covariance matrix of several reactions of the same material as one
    symmetric block matrix [len(mts)*NG, len(mts)*NG], blocks in the
    order of mts (subsections missing: zero blocks).
      absolute : absolute covariances (barn^2) instead of the form of
                 the tape
    """

    ng = get_section(mat, 1, 451)['NG']
    blocks = {}
    for mt in mts:
        for mt1 in mts:
            if not has_subsection(mat, mt, mt1):
                continue
            if absolute:
                blocks[(mt, mt1)] = get_absolute_cov(mat, mt, mt1, irelco)
            else:
                blocks[(mt, mt1)] = get_subsection_cov(mat, mt, (0, mt1))
    sizes = [ng] * len(mts)
    return block_matrix(blocks, mts, sizes)
