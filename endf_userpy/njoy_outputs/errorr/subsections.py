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

"""The covariance subsections of ERRORR tapes (MF33, MF34, MF35, MF40)
have the same rows:

  [MAT, MF, MT/ 0.0, 0.0, NG1[i], IG1[i], NG1[i], IG[i] /
      {COV[i,j]}{j=1 to NG1[i]}] LIST

row i gives the covariances between group IG[i] (of the reaction of the
section) and the NG1[i] groups from IG1[i] (of the second reaction);
the rows not given are zero and the last row (IG[i] = NG) is always
given. These routines turn a subsection into a full matrix.
"""

from typing import Dict

import numpy as np


def subsection_to_matrix(subsection: Dict) -> np.ndarray:
    """
    Full covariance matrix [NG, NG] of a subsection
    (rows: groups of the section, columns: groups of the second
    reaction; indices from 0).
    """

    NG = subsection['NG']
    cov = np.zeros((NG, NG))
    # rows given in the subsection
    for i in subsection['IG']:
        NG1 = subsection['NG1'][i]
        ig1 = subsection['IG1'][i] - 1
        ig = subsection['IG'][i] - 1
        row = subsection['COV'][i]
        for j in range(1, NG1+1):
            cov[ig, ig1+j-1] = row[j]
    return cov


def subsection_diagonal(subsection: Dict) -> np.ndarray:
    """
    Diagonal of the covariance matrix of a subsection (the variances,
    for a subsection of a reaction with itself).
    """

    return np.diag(subsection_to_matrix(subsection)).copy()


def matrix_to_subsection_rows(cov: np.ndarray) -> Dict:
    """
    Rows of a subsection from a full matrix (the inverse of
    subsection_to_matrix): for each row with non-zero values, the
    values from the first to the last non-zero column; the last row
    always. Returns {'NG', 'NG1', 'IG1', 'IG', 'COV'} as parser
    dictionaries (indices from 1), to be put into a subsection.
    """

    NG = cov.shape[0]
    rows = {'NG': NG, 'NG1': {}, 'IG1': {}, 'IG': {}, 'COV': {}}
    i = 0
    for ig in range(NG):
        nonzero = np.nonzero(cov[ig, :])[0]
        # rows without values are not written, except the last one
        if len(nonzero) == 0 and ig < NG - 1:
            continue
        if len(nonzero) == 0:
            first = ig
            last = ig
        else:
            first = nonzero[0]
            last = nonzero[-1]
        i = i + 1
        rows['IG'][i] = ig + 1
        rows['IG1'][i] = first + 1
        rows['NG1'][i] = last - first + 1
        values = {}
        for j in range(1, last - first + 2):
            values[j] = float(cov[ig, first+j-1])
        rows['COV'][i] = values
    return rows
