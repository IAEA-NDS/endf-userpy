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

"""Covariance matrices: standard deviations, correlations, relative and
absolute forms, block matrices, eigenvalues and the nearest symmetric
positive definite matrix."""

from typing import Dict, List, Tuple

import numpy as np


def std_from_variance(var: np.ndarray) -> np.ndarray:
    """
    Standard deviation from a variance vector; a negative variance
    (an invalid matrix) gives the square root of its absolute value.
    """

    return np.sqrt(np.abs(var))


def correlation_matrix(COV: np.ndarray, STD: np.ndarray, STD1: np.ndarray
                       ) -> np.ndarray:
    """
    Compute a correlation matrix from a covariance matrix and the
    standard deviations of its rows (STD) and columns (STD1);
    0 where a standard deviation is 0, values clipped to [-1, 1].
    """

    with np.errstate(divide='ignore', invalid='ignore'):
        CORR = COV / np.outer(STD, STD1)
    CORR = np.nan_to_num(CORR, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(CORR, -1, 1)


def correlation_from_covariance(COV: np.ndarray) -> np.ndarray:
    """
    Correlation matrix of a square covariance matrix (its diagonal
    gives the variances).
    """

    STD = std_from_variance(np.diag(COV))
    return correlation_matrix(COV, STD, STD)


def relative_to_absolute(COV: np.ndarray, x: np.ndarray, x1: np.ndarray
                         ) -> np.ndarray:
    """
    Absolute covariance from a relative one:
       cov_abs[i,j] = cov_rel[i,j] * x[i] * x1[j]
    x, x1: mean values of the rows and the columns (e.g. cross sections)
    """

    return COV * np.outer(x, x1)


def absolute_to_relative(COV: np.ndarray, x: np.ndarray, x1: np.ndarray
                         ) -> np.ndarray:
    """
    Relative covariance from an absolute one (0 where a mean value
    is 0):
       cov_rel[i,j] = cov_abs[i,j] / (x[i] * x1[j])
    """

    with np.errstate(divide='ignore', invalid='ignore'):
        REL = COV / np.outer(x, x1)
    return np.nan_to_num(REL, nan=0.0, posinf=0.0, neginf=0.0)


def block_matrix(blocks: Dict[Tuple[int, int], np.ndarray], keys: List,
                 sizes: List[int]) -> np.ndarray:
    """
    Assemble a symmetric block matrix.
      blocks : {(a, b): matrix of the rows of a and columns of b}; a block
               (b, a) missing is the transpose of (a, b); a block missing
               in both orders is zero
      keys   : the keys a in the order of the blocks (e.g. MT numbers
               or Legendre orders)
      sizes  : the number of rows of each key (e.g. number of groups)
    """

    # offsets of the blocks
    offsets = [0]
    for n in sizes:
        offsets.append(offsets[-1] + n)
    total = offsets[-1]
    M = np.zeros((total, total))

    for ia in range(len(keys)):
        for ib in range(len(keys)):
            a = keys[ia]
            b = keys[ib]
            ra = slice(offsets[ia], offsets[ia+1])
            rb = slice(offsets[ib], offsets[ib+1])
            if (a, b) in blocks:
                M[ra, rb] = blocks[(a, b)]
            elif (b, a) in blocks:
                M[ra, rb] = blocks[(b, a)].T
    return M


def eigenvalues(C: np.ndarray) -> np.ndarray:
    """
    Eigenvalues (ascending) of the symmetric part of a matrix.
    """

    A = (C + C.T) / 2
    return np.linalg.eigvalsh(A)


def is_positive_semidefinite(C: np.ndarray, rtol: float = 1.0e-6) -> bool:
    """
    True if no eigenvalue is below -rtol times the largest eigenvalue
    (the default rtol allows the round-off of data with 7 digits, as on
    ENDF tapes).
    """

    w = eigenvalues(C)
    if len(w) == 0:
        return True
    largest = max(abs(w[0]), abs(w[-1]))
    return bool(w[0] >= -rtol * largest)


def nonzero_submatrix(C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Submatrix of the rows and columns whose diagonal element is not 0
    (groups without data removed), and the indices kept.
    """

    keep = np.nonzero(np.diag(C) != 0.0)[0]
    return C[np.ix_(keep, keep)], keep


def nearest_spd_matrix(C: np.ndarray) -> np.ndarray:
    """
    Returns the positive definite symmetric matrix closest
    to C according to the Frobenius norm (Higham, 1988).
    """

    # ensure symmetry
    A = (C + C.T) / 2

    # SVD of the symmetric matrix
    U, s, Vt = np.linalg.svd(A)
    H = Vt.T @ np.diag(s) @ Vt

    # first approximation SPD
    C_spd = (A + H) / 2

    # ensure exact symmetry
    C_spd = (C_spd + C_spd.T) / 2

    # if positive definite, return it
    try:
        np.linalg.cholesky(C_spd)
        return C_spd
    except np.linalg.LinAlgError:
        pass

    # if not, add the smallest multiple of the identity that makes it
    # positive definite
    n = C.shape[0]
    I = np.eye(n)
    scale = max(np.max(np.abs(np.diag(C_spd))), 1.0e-30)
    k = 1
    epsilon = 1.0e-12 * scale
    while True:
        try:
            np.linalg.cholesky(C_spd + I * epsilon * k)
            return C_spd + I * epsilon * k
        except np.linalg.LinAlgError:
            k *= 2


def sandwich(S: np.ndarray, COV: np.ndarray, S1: np.ndarray = None
             ) -> np.ndarray:
    """
    Sandwich rule: covariance of linear responses, S COV S1^T
    (S1 = S by default). With relative covariances, S are relative
    sensitivities.
    """

    if S1 is None:
        S1 = S
    return np.atleast_2d(S) @ COV @ np.atleast_2d(S1).T


def split_block_matrix(M: np.ndarray, keys: List, sizes: List[int]
                       ) -> Dict[Tuple, np.ndarray]:
    """
    Blocks {(a, b): matrix} of a block matrix (the inverse of
    block_matrix), keys and sizes in the order of the blocks.
    """

    offsets = [0]
    for n in sizes:
        offsets.append(offsets[-1] + n)
    blocks = {}
    for ia in range(len(keys)):
        for ib in range(len(keys)):
            ra = slice(offsets[ia], offsets[ia+1])
            rb = slice(offsets[ib], offsets[ib+1])
            blocks[(keys[ia], keys[ib])] = M[ra, rb].copy()
    return blocks


def regularize_correlations(C: np.ndarray, eps: float = 1.0e-3,
                            clip: bool = False
                            ) -> Tuple[np.ndarray, Dict]:
    """
    Regularization of a covariance matrix whose correlation matrix has
    eigenvalues below -eps times the largest one (not positive
    semi-definite), as ERRORR of NJOY2016-IAEA/NDS does with ireg=1, but
    on the whole matrix given (e.g. the joint matrix of several
    reactions with their cross blocks, or of all the Legendre orders):

      1. negative variances are taken in absolute value;
      2. R' = (R + delta I) / (1 + delta), delta = -lowest + eps*largest,
         R the correlation matrix of the rows with a variance > 0: the
         variances are not changed and all the correlations are divided
         by 1 + delta; the lowest eigenvalue of R' is
         eps*largest/(1+delta) > 0.

    Correlations with |r| > 1 (impossible; e.g. cross blocks of two
    reactions not consistent with their variances) make delta large and
    the regularization meaningless: they are counted in the report and,
    only with clip=True, set to +-1 before step 2.

    Rows with zero variance are left as they are. Returns the new
    covariance matrix and a report {'negative_variances',
    'correlations_above_1', 'max_abs_correlation', 'lowest', 'largest',
    'delta', 'lowest_after'} (delta = 0: no change of the correlations).
    """

    C = (np.asarray(C, dtype=float) + np.asarray(C, dtype=float).T) / 2.0
    C = C.copy()
    report = {}

    # negative variances in absolute value
    n = C.shape[0]
    negative = 0
    for i in range(n):
        if C[i, i] < 0.0:
            C[i, i] = -C[i, i]
            negative = negative + 1
    report['negative_variances'] = negative

    # correlation matrix of the rows with a variance > 0
    keep = np.nonzero(np.diag(C) > 0.0)[0]
    std = np.sqrt(np.diag(C)[keep])
    R = C[np.ix_(keep, keep)] / np.outer(std, std)

    # impossible correlations |r| > 1
    above = np.abs(R) > 1.0 + 1.0e-6
    report['correlations_above_1'] = int(np.sum(above) // 2)
    report['max_abs_correlation'] = float(np.max(np.abs(R))) \
        if R.size > 0 else 0.0
    if clip:
        R = np.clip(R, -1.0, 1.0)
        C[np.ix_(keep, keep)] = R * np.outer(std, std)

    w = np.linalg.eigvalsh(R)
    report['lowest'] = float(w[0]) if len(w) > 0 else 0.0
    report['largest'] = float(w[-1]) if len(w) > 0 else 0.0
    report['delta'] = 0.0
    report['lowest_after'] = report['lowest']
    if len(w) == 0 or w[0] >= -eps * w[-1]:
        return C, report

    # R' = (R + delta I) / (1 + delta)
    delta = -w[0] + eps * w[-1]
    R_new = (R + delta * np.eye(len(keep))) / (1.0 + delta)
    C[np.ix_(keep, keep)] = R_new * np.outer(std, std)
    report['delta'] = float(delta)
    report['lowest_after'] = float(eps * w[-1] / (1.0 + delta))
    return C, report


def add_to_diagonal(C: np.ndarray, fraction: float) -> np.ndarray:
    """
    Simple regularization: each variance increased by a small fraction
    of itself, C[i,i] (1 + fraction); the covariances are not changed
    (the correlations decrease by 1/(1+fraction)).
    """

    C = np.asarray(C, dtype=float).copy()
    for i in range(C.shape[0]):
        C[i, i] = C[i, i] * (1.0 + fraction)
    return C
