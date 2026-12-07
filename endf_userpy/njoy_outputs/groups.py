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

"""Group structures: bounds, widths, midpoints, lethargy and the
conversion of the records of NJOY (group indices from 1) to full arrays
(indices from 0)."""

from typing import Dict, Tuple, Union

import numpy as np


def dict_to_array(values: Dict, size: int = None) -> np.ndarray:
    """
    Convert a dictionary of endf-parserpy {1: v1, 2: v2, ...}
    (indices from 1) into a numpy array (indices from 0).
      size : length of the array (missing indices are 0.0);
             default the largest index
    """

    # the largest index gives the default size
    if size is None:
        size = max(values.keys()) if len(values) > 0 else 0
    array = np.zeros(size)
    for i in values:
        array[i-1] = values[i]
    return array


def to_array(values) -> np.ndarray:
    """
    Convert the values of a parser field into a numpy array:
    a list (e.g. the columns of a TAB1 record) as it is, a dictionary
    {1: v1, 2: v2, ...} by its indices (see dict_to_array).
    """

    if isinstance(values, dict):
        return dict_to_array(values)
    return np.asarray(values, dtype=float)


def group_widths(egb: np.ndarray) -> np.ndarray:
    """
    Energy width of each group (NG values from NG+1 bounds).
    """

    egb = np.asarray(egb)
    return egb[1:] - egb[:-1]


def group_lethargy_widths(egb: np.ndarray) -> np.ndarray:
    """
    Lethargy width of each group, ln(E_high/E_low)
    (0 for a group starting at 0 eV).
    """

    egb = np.asarray(egb, dtype=float)
    widths = np.zeros(len(egb)-1)
    for g in range(len(egb)-1):
        # a group starting at zero energy has no lethargy width
        if egb[g] > 0.0:
            widths[g] = np.log(egb[g+1] / egb[g])
    return widths


def group_midpoints(egb: np.ndarray, log: bool = True) -> np.ndarray:
    """
    Midpoint of each group: geometric (log=True) or arithmetic mean
    of its bounds (arithmetic for a group starting at 0 eV).
    """

    egb = np.asarray(egb, dtype=float)
    mid = np.zeros(len(egb)-1)
    for g in range(len(egb)-1):
        if log and egb[g] > 0.0:
            mid[g] = np.sqrt(egb[g] * egb[g+1])
        else:
            mid[g] = 0.5 * (egb[g] + egb[g+1])
    return mid


def find_group(egb: np.ndarray, energy: float) -> int:
    """
    Index (from 0) of the group that contains an energy
    (-1 if the energy is outside the structure).
    """

    egb = np.asarray(egb)
    if energy < egb[0] or energy > egb[-1]:
        return -1
    g = int(np.searchsorted(egb, energy, side='right')) - 1
    # the upper bound belongs to the last group
    if g == len(egb) - 1:
        g = g - 1
    return g


def per_unit_lethargy(values: np.ndarray, egb: np.ndarray) -> np.ndarray:
    """
    Group values (integrated over each group, e.g. a spectrum)
    divided by the lethargy width of the group.
    """

    widths = group_lethargy_widths(egb)
    result = np.zeros(len(widths))
    for g in range(len(widths)):
        if widths[g] > 0.0:
            result[g] = values[g] / widths[g]
    return result


def per_unit_energy(values: np.ndarray, egb: np.ndarray) -> np.ndarray:
    """
    Group values (integrated over each group) divided by the energy
    width of the group (1/eV).
    """

    widths = group_widths(egb)
    result = np.zeros(len(widths))
    for g in range(len(widths)):
        if widths[g] > 0.0:
            result[g] = values[g] / widths[g]
    return result


def count_initial_zeros(C: np.ndarray) -> Union[int, Tuple[int, int]]:
    """
    Returns the number of initial elements (1D array) or initial rows
    and columns (2D array) whose elements are all zeros.

    Returns:
    n_zeros   : int, initial zeros of a 1D array
    rows_zero : int, initial rows all zeros (2D)
    cols_zero : int, initial columns all zero (2D)
    """

    if C.ndim == 1:
        # number of initial zeros
        n_mask = C != 0
        n_zeros = np.argmax(n_mask) if n_mask.any() else C.shape[0]
        return int(n_zeros)

    if C.ndim == 2:
        # rows
        row_mask = np.any(C, axis=1)
        rows_zero = np.argmax(row_mask) if row_mask.any() else C.shape[0]
        # columns
        col_mask = np.any(C, axis=0)
        cols_zero = np.argmax(col_mask) if col_mask.any() else C.shape[1]
        return int(rows_zero), int(cols_zero)

    raise Exception("Dimension error: ndim > 2")


def collapse(values: np.ndarray, weights: np.ndarray, egb_fine: np.ndarray,
             egb_coarse: np.ndarray) -> np.ndarray:
    """
    Collapse group averages of a fine structure to a coarse structure
    with group weights (e.g. the flux of each fine group).
    The bounds of the coarse structure must be bounds of the fine one.
    """

    egb_fine = np.asarray(egb_fine)
    egb_coarse = np.asarray(egb_coarse)
    result = np.zeros(len(egb_coarse)-1)
    for G in range(len(egb_coarse)-1):
        # fine groups inside the coarse group G
        inside = (egb_fine[:-1] >= egb_coarse[G] * (1.0 - 1.0e-9))
        inside = inside & (egb_fine[1:] <= egb_coarse[G+1] * (1.0 + 1.0e-9))
        w = np.sum(weights[inside])
        if w > 0.0:
            result[G] = np.sum(values[inside] * weights[inside]) / w
    return result
