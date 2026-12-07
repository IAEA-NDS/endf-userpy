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

"""Pointwise cross sections of a PENDF tape (MF3 of RECONR, BROADR,
HEATR, THERMR, GASPR, ...): energies and cross sections, interpolation,
and group averages computed from them (to be compared with GROUPR and
ERRORR).

The cross sections of a PENDF tape are linearized by RECONR:
lin-lin interpolation (INT=2) between the points.
"""

from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from ..tapes import get_section, list_mt
from ..groups import to_array


def get_temperature(mat: List[Dict]) -> float:
    """
    Temperature (K) of a PENDF material (TEMP of MF1/MT451).
    """

    return get_section(mat, 1, 451)['TEMP']


def get_temperatures(materials: List[List[Dict]]) -> List[float]:
    """
    Temperatures (K) of the materials of a PENDF tape
    (one material per temperature).
    """

    temps = []
    for mat in materials:
        temps.append(get_temperature(mat))
    return temps


def select_temperature(materials: List[List[Dict]], temp: float,
                       tol: float = 0.1) -> List[Dict]:
    """
    The material of a PENDF tape at a temperature (K), within tol.
    """

    for mat in materials:
        if abs(get_temperature(mat) - temp) <= tol:
            return mat
    raise KeyError(f"No material at {temp} K: {get_temperatures(materials)}")


def list_reactions(mat: List[Dict], mf: int = 3) -> List[int]:
    """
    MT numbers of the pointwise cross sections (MF3 by default;
    MF23 on a photo-atomic PENDF tape).
    """

    return list_mt(mat, mf)


def get_pointwise_xs(mat: List[Dict], mt: int, mf: int = 3
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pointwise cross section of reaction MT: energies (eV) and cross
    sections (barn) as numpy arrays.
    """

    section = get_section(mat, mf, mt)
    table = section['xstable']
    energies = to_array(table['E'])
    xs = to_array(table['xs'])
    return energies, xs


def get_reaction_data(mat: List[Dict], mt: int, mf: int = 3) -> Dict:
    """
    Q values, LR flag and threshold of reaction MT:
    {'QM', 'QI', 'LR', 'THRESHOLD'} (threshold: first energy with a
    non-zero cross section).
    """

    section = get_section(mat, mf, mt)
    energies, xs = get_pointwise_xs(mat, mt, mf)
    nonzero = np.nonzero(xs)[0]
    if len(nonzero) > 0:
        threshold = energies[nonzero[0]]
    else:
        threshold = energies[-1]
    data = {}
    data['QM'] = section['QM']
    data['QI'] = section['QI']
    data['LR'] = section['LR']
    data['THRESHOLD'] = threshold
    return data


def interpolate_xs(energies: np.ndarray, xs: np.ndarray,
                   points: Union[float, np.ndarray]) -> np.ndarray:
    """
    Cross section at given energies, lin-lin interpolation of the
    pointwise data (0 outside the energy range).
    """

    return np.interp(points, energies, xs, left=0.0, right=0.0)


def union_grid(*grids: np.ndarray) -> np.ndarray:
    """
    Union of energy grids (sorted, without repeated points).
    """

    allpoints = np.concatenate([np.asarray(g, dtype=float) for g in grids])
    return np.unique(allpoints)


def _weight_on_grid(weight, grid: np.ndarray) -> np.ndarray:
    """
    Values of the weight function at the points of a grid:
    "const", "1/e", a tabulated function (energies, values) with lin-lin
    interpolation, or a Python function of the energy.
    """

    if isinstance(weight, str):
        if weight.lower() == "const":
            return np.ones(len(grid))
        if weight.lower() == "1/e":
            return 1.0 / grid
        raise ValueError(f"Unknown weight function: {weight}")
    if isinstance(weight, tuple):
        e_w, w = weight
        return np.interp(grid, e_w, w)
    return np.array([weight(e) for e in grid])


def group_average(
    energies: np.ndarray, xs: np.ndarray, egb: np.ndarray,
    weight: Union[str, Tuple[np.ndarray, np.ndarray], Callable] = "1/e",
    weight_grid: Optional[np.ndarray] = None,
    nsub: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Group averages of a pointwise cross section with a weight function:

        sigma_g = int_g sigma(E) w(E) dE / int_g w(E) dE

    Returns (sigma_g, flux_g), flux_g = int_g w(E) dE.
      egb         : group bounds (NG+1, ascending)
      weight      : "const", "1/e", (energies, values) tabulated lin-lin,
                    or a function w(E)
      weight_grid : extra points for a weight given as a function
      nsub        : subdivisions of each panel for a function w(E)

    The integrals are done on the union grid of the cross section, the
    group bounds and the weight points, where sigma is linear:
      - "const" and tabulated weights: Simpson rule on each panel, exact
        for the product of two linear functions;
      - "1/e": exact, int (a + b E)/E dE = a ln(E2/E1) + b (E2 - E1);
      - a function w(E): Simpson rule on nsub subpanels of each panel.
    """

    egb = np.asarray(egb, dtype=float)
    ng = len(egb) - 1

    # union grid inside the range of the group structure
    grids = [energies, egb]
    if isinstance(weight, tuple):
        grids.append(np.asarray(weight[0], dtype=float))
    if weight_grid is not None:
        grids.append(np.asarray(weight_grid, dtype=float))
    grid = union_grid(*grids)
    grid = grid[(grid >= egb[0]) & (grid <= egb[-1])]

    # cross section on the union grid (lin-lin, 0 outside its range)
    sig = interpolate_xs(energies, xs, grid)

    # integrals of sigma*w and of w on each panel of the union grid
    e1 = grid[:-1]
    e2 = grid[1:]
    s1 = sig[:-1]
    s2 = sig[1:]
    is_1_over_e = isinstance(weight, str) and weight.lower() == "1/e"
    is_function = callable(weight) and not isinstance(weight, tuple)

    if is_1_over_e:
        # sigma linear on the panel: sigma = a + b E
        b = (s2 - s1) / (e2 - e1)
        a = s1 - b * e1
        log_ratio = np.log(e2 / e1)
        int_sw = a * log_ratio + b * (e2 - e1)
        int_w = log_ratio
    elif is_function:
        int_sw = np.zeros(len(e1))
        int_w = np.zeros(len(e1))
        for k in range(nsub):
            # subpanel k of each panel
            ea = e1 + (e2 - e1) * k / nsub
            eb = e1 + (e2 - e1) * (k + 1) / nsub
            em = 0.5 * (ea + eb)
            sa = interpolate_xs(energies, xs, ea)
            sb = interpolate_xs(energies, xs, eb)
            sm = interpolate_xs(energies, xs, em)
            wa = _weight_on_grid(weight, ea)
            wb = _weight_on_grid(weight, eb)
            wm = _weight_on_grid(weight, em)
            h = (eb - ea) / 6.0
            int_sw = int_sw + h * (sa * wa + 4.0 * sm * wm + sb * wb)
            int_w = int_w + h * (wa + 4.0 * wm + wb)
    else:
        w = _weight_on_grid(weight, grid)
        w1 = w[:-1]
        w2 = w[1:]
        sm = 0.5 * (s1 + s2)
        wm = 0.5 * (w1 + w2)
        h = (e2 - e1) / 6.0
        int_sw = h * (s1 * w1 + 4.0 * sm * wm + s2 * w2)
        int_w = h * (w1 + 4.0 * wm + w2)

    # sum the panels of each group
    sigma_g = np.zeros(ng)
    flux_g = np.zeros(ng)
    group_of_panel = np.searchsorted(egb, e1, side='right') - 1
    for g in range(ng):
        inside = group_of_panel == g
        flux_g[g] = np.sum(int_w[inside])
        if flux_g[g] > 0.0:
            sigma_g[g] = np.sum(int_sw[inside]) / flux_g[g]
    return sigma_g, flux_g


def sum_reactions(mat: List[Dict], mts: List[int], mf: int = 3
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sum of the pointwise cross sections of several reactions on the
    union of their grids (e.g. a lumped reaction or a check of MT1).
    """

    grids = []
    for mt in mts:
        energies, xs = get_pointwise_xs(mat, mt, mf)
        grids.append(energies)
    grid = union_grid(*grids)
    total = np.zeros(len(grid))
    for mt in mts:
        energies, xs = get_pointwise_xs(mat, mt, mf)
        total = total + interpolate_xs(energies, xs, grid)
    return grid, total
