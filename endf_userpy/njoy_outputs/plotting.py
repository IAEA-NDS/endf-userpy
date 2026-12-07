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

"""Plots of NJOY output data with matplotlib (imported only when a plot
is made; it is not a dependency of endf-userpy).

2D: multigroup vectors (steps) with uncertainty bands, pointwise cross
sections, both together, matrices (correlation, covariance, transfer),
Legendre moments, angular distributions (curves and maps).
3D: surfaces of Legendre moments a_l(E), of sigma(mu, E) and of
matrices.

Every function returns the matplotlib Figure; the 2D functions accept
an `ax` to draw on existing axes (to combine plots). Several figures
can be written to one PDF with save_pdf.
"""

from typing import List, Optional, Sequence

import numpy as np

from .groups import count_initial_zeros, group_midpoints
from .groups import per_unit_lethargy


def _pyplot():
    """
    matplotlib.pyplot, imported when a plot is made.
    """

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is needed for the plots: "
                          "pip install matplotlib")
    return plt


def _axes(ax=None, figsize=(7.0, 4.5)):
    """
    (figure, axes): new ones, or those of the axes given.
    """

    plt = _pyplot()
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _axes3d(figsize=(8.0, 6.0)):
    """
    (figure, 3D axes).
    """

    plt = _pyplot()
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(projection='3d')
    return fig, ax


def save_pdf(figures: Sequence, path):
    """
    Write several figures to one PDF file, one page each, and close
    them.
    """

    plt = _pyplot()
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf:
        for fig in figures:
            pdf.savefig(fig)
            plt.close(fig)


def close(fig):
    """
    Close a figure (free its memory).
    """

    _pyplot().close(fig)


###############################################################################
#
# 2D: vectors
#
###############################################################################

def plot_group_vector(
    egb: np.ndarray, values: np.ndarray,
    std: Optional[np.ndarray] = None, *,
    ax=None, label: Optional[str] = None, color: Optional[str] = None,
    per_lethargy: bool = False, skip_initial_zeros: bool = True,
    logx: bool = True, logy: bool = True,
    xlabel: str = "E [eV]", ylabel: str = "", title: Optional[str] = None
):
    """
    Multigroup vector as steps, with an uncertainty band +-std if std
    is given (same units as values).
      per_lethargy       : divide values (and std) by the lethargy width
                           (spectra integrated over each group)
      skip_initial_zeros : start at the first group with a value
    """

    fig, ax = _axes(ax)
    x = np.asarray(egb, dtype=float)
    y = np.asarray(values, dtype=float)
    s = None if std is None else np.asarray(std, dtype=float)

    # values per unit lethargy
    if per_lethargy:
        y = per_unit_lethargy(y, x)
        if s is not None:
            s = per_unit_lethargy(s, x)

    # remove the initial zeros (thresholds)
    first = 0
    if skip_initial_zeros:
        first = count_initial_zeros(y)
        if first >= len(y):
            first = 0
    x = x[first:]
    y = y[first:]
    if s is not None:
        s = s[first:]

    # a log axis cannot start at zero energy
    if logx and x[0] <= 0.0:
        x = x.copy()
        x[0] = x[1] / 10.0

    # steps: the value of the group from its lower to its upper bound
    line = ax.step(x, np.r_[y, y[-1]], where='post', linewidth=0.9,
                   label=label, color=color)
    if s is not None:
        lower = np.r_[y - s, y[-1] - s[-1]]
        upper = np.r_[y + s, y[-1] + s[-1]]
        ax.fill_between(x, lower, upper, step='post', alpha=0.25,
                        color=line[0].get_color(), linewidth=0)

    if logx:
        ax.set_xscale('log')
    if logy and np.any(y > 0):
        ax.set_yscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    if label is not None:
        ax.legend()
    ax.grid(True, which='both', alpha=0.3)
    return fig


def plot_pointwise(
    energies: np.ndarray, xs: np.ndarray, *,
    ax=None, label: Optional[str] = None, color: Optional[str] = None,
    logx: bool = True, logy: bool = True,
    xlabel: str = "E [eV]", ylabel: str = "Cross section [barn]",
    title: Optional[str] = None
):
    """
    Pointwise cross section (lin-lin between the points, all points
    plotted).
    """

    fig, ax = _axes(ax)
    ax.plot(energies, xs, linewidth=0.6, label=label, color=color)
    if logx:
        ax.set_xscale('log')
    if logy and np.any(np.asarray(xs) > 0):
        ax.set_yscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    if label is not None:
        ax.legend()
    ax.grid(True, which='both', alpha=0.3)
    return fig


def plot_pointwise_and_groups(
    energies: np.ndarray, xs: np.ndarray, egb: np.ndarray,
    sigma_g: np.ndarray, std_g: Optional[np.ndarray] = None, *,
    ax=None, labels: Sequence[str] = ("pointwise", "group average"),
    title: Optional[str] = None,
    ylabel: str = "Cross section [barn]"
):
    """
    Pointwise cross section (PENDF) together with its group averages
    (GENDF or ERRORR) and their uncertainty band +-std_g (absolute).
    """

    fig, ax = _axes(ax)
    plot_pointwise(energies, xs, ax=ax, label=labels[0], color='0.6',
                   ylabel=ylabel)
    plot_group_vector(egb, sigma_g, std_g, ax=ax, label=labels[1],
                      color='C3', ylabel=ylabel, skip_initial_zeros=True)
    if title is not None:
        ax.set_title(title)
    return fig


def plot_section_array(mt: int, X: np.ndarray, Y: np.ndarray, STD):
    """
    The routine of user_cov.py: plot the cross section Y with the std
    (STD an array) or, if STD is an integer, the array Y alone (e.g. a
    standard deviation) as a function of the group bounds X.
    """

    if isinstance(STD, int):
        return plot_group_vector(X, Y, ylabel="STD(E)",
                                 title=f"Standard deviation for reaction MT={mt}")
    return plot_group_vector(X, Y, STD, ylabel="Cross section [barn]",
                             title=f"Reaction MT={mt} cross section")


###############################################################################
#
# 2D: matrices
#
###############################################################################

def plot_matrix(
    egb: np.ndarray, C: np.ndarray, egb1: Optional[np.ndarray] = None, *,
    kind: str = "correlation", ax=None,
    vmin: Optional[float] = None, vmax: Optional[float] = None,
    xlabel: str = "E [eV]", ylabel: str = "E' [eV]",
    title: Optional[str] = None, bar_label: Optional[str] = None,
    skip_initial_zeros: bool = True
):
    """
    Matrix on the group structures as a color map: rows on the y axis
    (egb), columns on the x axis (egb1, default egb).
      kind : "correlation" (-1 to 1, diverging colors), "covariance"
             (symmetric limits, diverging colors) or "transfer"
             (logarithmic colors, positive values)
      skip_initial_zeros : remove the initial rows and columns of zeros
    """

    plt = _pyplot()
    from matplotlib.colors import LogNorm
    fig, ax = _axes(ax, figsize=(7.0, 5.5))

    if egb1 is None:
        egb1 = egb
    y = np.asarray(egb, dtype=float)
    x = np.asarray(egb1, dtype=float)
    R = np.asarray(C, dtype=float)

    # remove the initial rows and columns of zeros
    if skip_initial_zeros:
        nrows, ncols = count_initial_zeros(R)
        if nrows < R.shape[0] and ncols < R.shape[1]:
            R = R[nrows:, ncols:]
            y = y[nrows:]
            x = x[ncols:]

    # a log axis cannot start at zero energy
    if x[0] <= 0.0:
        x = x.copy()
        x[0] = x[1] / 10.0
    if y[0] <= 0.0:
        y = y.copy()
        y[0] = y[1] / 10.0

    if kind == "correlation":
        vmin = -1.0 if vmin is None else vmin
        vmax = 1.0 if vmax is None else vmax
        pcm = ax.pcolormesh(x, y, R, vmin=vmin, vmax=vmax,
                            cmap='seismic_r', shading='flat')
    elif kind == "covariance":
        largest = np.max(np.abs(R)) if R.size > 0 else 1.0
        vmin = -largest if vmin is None else vmin
        vmax = largest if vmax is None else vmax
        pcm = ax.pcolormesh(x, y, R, vmin=vmin, vmax=vmax,
                            cmap='seismic_r', shading='flat')
    elif kind == "transfer":
        positive = R[R > 0]
        if vmax is None:
            vmax = positive.max() if positive.size > 0 else 1.0
        if vmin is None:
            vmin = max(positive.min(), vmax * 1.0e-8) \
                if positive.size > 0 else vmax * 1.0e-8
        masked = np.ma.masked_less_equal(R, 0.0)
        pcm = ax.pcolormesh(x, y, masked, cmap='viridis', shading='flat',
                            norm=LogNorm(vmin=vmin, vmax=vmax))
    else:
        raise ValueError(f"Unknown kind of matrix: {kind}")

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    if bar_label is None:
        bar_label = kind
    plt.colorbar(pcm, ax=ax, label=bar_label)
    return fig


def plot_sub_covcorr(
    mat: int, mt: int, mat1: int, mt1: int, egb: np.ndarray,
    C: np.ndarray, VMIN: Optional[float] = None,
    VMAX: Optional[float] = None
):
    """
    The routine of user_cov.py: correlation (or covariance) matrix of a
    subsection (MAT, MT; MAT1, MT1); rows MT on the x axis, columns MT1
    on the y axis, as before.
    """

    CT = np.asarray(C).T
    # color limits rounded to 0.1, as in user_cov.py
    if VMIN is None:
        VMIN = np.floor(CT.min() * 10.0) / 10.0
    if VMAX is None:
        VMAX = np.ceil(CT.max() * 10.0) / 10.0
    return plot_matrix(
        egb, CT, kind="correlation", vmin=VMIN, vmax=VMAX,
        xlabel=f"MT={mt} Energy [eV]", ylabel=f"MT1={mt1} Energy [eV]",
        bar_label=f"(MAT={mat}, MT={mt}; MAT1={mat1}, MT1={mt1}) relation"
    )


###############################################################################
#
# 2D: Legendre moments and angular distributions
#
###############################################################################

def plot_legendre_moments(
    egb: np.ndarray, orders: List[int], moments: np.ndarray,
    std: Optional[np.ndarray] = None, *, ax=None,
    ylabel: str = "a_l", title: Optional[str] = None
):
    """
    Legendre moments a_l(E) of each order as steps (linear y axis),
    with uncertainty bands if std [n_orders, NG] is given.
    """

    fig, ax = _axes(ax)
    for k in range(len(orders)):
        s = None if std is None else std[k]
        plot_group_vector(egb, moments[k], s, ax=ax, logy=False,
                          label=f"l={orders[k]}", ylabel=ylabel,
                          skip_initial_zeros=False)
    if title is not None:
        ax.set_title(title)
    return fig


def plot_angular_curves(
    mu: np.ndarray, values: np.ndarray, groups: Sequence[int],
    egb: np.ndarray, std: Optional[np.ndarray] = None, *, ax=None,
    ylabel: str = "dsigma/dOmega [barn/sr]", title: Optional[str] = None
):
    """
    Angular distributions values(mu, E) [K, NG] of some groups (indices
    from 0) as curves of mu, with uncertainty bands if std is given.
    """

    fig, ax = _axes(ax)
    for g in groups:
        label = f"{egb[g]:.3g}-{egb[g+1]:.3g} eV"
        line = ax.plot(mu, values[:, g], label=label, linewidth=1.0)
        if std is not None:
            ax.fill_between(mu, values[:, g] - std[:, g],
                            values[:, g] + std[:, g], alpha=0.25,
                            color=line[0].get_color(), linewidth=0)
    ax.set_xlabel("cos(theta)")
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig


def plot_angular_map(
    mu: np.ndarray, egb: np.ndarray, values: np.ndarray, *, ax=None,
    bar_label: str = "dsigma/dOmega [barn/sr]", log: bool = False,
    title: Optional[str] = None
):
    """
    Map of values(mu, E) [K, NG]: energy groups on the x axis (log),
    cosine on the y axis.
    """

    plt = _pyplot()
    from matplotlib.colors import LogNorm
    fig, ax = _axes(ax, figsize=(7.0, 5.0))
    x = np.asarray(egb, dtype=float)
    if x[0] <= 0.0:
        x = x.copy()
        x[0] = x[1] / 10.0
    # cosine cell edges around the points
    mu = np.asarray(mu, dtype=float)
    edges = np.r_[mu[0], 0.5 * (mu[:-1] + mu[1:]), mu[-1]]
    if log:
        masked = np.ma.masked_less_equal(values, 0.0)
        pcm = ax.pcolormesh(x, edges, masked, shading='flat',
                            norm=LogNorm(), cmap='viridis')
    else:
        pcm = ax.pcolormesh(x, edges, values, shading='flat',
                            cmap='viridis')
    ax.set_xscale('log')
    ax.set_xlabel("E [eV]")
    ax.set_ylabel("cos(theta)")
    if title is not None:
        ax.set_title(title)
    plt.colorbar(pcm, ax=ax, label=bar_label)
    return fig


###############################################################################
#
# 3D surfaces
#
###############################################################################

def _log_midpoints(egb: np.ndarray) -> np.ndarray:
    """
    log10 of the geometric group midpoints (the first bound 0 replaced).
    """

    x = np.asarray(egb, dtype=float)
    if x[0] <= 0.0:
        x = x.copy()
        x[0] = x[1] / 10.0
    return np.log10(group_midpoints(x))


def plot_moments_surface(
    egb: np.ndarray, orders: List[int], moments: np.ndarray, *,
    zlabel: str = "a_l", title: Optional[str] = None,
    elev: float = 25.0, azim: float = -60.0
):
    """
    3D surface of the Legendre moments a_l(E): log10 E, order l, a_l.
    """

    fig, ax = _axes3d()
    X, Y = np.meshgrid(_log_midpoints(egb), np.asarray(orders, dtype=float))
    ax.plot_surface(X, Y, moments, cmap='viridis', edgecolor='k',
                    linewidth=0.2)
    ax.set_xlabel("log10 E [eV]")
    ax.set_ylabel("Legendre order l")
    ax.set_zlabel(zlabel)
    ax.set_yticks(orders)
    ax.view_init(elev=elev, azim=azim)
    if title is not None:
        ax.set_title(title)
    return fig


def plot_angular_surface(
    mu: np.ndarray, egb: np.ndarray, values: np.ndarray, *,
    zlabel: str = "dsigma/dOmega [barn/sr]", title: Optional[str] = None,
    elev: float = 25.0, azim: float = -60.0
):
    """
    3D surface of values(mu, E) [K, NG]: log10 E, cosine, value.
    """

    fig, ax = _axes3d()
    X, Y = np.meshgrid(_log_midpoints(egb), np.asarray(mu, dtype=float))
    ax.plot_surface(X, Y, values, cmap='viridis', edgecolor='none')
    ax.set_xlabel("log10 E [eV]")
    ax.set_ylabel("cos(theta)")
    ax.set_zlabel(zlabel)
    ax.view_init(elev=elev, azim=azim)
    if title is not None:
        ax.set_title(title)
    return fig


def plot_matrix_surface(
    egb: np.ndarray, C: np.ndarray, egb1: Optional[np.ndarray] = None, *,
    zlabel: str = "", title: Optional[str] = None,
    elev: float = 30.0, azim: float = -60.0
):
    """
    3D surface of a matrix on the group structures: log10 E of the
    columns (x), log10 E of the rows (y), value (z).
    """

    if egb1 is None:
        egb1 = egb
    fig, ax = _axes3d()
    X, Y = np.meshgrid(_log_midpoints(egb1), _log_midpoints(egb))
    ax.plot_surface(X, Y, np.asarray(C), cmap='seismic_r',
                    edgecolor='none')
    ax.set_xlabel("log10 E [eV]")
    ax.set_ylabel("log10 E' [eV]")
    ax.set_zlabel(zlabel)
    ax.view_init(elev=elev, azim=azim)
    if title is not None:
        ax.set_title(title)
    return fig
