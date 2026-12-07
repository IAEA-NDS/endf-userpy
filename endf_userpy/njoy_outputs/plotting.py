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
3D: Legendre moments a_l(E) (curves or surface), surfaces of
sigma(mu, E) and of matrices.

Energy axes: logarithmic with ticks 10^n (default), 1.0E+n or n
(log10 E): set_energy_format("power" | "sci" | "log10") for all the
plots, or energy_format= in each one.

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
# Format of the energy axes
#
###############################################################################

# format of the energy axes of all the plots (see set_energy_format)
_ENERGY_FORMAT = {"style": "power"}

# styles of the energy axes
ENERGY_FORMATS = ("power", "sci", "log10")


def set_energy_format(style: str):
    """
    Format of the energy axes of all the plots:
      "power" : logarithmic axis, ticks 10^-2, 10^-1, ... (default)
      "sci"   : logarithmic axis, ticks 1.0E-02, 1.0E-01, ...
      "log10" : ticks -2, -1, ... and the label "log10 E [eV]"
    Each plot also takes energy_format= for itself.
    """

    if style not in ENERGY_FORMATS:
        raise ValueError(f"Unknown energy format {style}: {ENERGY_FORMATS}")
    _ENERGY_FORMAT["style"] = style


def get_energy_format() -> str:
    """
    The format of the energy axes in use.
    """

    return _ENERGY_FORMAT["style"]


def _energy_label(label: str, style: str) -> str:
    """
    Axis label of an energy axis: "E [eV]" becomes "log10 E [eV]" for
    the style "log10".
    """

    if style == "log10" and not label.startswith("log10"):
        return "log10 " + label
    return label


def _format_energy_axis(ax, which: str = "x", style: str = None,
                        values_are_log10: bool = False):
    """
    Ticks of an energy axis in the style asked (see set_energy_format).
      which            : "x", "y" or "z" (3D)
      values_are_log10 : the axis holds log10 E (3D plots) instead of E
                         on a logarithmic scale
    """

    from matplotlib.ticker import FuncFormatter
    if style is None:
        style = get_energy_format()
    axis = getattr(ax, which + "axis")

    if values_are_log10:
        # the values of the axis are log10 E
        if style == "log10":
            fmt = FuncFormatter(lambda v, pos: f"{v:g}")
        elif style == "sci":
            fmt = FuncFormatter(lambda v, pos: f"{10.0**v:.1E}")
        else:
            fmt = FuncFormatter(lambda v, pos: f"$10^{{{v:g}}}$")
        axis.set_major_formatter(fmt)
        return

    # logarithmic scale of E
    if style == "log10":
        fmt = FuncFormatter(lambda v, pos: f"{np.log10(v):g}" if v > 0
                            else "")
        axis.set_major_formatter(fmt)
    elif style == "sci":
        fmt = FuncFormatter(lambda v, pos: f"{v:.1E}")
        axis.set_major_formatter(fmt)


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
    xlabel: str = "E [eV]", ylabel: str = "", title: Optional[str] = None,
    energy_format: Optional[str] = None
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
        _format_energy_axis(ax, "x", energy_format)
        xlabel = _energy_label(xlabel, energy_format or get_energy_format())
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
    title: Optional[str] = None, energy_format: Optional[str] = None
):
    """
    Pointwise cross section (lin-lin between the points, all points
    plotted).
    """

    fig, ax = _axes(ax)
    ax.plot(energies, xs, linewidth=0.6, label=label, color=color)
    if logx:
        ax.set_xscale('log')
        _format_energy_axis(ax, "x", energy_format)
        xlabel = _energy_label(xlabel, energy_format or get_energy_format())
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
    ylabel: str = "Cross section [barn]",
    energy_format: Optional[str] = None
):
    """
    Pointwise cross section (PENDF) together with its group averages
    (GENDF or ERRORR) and their uncertainty band +-std_g (absolute).
    """

    fig, ax = _axes(ax)
    plot_pointwise(energies, xs, ax=ax, label=labels[0], color='0.6',
                   ylabel=ylabel, energy_format=energy_format)
    plot_group_vector(egb, sigma_g, std_g, ax=ax, label=labels[1],
                      color='C3', ylabel=ylabel, skip_initial_zeros=True,
                      energy_format=energy_format)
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
    skip_initial_zeros: bool = True, energy_format: Optional[str] = None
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
    style = energy_format or get_energy_format()
    _format_energy_axis(ax, "x", style)
    _format_energy_axis(ax, "y", style)
    ax.set_xlabel(_energy_label(xlabel, style))
    ax.set_ylabel(_energy_label(ylabel, style))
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
    ylabel: str = "a_l", title: Optional[str] = None,
    energy_format: Optional[str] = None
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
                          skip_initial_zeros=False,
                          energy_format=energy_format)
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
    title: Optional[str] = None, energy_format: Optional[str] = None,
    vmin: Optional[float] = None, vmax: Optional[float] = None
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
                            norm=LogNorm(vmin=vmin, vmax=vmax),
                            cmap='viridis')
    else:
        pcm = ax.pcolormesh(x, edges, values, shading='flat',
                            cmap='viridis', vmin=vmin, vmax=vmax)
    ax.set_xscale('log')
    style = energy_format or get_energy_format()
    _format_energy_axis(ax, "x", style)
    ax.set_xlabel(_energy_label("E [eV]", style))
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


def _log_bounds(egb: np.ndarray) -> np.ndarray:
    """
    log10 of the group bounds (the first bound 0 replaced).
    """

    x = np.asarray(egb, dtype=float)
    if x[0] <= 0.0:
        x = x.copy()
        x[0] = x[1] / 10.0
    return np.log10(x)


def plot_moments_3d(
    egb: np.ndarray, orders: List[int], moments: np.ndarray, *,
    kind: str = "lines", skip_constant: bool = True,
    zlabel: str = "a_l", title: Optional[str] = None,
    elev: float = 25.0, azim: float = -60.0,
    energy_format: Optional[str] = None
):
    """
    Legendre moments a_l(E) in 3D: energy (x), order l (y), a_l (z).
      kind          : "lines", one curve (steps) for each order (default),
                      or "surface" (the orders joined by a surface)
      skip_constant : leave out an order whose values are all equal
                      (a_0 = 1)
    """

    fig, ax = _axes3d()
    style = energy_format or get_energy_format()
    x = _log_bounds(egb)

    # orders to be plotted
    keep = []
    for k in range(len(orders)):
        values = moments[k]
        if skip_constant and np.allclose(values, values[0]):
            continue
        keep.append(k)

    if kind == "surface":
        X, Y = np.meshgrid(_log_midpoints(egb),
                           np.asarray([orders[k] for k in keep], dtype=float))
        Z = np.array([moments[k] for k in keep])
        ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='k',
                        linewidth=0.2)
    else:
        for k in keep:
            # steps: each value from the lower to the upper bound
            xs = np.repeat(x, 2)[1:-1]
            zs = np.repeat(moments[k], 2)
            ys = np.full(len(xs), float(orders[k]))
            ax.plot(xs, ys, zs, linewidth=1.2, label=f"l={orders[k]}")
        ax.legend()

    ax.set_xlim(x[0], x[-1])
    _format_energy_axis(ax, "x", style, values_are_log10=True)
    ax.set_xlabel(_energy_label("E [eV]", style))
    ax.set_ylabel("Legendre order l")
    ax.set_zlabel(zlabel)
    ax.set_yticks([orders[k] for k in keep])
    ax.view_init(elev=elev, azim=azim)
    if title is not None:
        ax.set_title(title)
    return fig


def plot_moments_surface(egb, orders, moments, **kwargs):
    """
    3D surface of the Legendre moments (plot_moments_3d with
    kind="surface").
    """

    return plot_moments_3d(egb, orders, moments, kind="surface", **kwargs)


def plot_angular_surface(
    mu: np.ndarray, egb: np.ndarray, values: np.ndarray, *,
    zlabel: str = "dsigma/dOmega [barn/sr]", title: Optional[str] = None,
    elev: float = 25.0, azim: float = -60.0,
    energy_format: Optional[str] = None
):
    """
    3D surface of values(mu, E) [K, NG]: energy (x), cosine (y), value.
    """

    fig, ax = _axes3d()
    style = energy_format or get_energy_format()
    X, Y = np.meshgrid(_log_midpoints(egb), np.asarray(mu, dtype=float))
    ax.plot_surface(X, Y, values, cmap='viridis', edgecolor='none')
    ax.set_xlim(X.min(), X.max())
    _format_energy_axis(ax, "x", style, values_are_log10=True)
    ax.set_xlabel(_energy_label("E [eV]", style))
    ax.set_ylabel("cos(theta)")
    ax.set_zlabel(zlabel)
    ax.view_init(elev=elev, azim=azim)
    if title is not None:
        ax.set_title(title)
    return fig


def plot_matrix_surface(
    egb: np.ndarray, C: np.ndarray, egb1: Optional[np.ndarray] = None, *,
    zlabel: str = "", title: Optional[str] = None,
    elev: float = 30.0, azim: float = -60.0,
    energy_format: Optional[str] = None
):
    """
    3D surface of a matrix on the group structures: energy of the
    columns (x), energy of the rows (y), value (z).
    """

    if egb1 is None:
        egb1 = egb
    fig, ax = _axes3d()
    style = energy_format or get_energy_format()
    X, Y = np.meshgrid(_log_midpoints(egb1), _log_midpoints(egb))
    ax.plot_surface(X, Y, np.asarray(C), cmap='seismic_r',
                    edgecolor='none')
    ax.set_xlim(X.min(), X.max())
    ax.set_ylim(Y.min(), Y.max())
    _format_energy_axis(ax, "x", style, values_are_log10=True)
    _format_energy_axis(ax, "y", style, values_are_log10=True)
    ax.set_xlabel(_energy_label("E [eV]", style))
    ax.set_ylabel(_energy_label("E' [eV]", style))
    ax.set_zlabel(zlabel)
    ax.view_init(elev=elev, azim=azim)
    if title is not None:
        ax.set_title(title)
    return fig


###############################################################################
#
# Combinations: uncertainties, comparisons, block matrices, eigenvalues
#
###############################################################################

def plot_with_relative_uncertainty(
    egb: np.ndarray, values: np.ndarray, std: np.ndarray, *,
    std_is_relative: bool = False, label: Optional[str] = None,
    ylabel: str = "Cross section [barn]", title: Optional[str] = None,
    per_lethargy: bool = False, logy: bool = True,
    energy_format: Optional[str] = None
):
    """
    Two panels with a common energy axis: the multigroup values with
    their band +-std (top) and the relative standard deviation in %
    (bottom).
      std_is_relative : std is relative (fraction) instead of absolute
    """

    plt = _pyplot()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, sharex=True, figsize=(7.0, 6.0),
        gridspec_kw={'height_ratios': [2, 1]}
    )
    values = np.asarray(values, dtype=float)
    std = np.asarray(std, dtype=float)

    # absolute and relative standard deviations
    if std_is_relative:
        rel = std
        absolute = std * np.abs(values)
    else:
        absolute = std
        rel = np.zeros(len(values))
        nonzero = values != 0.0
        rel[nonzero] = std[nonzero] / np.abs(values[nonzero])

    plot_group_vector(egb, values, absolute, ax=ax1, label=label,
                      ylabel=ylabel, per_lethargy=per_lethargy, logy=logy,
                      xlabel="", energy_format=energy_format)
    plot_group_vector(egb, rel * 100.0, ax=ax2, ylabel="rel. std [%]",
                      logy=False, color='C3', energy_format=energy_format)
    if title is not None:
        ax1.set_title(title)
    fig.tight_layout()
    return fig


def plot_comparison(
    egb: np.ndarray, vectors: Sequence[np.ndarray], labels: Sequence[str],
    *, reference: int = 0, std_reference: Optional[np.ndarray] = None,
    pointwise: Optional[tuple] = None,
    ylabel: str = "Cross section [barn]", title: Optional[str] = None,
    logy: bool = True, energy_format: Optional[str] = None
):
    """
    Several multigroup vectors on the same groups (top) and their ratios
    to the reference vector (bottom), with the band +-std_reference
    (relative, fraction) of the reference around 1.
      pointwise : optional (energies, xs, label) drawn in the top panel
                  (e.g. the PENDF cross section)
    Typical use: group averages of PENDF, GENDF and ERRORR; two
    libraries; two versions of NJOY.
    """

    plt = _pyplot()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, sharex=True, figsize=(7.0, 6.0),
        gridspec_kw={'height_ratios': [2, 1]}
    )

    # pointwise data behind the vectors
    if pointwise is not None:
        energies, xs, plabel = pointwise
        plot_pointwise(energies, xs, ax=ax1, label=plabel, color='0.7',
                       ylabel=ylabel, xlabel="", logy=logy,
                       energy_format=energy_format)

    # vectors
    for k in range(len(vectors)):
        plot_group_vector(egb, vectors[k], ax=ax1, label=labels[k],
                          color=f"C{k}", ylabel=ylabel, xlabel="",
                          logy=logy, energy_format=energy_format)

    # ratios to the reference
    ref = np.asarray(vectors[reference], dtype=float)
    if std_reference is not None:
        ones = np.ones(len(ref))
        plot_group_vector(egb, ones, np.asarray(std_reference), ax=ax2,
                          color='0.5', logy=False, skip_initial_zeros=False,
                          energy_format=energy_format)
    for k in range(len(vectors)):
        if k == reference:
            continue
        ratio = np.zeros(len(ref))
        nonzero = ref != 0.0
        ratio[nonzero] = np.asarray(vectors[k])[nonzero] / ref[nonzero]
        plot_group_vector(egb, ratio, ax=ax2, color=f"C{k}", logy=False,
                          ylabel=f"ratio to {labels[reference]}",
                          energy_format=energy_format)
        # the ratio over the band of the reference
        ax2.lines[-1].set_linewidth(1.6)
        ax2.lines[-1].set_zorder(3)
    if title is not None:
        ax1.set_title(title)
    fig.tight_layout()
    return fig


def plot_uncertainty_summary(
    egb: np.ndarray, rel_std: dict, *, title: Optional[str] = None,
    logy: bool = False, energy_format: Optional[str] = None
):
    """
    Relative standard deviations (fractions) of several quantities in %,
    in one plot: rel_std = {label: values}.
    """

    fig, ax = _axes()
    for label in rel_std:
        plot_group_vector(egb, np.asarray(rel_std[label]) * 100.0, ax=ax,
                          label=label, ylabel="rel. std [%]", logy=logy,
                          energy_format=energy_format)
    if title is not None:
        ax.set_title(title)
    return fig


def plot_block_matrix(
    C: np.ndarray, labels: Sequence[str], sizes: Sequence[int], *,
    kind: str = "correlation", title: Optional[str] = None,
    bar_label: Optional[str] = None
):
    """
    Block matrix of several quantities (e.g. the correlations of several
    reactions, mf33.get_covariance_matrix, or of several Legendre
    orders, mf34.get_full_matrix), on the group index axes: lines
    separate the blocks and each block is labelled (energy increasing
    inside each block).
      kind : "correlation" (-1 to 1) or "covariance"
    """

    plt = _pyplot()
    fig, ax = _axes(figsize=(7.0, 6.0))
    C = np.asarray(C, dtype=float)
    if kind == "correlation":
        vmin = -1.0
        vmax = 1.0
    else:
        vmax = np.max(np.abs(C)) if C.size > 0 else 1.0
        vmin = -vmax
    pcm = ax.pcolormesh(C, vmin=vmin, vmax=vmax, cmap='seismic_r')

    # block boundaries and labels at the block centres
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    for b in offsets[1:-1]:
        ax.axhline(b, color='k', linewidth=0.8)
        ax.axvline(b, color='k', linewidth=0.8)
    centres = 0.5 * (offsets[:-1] + offsets[1:])
    ax.set_xticks(centres)
    ax.set_xticklabels(labels)
    ax.set_yticks(centres)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, offsets[-1])
    ax.set_ylim(0, offsets[-1])
    ax.set_aspect('equal')
    if title is not None:
        ax.set_title(title)
    plt.colorbar(pcm, ax=ax, label=bar_label or kind)
    return fig


def plot_eigenvalues(C: np.ndarray, *, title: Optional[str] = None,
                     ax=None):
    """
    Eigenvalues of the symmetric part of a matrix, by decreasing
    absolute value (log scale): positive in blue, negative in red. A
    covariance matrix must have no negative eigenvalues (beyond the
    round-off).
    """

    fig, ax = _axes(ax)
    A = (np.asarray(C) + np.asarray(C).T) / 2.0
    w = np.linalg.eigvalsh(A)
    order = np.argsort(-np.abs(w))
    w = w[order]
    index = np.arange(1, len(w)+1)
    positive = w > 0.0
    ax.semilogy(index[positive], w[positive], 'o', markersize=3,
                color='C0', label="positive")
    if np.any(~positive):
        ax.semilogy(index[~positive], -w[~positive], 'o', markersize=3,
                    color='C3', label="negative (absolute value)")
    ax.set_xlabel("eigenvalue number")
    ax.set_ylabel("|eigenvalue|")
    if title is not None:
        ax.set_title(title)
    ax.legend()
    ax.grid(True, which='both', alpha=0.3)
    return fig


###############################################################################
#
# URR, transfer matrices, angular uncertainties
#
###############################################################################

def plot_self_shielding(
    table: dict, reaction: str, *, title: Optional[str] = None,
    energy_format: Optional[str] = None
):
    """
    Self-shielding factors of a Bondarenko table (pendf.urr) as a
    function of the energy, one curve per sigma zero.
    """

    from .pendf.urr import self_shielding_factors
    fig, ax = _axes()
    factors = self_shielding_factors(table, reaction)
    for j in range(len(table['SIGZ'])):
        ax.plot(table['E'], factors[:, j], marker='.',
                label=f"sigma0 = {table['SIGZ'][j]:.3g} b")
    ax.set_xscale('log')
    style = energy_format or get_energy_format()
    _format_energy_axis(ax, "x", style)
    ax.set_xlabel(_energy_label("E [eV]", style))
    ax.set_ylabel(f"self-shielding factor ({reaction})")
    if title is not None:
        ax.set_title(title)
    ax.legend()
    ax.grid(True, which='both', alpha=0.3)
    return fig


def plot_probability_table(
    tables: dict, node: int, reaction: str = "total", *,
    title: Optional[str] = None
):
    """
    Probability table of one energy node (pendf.urr): probability of
    each bin against the cross section (or factor) of the bin.
    """

    fig, ax = _axes()
    p = tables['probability'][node]
    x = tables[reaction][node]
    ax.bar(np.arange(1, len(p)+1), p, color='C0')
    ax.set_xlabel("bin")
    ax.set_ylabel("probability")
    ax2 = ax.twinx()
    ax2.plot(np.arange(1, len(p)+1), x, 'o-', color='C3')
    ax2.set_ylabel(f"{reaction} of the bin")
    if title is None:
        title = f"probability table at E = {tables['E'][node]:.4g} eV"
    ax.set_title(title)
    return fig


def plot_outgoing_spectra(
    M: np.ndarray, egb2: np.ndarray, groups: Sequence[int],
    egb: np.ndarray, *, per_lethargy: bool = True,
    title: Optional[str] = None, energy_format: Optional[str] = None
):
    """
    Normalized spectra of the secondary particles of some incident
    groups (rows of a P0 transfer matrix, indices from 0), per unit
    lethargy by default.
    """

    fig, ax = _axes()
    for g in groups:
        row = np.asarray(M[g, :], dtype=float)
        total = np.sum(row)
        if total > 0.0:
            row = row / total
        label = f"E = {egb[g]:.3g}-{egb[g+1]:.3g} eV"
        plot_group_vector(egb2, row, ax=ax, label=label,
                          per_lethargy=per_lethargy,
                          xlabel="E' [eV]",
                          ylabel="spectrum per unit lethargy"
                          if per_lethargy else "spectrum",
                          energy_format=energy_format)
    if title is not None:
        ax.set_title(title)
    return fig


def plot_angular_uncertainty_map(
    mu: np.ndarray, egb: np.ndarray, values: np.ndarray, std: np.ndarray,
    *, title: Optional[str] = None, energy_format: Optional[str] = None,
    vmax: Optional[float] = None, percentile: float = 98.0
):
    """
    Map of the relative standard deviation (%) of sigma(mu, E) [K, NG]
    (0 where the value is 0). Where sigma(mu, E) crosses zero the
    relative value is very large: the color scale ends at vmax, by
    default the given percentile of the values.
    """

    rel = np.zeros(values.shape)
    nonzero = values != 0.0
    rel[nonzero] = 100.0 * np.abs(std[nonzero] / values[nonzero])
    if vmax is None:
        vmax = float(np.percentile(rel[nonzero], percentile)) \
            if np.any(nonzero) else 1.0
    return plot_angular_map(mu, egb, rel, bar_label="rel. std [%]",
                            title=title, energy_format=energy_format,
                            vmin=0.0, vmax=vmax)
