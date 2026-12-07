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

"""Angular distributions from Legendre moments and the propagation of
their covariances to the differential cross section.

With the Legendre moments a_l(E) of an angular distribution (a_0 = 1)
and the cross section sigma(E):

    f(mu, E)     = sum_l (2l+1)/2 P_l(mu) a_l(E)       (per unit cosine)
    sigma(mu, E) = sigma(E) f(mu, E) / (2 pi)           (barn/sr)

Indices of the arrays: k, q cosines; i, j energy groups; l, p Legendre
orders.

The covariance of sigma(mu, E), linear in the relative changes:

    d sigma(mu_k, E_i) = [F_ki d sigma_i + sigma_i sum_l c_kl d a_il]
                         / (2 pi)

    Cov[k i, q j] = [ F_ki F_qj C_sigma[i, j]
                    + sigma_i sigma_j sum_lp c_kl c_qp C_a[i, j, l, p]
                    + F_ki sigma_j sum_p c_qp C_sa[i, j, p]
                    + sigma_i F_qj sum_l c_kl C_sa[j, i, l] ] / (2 pi)^2

with c_kl = (2l+1)/2 P_l(mu_k), F_ki = sum_l c_kl a_il,
C_sa[i, j, l] = Cov[sigma_i, a_l(E_j)].

With the Legendre components s_l = sigma a_l (MT295 and MT296 of
NJOY2016-IAEA/NDS, il0=2) sigma(mu, E) is linear and the propagation
is exact:

    sigma(mu_k, E_i) = sum_l c_kl s_il / (2 pi)
    Cov[k i, q j]    = sum_lp c_kl c_qp Cov[s_il, s_jp] / (2 pi)^2
"""

from typing import List, Tuple

import numpy as np
from numpy.polynomial.legendre import legval


def legendre_polynomials(mu: np.ndarray, nmax: int) -> np.ndarray:
    """
    Legendre polynomials P_l(mu), l = 0..nmax: array [len(mu), nmax+1].
    """

    mu = np.asarray(mu, dtype=float)
    P = np.zeros((len(mu), nmax+1))
    for l in range(nmax+1):
        coeffs = np.zeros(l+1)
        coeffs[-1] = 1.0
        P[:, l] = legval(mu, coeffs)
    return P


def angular_coefficients(mu: np.ndarray, nmax: int) -> np.ndarray:
    """
    c_kl = (2l+1)/2 P_l(mu_k): array [len(mu), nmax+1].
    """

    P = legendre_polynomials(mu, nmax)
    factors = (2.0 * np.arange(nmax+1) + 1.0) / 2.0
    return P * factors[np.newaxis, :]


def moments_with_a0(orders: List[int], moments: np.ndarray) -> np.ndarray:
    """
    Moments a_l for l = 0..max(orders), array [NG, nmax+1] (energy
    first), from the (orders, array [n_orders, NG]) of ERRORR; a_0 = 1
    if order 0 is not given, missing orders are 0.
    """

    nmax = max(orders)
    ng = moments.shape[1]
    a = np.zeros((ng, nmax+1))
    a[:, 0] = 1.0
    for k in range(len(orders)):
        a[:, orders[k]] = moments[k, :]
    return a


def angular_distribution(mu: np.ndarray, a: np.ndarray) -> np.ndarray:
    """
    f(mu_k, E_i) = sum_l c_kl a_il, array [len(mu), NG]
      a : moments [NG, nmax+1] with a_0 (see moments_with_a0)
    """

    c = angular_coefficients(mu, a.shape[1]-1)
    return np.einsum("kl,il->ki", c, a)


def differential_cross_section(mu: np.ndarray, sigma: np.ndarray,
                               a: np.ndarray) -> np.ndarray:
    """
    sigma(mu_k, E_i) = sigma_i f(mu_k, E_i) / (2 pi), barn/sr,
    array [len(mu), NG].
    """

    F = angular_distribution(mu, a)
    return sigma[np.newaxis, :] * F / (2.0 * np.pi)


def angular_xs_and_covariance(
    mu: np.ndarray,
    sigma: np.ndarray,
    a: np.ndarray,
    C_sigma: np.ndarray,
    C_a: np.ndarray,
    C_sa: np.ndarray = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Differential cross section and its covariance (absolute):
      mu      : cosines [K]
      sigma   : cross section [M]
      a       : moments [M, N+1] with a_0 = 1
      C_sigma : Cov[sigma_i, sigma_j] [M, M]
      C_a     : Cov[a_l(E_i), a_p(E_j)] [M, M, N+1, N+1]
      C_sa    : Cov[sigma_i, a_l(E_j)] [M, M, N+1] (optional)
    Returns sigma_mu [K, M] (barn/sr) and C_mu [K, M, K, M].
    """

    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    c = angular_coefficients(mu, a.shape[1]-1)

    # F(mu, E) and the differential cross section
    F = np.einsum("kl,il->ki", c, a)
    sigma_mu = sigma[np.newaxis, :] * F / (2.0 * np.pi)

    # term of the cross section: F_ki F_qj C_sigma[i, j]
    C_mu = np.einsum("ki,qj,ij->kiqj", F, F, C_sigma, optimize=True)

    # term of the moments: sigma_i sigma_j c_kl c_qp C_a[i, j, l, p]
    C_mu = C_mu + np.einsum("i,j,kl,qp,ijlp->kiqj", sigma, sigma, c, c,
                            C_a, optimize=True)

    # cross terms sigma - a
    if C_sa is not None:
        C_mu = C_mu + np.einsum("ki,j,qp,ijp->kiqj", F, sigma, c, C_sa,
                                optimize=True)
        C_mu = C_mu + np.einsum("i,qj,kl,jil->kiqj", sigma, F, c, C_sa,
                                optimize=True)

    C_mu = C_mu / (2.0 * np.pi)**2
    return sigma_mu, C_mu


def angular_xs_from_components(
    mu: np.ndarray, s: np.ndarray, C_s: np.ndarray = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Differential cross section from the Legendre components s_l = sigma
    a_l and, if given, its covariance (exact, linear):
      s   : components [M, N+1] (l = 0..N)
      C_s : Cov[s_l(E_i), s_p(E_j)] [M, M, N+1, N+1]
    Returns sigma_mu [K, M] and C_mu [K, M, K, M] (None without C_s).
    """

    c = angular_coefficients(mu, s.shape[1]-1)
    sigma_mu = np.einsum("kl,il->ki", c, s) / (2.0 * np.pi)
    if C_s is None:
        return sigma_mu, None
    C_mu = np.einsum("kl,qp,ijlp->kiqj", c, c, C_s, optimize=True)
    return sigma_mu, C_mu / (2.0 * np.pi)**2


def order_blocks_to_array(orders: List[int], matrix: np.ndarray
                          ) -> np.ndarray:
    """
    Covariance of the Legendre moments as an array [M, M, N+1, N+1]
    (energies first) from the block matrix of the orders
    (mf34.get_full_matrix: orders ascending, NG rows each); orders not
    given are zero.
    """

    nmax = max(orders)
    ng = matrix.shape[0] // len(orders)
    C = np.zeros((ng, ng, nmax+1, nmax+1))
    for a in range(len(orders)):
        for b in range(len(orders)):
            block = matrix[a*ng:(a+1)*ng, b*ng:(b+1)*ng]
            C[:, :, orders[a], orders[b]] = block
    return C


def angular_std(C_mu: np.ndarray) -> np.ndarray:
    """
    Standard deviation of sigma(mu, E) [K, M] from C_mu [K, M, K, M].
    """

    K = C_mu.shape[0]
    M = C_mu.shape[1]
    std = np.zeros((K, M))
    for k in range(K):
        for i in range(M):
            std[k, i] = np.sqrt(abs(C_mu[k, i, k, i]))
    return std


def integrate_over_cosine(mu: np.ndarray, values: np.ndarray) -> np.ndarray:
    """
    2 pi int_{-1}^{1} values(mu, E) dmu (trapezoidal rule on the mu
    grid): the angle-integrated value of each energy (check: sigma).
    """

    # numpy >= 2 has trapezoid, older versions trapz
    if hasattr(np, "trapezoid"):
        integral = np.trapezoid(values, mu, axis=0)
    else:
        integral = np.trapz(values, mu, axis=0)
    return 2.0 * np.pi * integral
