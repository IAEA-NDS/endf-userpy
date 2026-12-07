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

"""Example 03: ERRORR tapes of angular distributions (MF34).

U-235 elastic scattering (ENDF/B-VIII.0, LANL 30 groups, legord=2,
il0=2 of NJOY2016-IAEA/NDS):
- MT291: laboratory Legendre moments a_0 (=1), a_1, a_2 and the blocks
  (L, L1) of their covariances, (0,0) being the relative covariance of
  the cross section;
- MT295: the components sigma*a_l and their covariances, from which the
  differential cross section and its uncertainty are computed.
The LANL tape (legord=1, MT251 mu-bar) is read at the end.

Output: tables (.txt) and plots (.pdf) in examples/njoy_outputs/output.
"""

import numpy as np

from endf_userpy.njoy_outputs import tapes, tables, plotting, linalg, angular
from endf_userpy.njoy_outputs.errorr import header, averages, mf34

from common import data, output


mat = tapes.read_material(data("u235_e80_mf34_legord2_il0_2.errorr"),
                          "errorr")
egb = header.get_cov_energy_grid(mat)
group = np.arange(1, len(egb))
print("MF34 sections:", mf34.get_MF34_MT_list(mat))

###############################################################################
# MT291: Legendre moments and their uncertainties
###############################################################################

orders, moments = averages.get_legendre_moments(mat, 291)
print("MT291 orders:", orders, " blocks:", mf34.get_orders_list(mat, 291))
print("MT291 relative covariances:", mf34.is_relative_mf34(mat, 291))

# table of the moments and their standard deviations
columns = {"group": group, "E_low": egb[:-1]}
std = np.zeros(moments.shape)
for k in range(len(orders)):
    std[k] = mf34.get_order_std(mat, 291, orders[k])
    columns[f"a{orders[k]}"] = moments[k]
    columns[f"std a{orders[k]}"] = std[k]
tables.write_table(output("03_u235_moments.txt"), columns,
                   title="U-235 elastic lab Legendre moments (MT291)")

figures = []
figures.append(plotting.plot_legendre_moments(
    egb, orders[1:], moments[1:], std[1:],
    title="U-235 elastic: a_1, a_2 with 1 std"))
figures.append(plotting.plot_moments_3d(egb, orders, moments,
                                        title="U-235 elastic a_l(E)"))

# correlations of all the orders as one block matrix
orders_c, C = mf34.get_full_matrix(mat, 291)
figures.append(plotting.plot_block_matrix(
    linalg.correlation_from_covariance(C), [f"a{l}" for l in orders_c],
    [len(group)] * len(orders_c),
    title="U-235 elastic: correlations of a_0 (sigma), a_1, a_2"))
figures.append(plotting.plot_matrix(
    egb, mf34.get_block_correlations(mat, 291, 1, 2),
    title="correlation a_1 - a_2", xlabel="a_2 E [eV]",
    ylabel="a_1 E [eV]"))

###############################################################################
# MT295: differential cross section and its uncertainty
###############################################################################

# components sigma*a_l and their covariances
orders_s, s = averages.get_legendre_moments(mat, 295)
orders_c, Cs = mf34.get_full_matrix(mat, 295)
C_s = angular.order_blocks_to_array(orders_c, Cs)

# sigma(mu, E) on a cosine grid, its covariance and std
mu = np.linspace(-1.0, 1.0, 41)
sigma_mu, C_mu = angular.angular_xs_from_components(mu, s.T, C_s)
std_mu = angular.angular_std(C_mu)

# check: the integral over the cosine gives the cross section (s_0)
integral = angular.integrate_over_cosine(mu, sigma_mu)
print("integral / sigma - 1, max:", np.max(np.abs(integral / s[0] - 1.0)))

# table: sigma(mu) and its std at the cosines of some groups
selected = [19, 24, 29]
columns = {"mu": mu}
for g in selected:
    columns[f"g{g+1} dsig/dO"] = sigma_mu[:, g]
    columns[f"g{g+1} std"] = std_mu[:, g]
tables.write_table(output("03_u235_angular.txt"), columns,
                   title="U-235 elastic dsigma/dOmega (barn/sr)")

figures.append(plotting.plot_angular_curves(
    mu, sigma_mu, selected, egb, std_mu,
    title="U-235 elastic dsigma/dOmega with 1 std"))
figures.append(plotting.plot_angular_map(
    mu, egb, sigma_mu, log=True, title="U-235 elastic dsigma/dOmega"))
figures.append(plotting.plot_angular_uncertainty_map(
    mu, egb, sigma_mu, std_mu, title="relative std of dsigma/dOmega"))
figures.append(plotting.plot_angular_surface(
    mu, egb, sigma_mu, title="U-235 elastic dsigma/dOmega"))

###############################################################################
# The LANL tape: mu-bar (MT251)
###############################################################################

lanl = tapes.read_material(data("u235_e80_mf34_legord1.errorr"), "errorr")
orders1, mubar = averages.get_legendre_moments(lanl, 251)
std1 = mf34.get_order_std(lanl, 251, 1, absolute=True)
figures.append(plotting.plot_with_relative_uncertainty(
    egb, mubar[0], std1, logy=False, ylabel="mu-bar (lab)",
    title="U-235 elastic mu-bar (MT251)"))

plotting.save_pdf(figures, output("03_errorr_mf34.pdf"))
print("written:", output("03_errorr_mf34.pdf"))
