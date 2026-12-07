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

"""Example 02: ERRORR tapes of cross sections (MF33) and nu-bar (MF31).

- H-1 (ENDF/B-VIII.1, LANL 30 groups, mfcov=33): group cross sections,
  relative and absolute uncertainties, correlations, the covariance of
  all the reactions as one matrix and its eigenvalues.
- U-235 (ENDF/B-VIII.0, mfcov=31): nu-bar and its uncertainties.

Output: tables (.txt) and plots (.pdf) in examples/njoy_outputs/output.
"""

import numpy as np

from endf_userpy.njoy_outputs import tapes, tables, plotting, linalg
from endf_userpy.njoy_outputs.errorr import header, averages, mf33

from common import data, output


###############################################################################
# H-1: MF33
###############################################################################

mat = tapes.read_material(data("h1_e81_lanl30_mf33.errorr"), "errorr")

# header of the tape
print("MAT", header.get_material(mat), " ZA", header.get_ZA(mat))
print("kind of tape", header.get_tape_kind(mat),
      " relative", header.is_relative_cov(mat),
      " groups", header.get_number_of_groups(mat))
egb = header.get_cov_energy_grid(mat)
group = np.arange(1, len(egb))

# reactions and subsections
mts = mf33.get_MF33_MT_reactions_list(mat)
print("MF33 reactions:", mts)
for mt in mts:
    print(f"MT{mt} subsections:", mf33.get_mt_subsections_sub_dict(mat, mt))

# table: cross sections and their relative and absolute uncertainties
columns = {"group": group, "E_low": egb[:-1], "E_high": egb[1:]}
for mt in mts:
    columns[f"sig{mt}"] = averages.get_averaged_cross_section(mat, mt)
    columns[f"rel{mt}[%]"] = mf33.get_std(mat, mt) * 100.0
    columns[f"abs{mt}"] = mf33.get_std(mat, mt, absolute=True)
tables.write_table(output("02_h1_mf33.txt"), columns,
                   title="H-1 group cross sections and uncertainties")

# correlation matrices of each subsection, as text
for mt in mts:
    for (mat1, mt1) in mf33.get_mt_subsections_sub_dict(mat, mt):
        corr = mf33.get_correlations(mat, mt, mt1)
        tables.write_matrix(output(f"02_h1_corr_{mt}_{mt1}.txt"), corr,
                            fmt="{:8.4f}", row_labels=list(group),
                            col_labels=list(group))

# covariance of all the reactions as one matrix
C = mf33.get_covariance_matrix(mat, mts)
w = linalg.eigenvalues(C)
print("eigenvalues of the MF33 matrix: smallest", w[:3], " largest", w[-1])
print("positive semidefinite:", linalg.is_positive_semidefinite(C))

# plots
figures = []
for mt in mts:
    xs = averages.get_averaged_cross_section(mat, mt)
    figures.append(plotting.plot_with_relative_uncertainty(
        egb, xs, mf33.get_std(mat, mt), std_is_relative=True,
        title=f"H-1 MT{mt}"))
figures.append(plotting.plot_uncertainty_summary(
    egb, {f"MT{mt}": mf33.get_std(mat, mt) for mt in mts},
    title="H-1 relative uncertainties", logy=True))
figures.append(plotting.plot_block_matrix(
    linalg.correlation_from_covariance(C), [f"MT{mt}" for mt in mts],
    [len(group)] * len(mts), title="H-1 correlations"))
figures.append(plotting.plot_matrix(
    egb, mf33.get_correlations(mat, 2, 2), title="H-1 MT2 correlations"))
figures.append(plotting.plot_eigenvalues(C, title="H-1 MF33 covariance"))

###############################################################################
# U-235: MF31 (nu-bar)
###############################################################################

nu = tapes.read_material(data("u235_e80_mf31.errorr"), "errorr")
egb_nu = header.get_cov_energy_grid(nu)
columns = {"group": np.arange(1, len(egb_nu)), "E_low": egb_nu[:-1]}
for mt in mf33.get_MF33_MT_reactions_list(nu):
    columns[f"nu{mt}"] = averages.get_nubar(nu, mt)
    columns[f"rel{mt}[%]"] = mf33.get_std(nu, mt) * 100.0
tables.write_table(output("02_u235_nubar.txt"), columns,
                   title="U-235 nu-bar (MT452 total, 455 delayed, 456 prompt)")
figures.append(plotting.plot_with_relative_uncertainty(
    egb_nu, averages.get_nubar(nu, 452), mf33.get_std(nu, 452),
    std_is_relative=True, logy=False, ylabel="nu-bar",
    title="U-235 total nu-bar"))
figures.append(plotting.plot_matrix(
    egb_nu, mf33.get_correlations(nu, 452, 456),
    title="U-235 correlation nu-bar total - prompt",
    xlabel="MT456 E [eV]", ylabel="MT452 E [eV]"))

plotting.save_pdf(figures, output("02_errorr_mf31_mf33.pdf"))
print("written:", output("02_errorr_mf31_mf33.pdf"))
