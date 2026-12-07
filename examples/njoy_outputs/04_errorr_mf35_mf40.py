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

"""Example 04: ERRORR tapes of fission spectra (MF35) and of radionuclide
production (MF40).

- U-235 (ENDF/B-VIII.0, mfcov=35): fission spectrum at 2 MeV, its
  uncertainties, correlations and the zero-sum check.
- Zn (IRDFF-II, mfcov=40): the production cross sections of Cu-64 and
  Cu-67 by MT5 and their uncertainties.

Output: tables (.txt) and plots (.pdf) in examples/njoy_outputs/output.
"""

import numpy as np

from endf_userpy.njoy_outputs import tapes, tables, plotting
from endf_userpy.njoy_outputs.errorr import header, averages, mf35, mf40

from common import data, output


###############################################################################
# U-235: MF35
###############################################################################

mat = tapes.read_material(data("u235_e80_mf35.errorr"), "errorr")
egb = header.get_cov_energy_grid(mat)
group = np.arange(1, len(egb))

chi = averages.get_fission_spectrum(mat)
efmean = averages.get_efmean(mat)
print(f"chi at {efmean:.3e} eV, sum {np.sum(chi):.6f}")
print("zero-sum check, max:", np.max(np.abs(mf35.zero_sum_check(mat))))

tables.write_table(
    output("04_u235_chi.txt"),
    {"group": group, "E_low": egb[:-1], "E_high": egb[1:], "chi": chi,
     "rel.std[%]": mf35.get_spectrum_std(mat) * 100.0},
    title=f"U-235 fission spectrum at {efmean:.3e} eV"
)

figures = []
figures.append(plotting.plot_with_relative_uncertainty(
    egb, chi, mf35.get_spectrum_std(mat), std_is_relative=True,
    per_lethargy=True, ylabel="chi per unit lethargy",
    title="U-235 fission spectrum (2 MeV)"))
figures.append(plotting.plot_matrix(
    egb, mf35.get_spectrum_correlations(mat),
    title="U-235 fission spectrum correlations"))

###############################################################################
# Zn: MF40
###############################################################################

zn = tapes.read_material(data("zn_irdff2_mf40.errorr"), "errorr")
egb = header.get_cov_energy_grid(zn)
print("kind of tape:", header.get_tape_kind(zn))

for mt in mf40.get_MF40_MT_list(zn):
    columns = {"group": np.arange(1, len(egb)), "E_low": egb[:-1]}
    fig = None
    for izam in mf40.get_MF40_products(zn, mt):
        name = mf40.get_product_name(izam)
        print(f"MT{mt} product {name}:",
              mf40.get_subsections_dict(zn, mt, izam))
        xs = averages.get_averaged_cross_section(zn, mt, izam)
        std = mf40.get_product_std(zn, mt, izam, absolute=True)
        columns[f"{name} sig"] = xs
        columns[f"{name} std"] = std
        ax = None if fig is None else fig.axes[0]
        fig = plotting.plot_group_vector(
            egb, xs, std, ax=ax, label=name, ylabel="cross section [barn]",
            title=f"Zn MT{mt} productions with 1 std")
    figures.append(fig)
    tables.write_table(output(f"04_zn_mt{mt}.txt"), columns, width=18,
                       title=f"Zn MT{mt} radionuclide productions")

plotting.save_pdf(figures, output("04_errorr_mf35_mf40.pdf"))
print("written:", output("04_errorr_mf35_mf40.pdf"))
