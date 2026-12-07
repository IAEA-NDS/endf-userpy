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

"""Example 06: PENDF, GENDF and ERRORR of the same material together.

H-1 (ENDF/B-VIII.1, 0 K, LANL 30 groups, 1/E weight in GROUPR and
ERRORR): for each reaction,
- the pointwise cross section with the group average of ERRORR and its
  uncertainty band;
- the group averages computed here from the PENDF, those of GROUPR and
  those of ERRORR, and their ratios with the uncertainty band of ERRORR;
- a table of the three averages and the uncertainty.

Output: tables (.txt) and plots (.pdf) in examples/njoy_outputs/output.
"""

import numpy as np

from endf_userpy.njoy_outputs import tapes, tables, plotting
from endf_userpy.njoy_outputs.pendf import pointwise
from endf_userpy.njoy_outputs.gendf import vectors
from endf_userpy.njoy_outputs.errorr import header, averages, mf33

from common import data, output


# the three tapes of H-1
pendf = tapes.read_material(data("h1_e81.pendf"), "pendf")
gendf = tapes.read_material(data("h1_e81_lanl30.gendf"), "gendf")
cov = tapes.read_material(data("h1_e81_lanl30_mf33.errorr"), "errorr")

# the groups of ERRORR (the same as those of GROUPR here)
egb = header.get_cov_energy_grid(cov)
group = np.arange(1, len(egb))

figures = []
for mt in mf33.get_MF33_MT_reactions_list(cov):

    # pointwise cross section and the group average computed here
    energies, xs = pointwise.get_pointwise_xs(pendf, mt)
    own, flux = pointwise.group_average(energies, xs, egb, "1/e")

    # group averages of GROUPR and ERRORR, and the uncertainty
    sig_gendf = vectors.get_cross_section(gendf, mt)
    sig_errorr = averages.get_averaged_cross_section(cov, mt)
    rel_std = mf33.get_std(cov, mt)
    abs_std = mf33.get_std(cov, mt, absolute=True)

    # largest differences of the averages
    nonzero = sig_errorr != 0.0
    d_gendf = np.max(np.abs(sig_gendf[nonzero] / sig_errorr[nonzero] - 1))
    d_own = np.max(np.abs(own[nonzero] / sig_errorr[nonzero] - 1))
    print(f"MT{mt}: GENDF/ERRORR-1 {d_gendf:.1e}, PENDF/ERRORR-1 {d_own:.1e}")

    # table
    tables.write_table(
        output(f"06_h1_mt{mt}.txt"),
        {"group": group, "E_low": egb[:-1], "E_high": egb[1:],
         "PENDF avg": own, "GENDF": sig_gendf, "ERRORR": sig_errorr,
         "rel.std[%]": rel_std * 100.0},
        title=f"H-1 MT{mt}: group averages and uncertainty"
    )

    # plots
    figures.append(plotting.plot_pointwise_and_groups(
        energies, xs, egb, sig_errorr, abs_std,
        labels=("PENDF", "ERRORR average +- 1 std"),
        title=f"H-1 MT{mt}"))
    figures.append(plotting.plot_comparison(
        egb, [sig_errorr, sig_gendf, own],
        ["ERRORR", "GENDF", "PENDF average"], std_reference=rel_std,
        pointwise=(energies, xs, "PENDF"),
        title=f"H-1 MT{mt}: group averages"))

plotting.save_pdf(figures, output("06_combined.pdf"))
print("written:", output("06_combined.pdf"))
