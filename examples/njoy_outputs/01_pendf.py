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

"""Example 01: PENDF tapes.

- H-1 (ENDF/B-VIII.1, 0 K): the pointwise cross sections, a table of
  values at chosen energies, group averages computed from them with two
  weight functions (LANL 30 groups), plots.
- Zn-64 (UNRESR and PURR): the Bondarenko table, the self-shielding
  factors and the probability tables of the unresolved range.

Output: tables (.txt) and plots (.pdf) in examples/njoy_outputs/output.
"""

import numpy as np

from endf_userpy.njoy_outputs import tapes, tables, plotting
from endf_userpy.njoy_outputs.pendf import pointwise, urr
from endf_userpy.njoy_outputs.gendf import header as gendf_header

from common import data, output


###############################################################################
# H-1: pointwise cross sections
###############################################################################

# read the PENDF tape (one material: one temperature)
pendf = tapes.read_material(data("h1_e81.pendf"), "pendf")
print("temperature (K):", pointwise.get_temperature(pendf))
print("reactions:", pointwise.list_reactions(pendf))

# cross sections at some energies (lin-lin interpolation)
points = np.array([1.0e-5, 0.0253, 1.0, 1.0e3, 1.0e6, 1.4e7, 2.0e7])
columns = {"E [eV]": points}
for mt in pointwise.list_reactions(pendf):
    energies, xs = pointwise.get_pointwise_xs(pendf, mt)
    columns[f"MT{mt} [b]"] = pointwise.interpolate_xs(energies, xs, points)
tables.write_table(output("01_h1_points.txt"), columns,
                   title="H-1, ENDF/B-VIII.1, 0 K: cross sections")
print(tables.format_table(columns))

# reaction data
for mt in pointwise.list_reactions(pendf):
    print(f"MT{mt}:", pointwise.get_reaction_data(pendf, mt))

###############################################################################
# H-1: group averages from the pointwise data
###############################################################################

# group bounds: those of the GENDF tape of the same material
gendf = tapes.read_material(data("h1_e81_lanl30.gendf"), "gendf")
egb = gendf_header.get_neutron_groups(gendf)

# capture averaged with a 1/E weight and with a constant weight
energies, xs = pointwise.get_pointwise_xs(pendf, 102)
sigma_1e, flux_1e = pointwise.group_average(energies, xs, egb, "1/e")
sigma_c, flux_c = pointwise.group_average(energies, xs, egb, "const")

# table of the averages
group = np.arange(1, len(egb))
tables.write_table(
    output("01_h1_capture_groups.txt"),
    {"group": group, "E_low": egb[:-1], "E_high": egb[1:],
     "sigma(1/E)": sigma_1e, "sigma(const)": sigma_c},
    title="H-1 (n,g) group averages, LANL 30 groups"
)

# plots: the pointwise cross section with its two group averages
figures = []
fig = plotting.plot_pointwise_and_groups(
    energies, xs, egb, sigma_1e, labels=("pointwise", "1/E weight"),
    title="H-1 (n,g): pointwise and group averages"
)
plotting.plot_group_vector(egb, sigma_c, ax=fig.axes[0],
                           label="constant weight", color="C2")
figures.append(fig)

# all the reactions on one plot
fig = None
for mt in pointwise.list_reactions(pendf):
    energies, xs = pointwise.get_pointwise_xs(pendf, mt)
    ax = None if fig is None else fig.axes[0]
    fig = plotting.plot_pointwise(energies, xs, ax=ax, label=f"MT{mt}",
                                  title="H-1 pointwise cross sections")
figures.append(fig)

###############################################################################
# Zn-64: unresolved resonance range
###############################################################################

zn = tapes.read_material(data("zn64_urr.pendf"), "pendf")

# Bondarenko table of MF2/MT152
table = urr.get_bondarenko_table(zn)
print("Zn-64 URR: LSSF =", table['LSSF'], " sigma0 =", table['SIGZ'])
factors = urr.self_shielding_factors(table, "capture")
columns = {"E [eV]": table['E']}
for j in range(len(table['SIGZ'])):
    columns[f"f(sig0={table['SIGZ'][j]:.0e})"] = factors[:, j]
tables.write_table(output("01_zn64_capture_factors.txt"), columns,
                   title="Zn-64 capture self-shielding factors")

# probability tables of MF2/MT153 and the Bondarenko values from them
pt = urr.get_probability_tables(zn)
check = urr.bondarenko_from_probability_tables(pt, "total", table['SIGZ'],
                                               table)
difference = np.max(np.abs(check / table['total'] - 1.0))
print(f"Bondarenko from the probability tables: max. difference "
      f"{difference:.2e}")

figures.append(plotting.plot_self_shielding(table, "capture",
                                            title="Zn-64 capture"))
figures.append(plotting.plot_probability_table(pt, 5))

# all the figures in one PDF
plotting.save_pdf(figures, output("01_pendf.pdf"))
print("written:", output("01_pendf.pdf"))
