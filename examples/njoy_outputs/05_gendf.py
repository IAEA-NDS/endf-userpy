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

"""Example 05: GENDF tapes of GROUPR and GAMINR.

- H-1 (ENDF/B-VIII.1, LANL 30 groups, 1/E): cross sections and flux,
  the elastic transfer matrix, its row sums and mean cosines compared
  with MF3, secondary spectra.
- U-233 (test tape): the fission spectrum and the delayed spectra.
- He-4 (test tape): a tape of two temperatures.
- H-1 photo-atomic data of GAMINR.

Output: tables (.txt) and plots (.pdf) in examples/njoy_outputs/output.
"""

import numpy as np

from endf_userpy.njoy_outputs import tapes, tables, plotting
from endf_userpy.njoy_outputs.gendf import header, vectors, matrices
from endf_userpy.njoy_outputs.gendf import spectra, photoatomic

from common import data, output


###############################################################################
# H-1: vectors and the elastic matrix
###############################################################################

mat = tapes.read_material(data("h1_e81_lanl30.gendf"), "gendf")
egb = header.get_neutron_groups(mat)
group = np.arange(1, len(egb))
print("temperature", header.get_temperature(mat),
      " sigma zeros", header.get_sigma_zeros(mat))
print("MF3:", vectors.get_MT_list(mat, 3), " MF6:", matrices.get_MT_list(mat, 6))

# table: flux and cross sections
columns = {"group": group, "E_low": egb[:-1], "E_high": egb[1:],
           "flux": vectors.get_flux(mat)}
for mt in vectors.get_MT_list(mat, 3):
    if mt == 251:
        columns["mubar"] = vectors.get_ratio(mat, 251)
    else:
        columns[f"sig{mt}"] = vectors.get_cross_section(mat, mt)
tables.write_table(output("05_h1_gendf.txt"), columns,
                   title="H-1 GENDF, LANL 30 groups")

# elastic matrix: row sums against MF3 and P1/P0 against mu-bar
P0 = matrices.get_transfer_matrix(mat, 2, il=0)
P1 = matrices.get_transfer_matrix(mat, 2, il=1)
xs = vectors.get_cross_section(mat, 2)
print("row sums / sigma_el - 1, max:",
      np.max(np.abs(matrices.production_cross_section(P0) / xs - 1.0)))
print("P1/P0 - mu-bar, max:",
      np.max(np.abs(matrices.mean_cosine(P0, P1)
                    - vectors.get_ratio(mat, 251))))
tables.write_matrix(output("05_h1_elastic_P0.txt"), P0,
                    row_labels=list(group), col_labels=list(group))

figures = []
figures.append(plotting.plot_group_vector(
    egb, xs, ylabel="cross section [barn]", title="H-1 elastic (GENDF)"))
figures.append(plotting.plot_matrix(
    egb, P0, kind="transfer", title="H-1 elastic P0 matrix",
    xlabel="E' [eV]", ylabel="E [eV]"))
figures.append(plotting.plot_outgoing_spectra(
    P0, egb, [15, 22, 29], egb, title="H-1 elastic secondary spectra"))
figures.append(plotting.plot_group_vector(
    egb, matrices.mean_cosine(P0, P1), logy=False, ylabel="mean cosine",
    title="H-1 elastic mean cosine (P1/P0)"))

###############################################################################
# U-233: fission spectra
###############################################################################

u233 = tapes.read_material(data("u233_mf5_spectra.gendf"), "gendf")
egb233 = header.get_neutron_groups(u233)
chi = spectra.get_chi(u233)
lam, chid = spectra.get_delayed_spectra(u233)
fractions, family = spectra.delayed_family_fractions(chid)
print("U-233 delayed families: lambda", lam, " fractions", fractions)
fig = plotting.plot_group_vector(egb233, chi, per_lethargy=True,
                                 label="prompt chi",
                                 ylabel="spectrum per unit lethargy",
                                 title="U-233 fission spectra")
for k in range(len(lam)):
    plotting.plot_group_vector(egb233, family[k], ax=fig.axes[0],
                               per_lethargy=True, label=f"delayed {k+1}")
figures.append(fig)

###############################################################################
# He-4: two temperatures
###############################################################################

materials = tapes.read_tape(data("he4_two_temperatures.gendf"), "gendf")
temperatures = header.get_temperatures(materials)
print("He-4 temperatures:", temperatures)
fig = None
for t in temperatures:
    m = header.select_temperature(materials, t)
    ax = None if fig is None else fig.axes[0]
    fig = plotting.plot_group_vector(
        header.get_neutron_groups(m), vectors.get_cross_section(m, 1),
        ax=ax, label=f"{t} K", ylabel="total [barn]",
        title="He-4 total cross section")
figures.append(fig)

###############################################################################
# H-1: photo-atomic data of GAMINR
###############################################################################

gam = tapes.read_material(data("h1_gaminr.gam"), "gamendf")
egb_g = header.get_neutron_groups(gam)
columns = {"group": np.arange(1, len(egb_g)), "E_low": egb_g[:-1]}
for mt in photoatomic.get_MT_list(gam, 23):
    name = photoatomic.PHOTOATOMIC_REACTIONS.get(mt, f"MT{mt}")
    columns[name[:12]] = photoatomic.get_cross_section(gam, mt)
tables.write_table(output("05_h1_gaminr.txt"), columns, width=14,
                   title="H-1 photo-atomic group data (GAMINR)")

plotting.save_pdf(figures, output("05_gendf.pdf"))
print("written:", output("05_gendf.pdf"))
