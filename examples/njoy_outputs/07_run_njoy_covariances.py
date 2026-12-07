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

"""Example 07: run NJOY for the covariances of an ENDF file and print
and plot the ERRORR tape (user_cov.py generalized to all the kinds of
covariances).

Usage:
    python 07_run_njoy_covariances.py ENDF_FILE NJOY_EXECUTABLE
        [--mf-cov xs|nubar|out_angle|out_energy|production]
        [--e-struct lanl_30] [--ave-flux thermal] [--temp 0]
        [--legord 1] [--il0 0] [--mt34 2] [--absolute] [--wrk-dir DIR]

The NJOY tapes are kept in the working directory (default
njoy_<material>); the tables and the plots of the covariance tape go to
the same directory (<name>.txt, <name>.pdf).
"""

import argparse
import sys

import numpy as np
from endf_parserpy import EndfParserFactory

from endf_userpy.njoy_outputs import njoy_input, njoy_run, tapes
from endf_userpy.njoy_outputs import tables, plotting, linalg
from endf_userpy.njoy_outputs.errorr import header, averages
from endf_userpy.njoy_outputs.errorr import mf33, mf34, mf35, mf40


###############################################################################
# Input options
###############################################################################

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("endf_file")
parser.add_argument("njoy")
parser.add_argument("--mf-cov", default="xs")
parser.add_argument("--e-struct", default="lanl_30")
parser.add_argument("--ave-flux", default="thermal")
parser.add_argument("--temp", type=float, default=0.0)
parser.add_argument("--legord", type=int, default=1)
parser.add_argument("--il0", type=int, default=0)
parser.add_argument("--mt34", type=int, default=2)
parser.add_argument("--efmean", type=float, default=2.0e6)
parser.add_argument("--absolute", action="store_true")
parser.add_argument("--wrk-dir", default=None)
args = parser.parse_args()

# Read the ENDF file
d_endf = EndfParserFactory.create().parsefile(args.endf_file)
wrk_dir = args.wrk_dir
if wrk_dir is None:
    wrk_dir = f"njoy_{d_endf[1][451]['MAT']}"

# Set the NJOY input options
options = njoy_input.setting_njoy_input_options(
    d_endf, mf_cov=args.mf_cov, e_struct=args.e_struct,
    ave_flux=args.ave_flux, temp=args.temp, legord=args.legord,
    il0=args.il0, mt34=args.mt34, efmean=args.efmean,
    rel_cov=not args.absolute, njoy_path=args.njoy, wrk_dir=wrk_dir
)
print(" NJOY input options:")
for key in options:
    if key != 'EG':
        print(" ", key, ":", options[key])
if options['MFCOV'] == 0:
    print(f"The ENDF file has no data for mf_cov={args.mf_cov}")
    sys.exit()

###############################################################################
# Run NJOY
###############################################################################

results = njoy_run.run_njoy(d_endf, options)
print(" NJOY results:")
for key in results:
    print(" ", key, ":", results[key])
if results['RETURNCODE'] != 0 or 'COV' not in results:
    print("NJOY failed: see", results['LST'])
    sys.exit(1)

###############################################################################
# The covariance tape
###############################################################################

mat = tapes.read_material(results['COV'], "errorr")
egb = header.get_cov_energy_grid(mat)
group = np.arange(1, len(egb))
# LANL NJOY2016 writes IRELCO=0 in MF1: the form of the input is used
irelco = results['IREL']
relative = header.is_relative_cov(mat, irelco)
name = results['COV'].rsplit(".", 1)[0]
figures = []
lines = []

print("MF1/451: MAT", header.get_material(mat), " ZA", header.get_ZA(mat),
      " AWR", header.get_AWR(mat), " T", header.get_cov_temp(mat),
      " NG", header.get_number_of_groups(mat),
      " kind", header.get_tape_kind(mat), " relative", relative)

# MF31 and MF33: cross sections or nu-bar
if 33 in header.get_covariance_files(mat):
    mts = []
    for mt in mf33.get_MF33_MT_reactions_list(mat):
        if not mf33.is_mt_lumped(mat, mt):
            mts.append(mt)
    print("lumped reactions:", mf33.get_lumped_reactions_dict(mat))
    columns = {"group": group, "E_low": egb[:-1]}
    for mt in mts:
        xs = averages.get_averaged_cross_section(mat, mt)
        std = mf33.get_std(mat, mt, absolute=True, irelco=irelco)
        columns[f"sig{mt}"] = xs
        columns[f"std{mt}"] = std
        if np.any(std > 0.0):
            figures.append(plotting.plot_with_relative_uncertainty(
                egb, xs, std, title=f"MT{mt}", logy=mt < 450,
                ylabel="cross section [barn]" if mt < 450 else "nu-bar"))
        for (mat1, mt1) in mf33.get_mt_subsections_sub_dict(mat, mt):
            corr = mf33.get_correlations(mat, mt, mt1)
            if np.any(corr != 0.0):
                figures.append(plotting.plot_matrix(
                    egb, corr, title=f"correlation MT{mt} - MT{mt1}",
                    xlabel=f"MT{mt1} E [eV]", ylabel=f"MT{mt} E [eV]"))
    lines.append(tables.format_table(columns, title="MF3 and std"))
    C = mf33.get_covariance_matrix(mat, mts)
    figures.append(plotting.plot_block_matrix(
        linalg.correlation_from_covariance(C), [f"MT{mt}" for mt in mts],
        [len(group)] * len(mts), title="correlations"))
    figures.append(plotting.plot_eigenvalues(C, title="MF33 covariance"))

# MF34: Legendre moments
for mt in mf34.get_MF34_MT_list(mat):
    orders, moments = averages.get_legendre_moments(mat, mt)
    columns = {"group": group, "E_low": egb[:-1]}
    std = np.zeros(moments.shape)
    for k in range(len(orders)):
        std[k] = mf34.get_order_std(mat, mt, orders[k], absolute=True)
        columns[f"a{orders[k]}"] = moments[k]
        columns[f"std a{orders[k]}"] = std[k]
    lines.append(tables.format_table(columns, title=f"MT{mt} moments"))
    figures.append(plotting.plot_legendre_moments(
        egb, orders, moments, std, title=f"MT{mt}"))
    orders_c, C = mf34.get_full_matrix(mat, mt)
    figures.append(plotting.plot_block_matrix(
        linalg.correlation_from_covariance(C), [f"l={l}" for l in orders_c],
        [len(group)] * len(orders_c), title=f"MT{mt} correlations"))

# MF35: fission spectrum
for mt in mf35.get_MF35_MT_list(mat):
    chi = averages.get_fission_spectrum(mat, mt)
    std = mf35.get_spectrum_std(mat, mt, absolute=True, irelco=irelco)
    lines.append(tables.format_table(
        {"group": group, "E_low": egb[:-1], "chi": chi, "std": std},
        title=f"MF5/MT{mt} at {averages.get_efmean(mat, mt):.3e} eV"))
    figures.append(plotting.plot_with_relative_uncertainty(
        egb, chi, std, per_lethargy=True, ylabel="chi per unit lethargy",
        title="fission spectrum"))
    figures.append(plotting.plot_matrix(
        egb, mf35.get_spectrum_correlations(mat, mt),
        title="fission spectrum correlations"))

# MF40: radionuclide production
for mt in mf40.get_MF40_MT_list(mat):
    for izam in mf40.get_MF40_products(mat, mt):
        product = mf40.get_product_name(izam)
        xs = averages.get_averaged_cross_section(mat, mt, izam)
        std = mf40.get_product_std(mat, mt, izam, absolute=True,
                                   irelco=irelco)
        lines.append(tables.format_table(
            {"group": group, "E_low": egb[:-1], "sigma": xs, "std": std},
            title=f"MT{mt} {product}"))
        figures.append(plotting.plot_with_relative_uncertainty(
            egb, xs, std, title=f"MT{mt} {product}"))

# write the tables and the plots
with open(name + ".txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
plotting.save_pdf(figures, name + ".pdf")
print("written:", name + ".txt", name + ".pdf")
