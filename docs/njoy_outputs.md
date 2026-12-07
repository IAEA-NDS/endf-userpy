# endf_userpy.njoy_outputs — user manual

Access to the NJOY output tapes from Python: pointwise cross sections
(PENDF), group cross sections and transfer matrices (GENDF of GROUPR and
GAMINR) and covariances (ERRORR). The tapes are read and written with
the flavors `pendf`, `errorr`, `gendf` and `gamendf` of endf-parserpy;
the routines of this subpackage turn the dictionaries of the parser into
numpy arrays (vectors over the groups, full matrices) and give tables
and plots of them.

Author: Daniel Lopez Aldama, Consultant – IAEA/NDS.

Requirements: numpy and scipy (as endf-userpy), endf-parserpy with the
errorr recipes of the NJOY2016-IAEA/NDS tapes and the gendf and gamendf
recipes (a recent version); matplotlib only for the plots.

Conventions used in all the modules:

- A **tape** is read as a list of **materials**; a material is the list
  of its **sections** (dictionaries of endf-parserpy) in the order of
  the tape. A PENDF or GENDF tape with several temperatures has one
  material per temperature.
- Groups are numbered from 1 on the tapes (as in NJOY) and from 0 in the
  numpy arrays returned: element `g` of a vector is group `g+1`.
- The group bounds are ascending (NJOY order): `egb[g]` and `egb[g+1]`
  are the bounds of element `g`.
- A section is chosen by MF, MT and, when the MT repeats (products of a
  radionuclide production tape, nuclide productions of GROUPR), by the
  product IZAM.

## Contents

1. [Tapes and sections: `tapes`](#1-tapes-and-sections-tapes)
2. [Group structures: `groups`](#2-group-structures-groups)
3. [Covariance matrices: `linalg`](#3-covariance-matrices-linalg)
4. [Tables: `tables`](#4-tables-tables)
5. [PENDF: `pendf.pointwise` and `pendf.urr`](#5-pendf-pendfpointwise-and-pendfurr)
6. [ERRORR covariance tapes: `errorr`](#6-errorr-covariance-tapes-errorr)
7. [GENDF tapes of GROUPR and GAMINR: `gendf`](#7-gendf-tapes-of-groupr-and-gaminr-gendf)
8. [Angular distributions and their covariances: `angular`](#8-angular-distributions-and-their-covariances-angular)
9. [Plots: `plotting`](#9-plots-plotting)
10. [Running NJOY: `njoy_input`, `njoy_run`](#10-running-njoy-njoy_input-njoy_run)
11. [Examples](#11-examples)
12. [Tests](#12-tests)

## 1. Tapes and sections: `tapes`

| Function | Returns |
|---|---|
| `read_tape(path, flavor)` | list of materials (each a list of sections) |
| `read_material(path, flavor, index=0)` | one material |
| `write_tape(materials, path, flavor, overwrite=False)` | writes a tape |
| `create_parser(flavor, select="fastest")` | the endf-parserpy parser |
| `get_section(mat, mf, mt, product=None)` | one section (dictionary) |
| `get_sections(mat, mf, mt)` | all the sections MF/MT |
| `list_mf(mat)`, `list_mt(mat, mf)` | MF and MT numbers |
| `list_products(mat, mf, mt)` | products (IZAM) of the sections MF/MT |
| `has_section(mat, mf, mt)` | True or False |
| `get_material_number(mat)` | MAT |

`flavor` is `"pendf"`, `"errorr"`, `"gendf"` or `"gamendf"`. `select`
chooses the parser of endf-parserpy: `"fastest"` (C++ if available),
`"python"` or `"cpp"`.

Example: the reactions of a covariance tape and of a GENDF tape at two
temperatures.

```python
from endf_userpy.njoy_outputs import tapes

mat = tapes.read_material("h1_e81_lanl30_mf33.errorr", "errorr")
print(tapes.list_mf(mat))          # [1, 3, 33]
print(tapes.list_mt(mat, 33))      # [1, 2, 102]
section = tapes.get_section(mat, 33, 102)
print(section["NK"])               # number of subsections

materials = tapes.read_tape("he4_two_temperatures.gendf", "gendf")
for mat in materials:
    print(tapes.get_section(mat, 1, 451)["TEMPIN"])
```

A section with several products must be chosen by its product:

```python
mat = tapes.read_material("zn_irdff2_mf40.errorr", "errorr")
print(tapes.list_products(mat, 40, 5))      # [290640.0, 290670.0]
cu64 = tapes.get_section(mat, 40, 5, product=290640.0)
```

A material can be changed and written back:

```python
mat = tapes.read_material("h1_e81_lanl30_mf33.errorr", "errorr")
section = tapes.get_section(mat, 3, 1)
section["SIG"][1] = 1.0
tapes.write_tape([mat], "changed.errorr", "errorr", overwrite=True)
```

## 2. Group structures: `groups`

| Function | Returns |
|---|---|
| `dict_to_array(values, size=None)` | numpy array from a parser dictionary `{1: v1, 2: v2, ...}` |
| `to_array(values)` | numpy array from a parser list or dictionary |
| `group_widths(egb)` | energy width of each group |
| `group_lethargy_widths(egb)` | ln(E_high/E_low) of each group |
| `group_midpoints(egb, log=True)` | geometric (or arithmetic) midpoints |
| `find_group(egb, energy)` | index of the group of an energy (-1 outside) |
| `per_unit_lethargy(values, egb)`, `per_unit_energy(values, egb)` | group values divided by the width |
| `count_initial_zeros(C)` | initial zero elements (1D) or rows and columns (2D) |
| `collapse(values, weights, egb_fine, egb_coarse)` | weighted collapse to a coarser structure |

```python
import numpy as np
from endf_userpy.njoy_outputs import groups

egb = np.array([1.0e-5, 0.1, 1.0e3, 2.0e7])
print(groups.group_lethargy_widths(egb))
print(groups.find_group(egb, 14.0e6))      # 2
```

## 3. Covariance matrices: `linalg`

| Function | Returns |
|---|---|
| `std_from_variance(var)` | standard deviations (sqrt of the absolute value) |
| `correlation_matrix(COV, STD, STD1)` | correlations of a block with the std of its rows and columns |
| `correlation_from_covariance(COV)` | correlations of a square covariance matrix |
| `relative_to_absolute(COV, x, x1)`, `absolute_to_relative(COV, x, x1)` | change of form with the mean values of rows and columns |
| `block_matrix(blocks, keys, sizes)` | symmetric matrix from blocks `{(a, b): matrix}` |
| `eigenvalues(C)`, `is_positive_semidefinite(C)` | eigenvalues of the symmetric part, check |
| `nonzero_submatrix(C)` | the rows and columns with a non-zero variance |
| `nearest_spd_matrix(C)` | nearest symmetric positive definite matrix (Higham, 1988) |
| `sandwich(S, COV, S1=None)` | `S COV S1^T`, uncertainty of linear responses |
| `split_block_matrix(M, keys, sizes)` | blocks `{(a, b): matrix}` of a block matrix |
| `regularize_correlations(C, eps=1e-3, clip=False)` | `(C', report)`: R' = (R + delta I)/(1 + delta) on the whole matrix given |
| `add_to_diagonal(C, fraction)` | variances increased by a fraction of themselves |

Regularization. ERRORR of NJOY2016-IAEA/NDS (ireg=1) regularizes only
the matrix of each reaction with itself (MF34 with legord>1: the joint
matrix of the orders l >= 1); the joint matrix of several reactions can
then remain not positive semi-definite. `regularize_correlations`
applies the same method to the whole matrix given (several reactions
with their cross blocks, all the Legendre orders): negative variances in
absolute value, the variances kept and all the correlations divided by
1 + delta. It is never applied automatically. Its report gives the
number of correlations with |r| > 1 and the largest |r|: such values
(cross blocks not consistent with the variances) make delta large and
the regularization meaningless; `clip=True` sets them to +-1 first. Check
the report before using the result.

```python
ng = header.get_number_of_groups(mat)
C = mf33.get_covariance_matrix(mat, [2, 18, 102])
C_reg, report = linalg.regularize_correlations(C)
print(report)    # delta, correlations above 1, eigenvalues
blocks = linalg.split_block_matrix(C_reg, [2, 18, 102], [ng] * 3)
```

Example: the relative uncertainty of a one-group response from a
relative covariance matrix and relative sensitivities.

```python
import numpy as np
from endf_userpy.njoy_outputs import linalg

S = np.array([0.2, 0.5, 0.3])
var = linalg.sandwich(S, COV)[0, 0]
print(np.sqrt(var))
```

## 4. Tables: `tables`

| Function | Does |
|---|---|
| `print_vector(v, nline=10, fmt="{:12.5e}")` | prints a vector |
| `print_matrix(a, nline=10, fmt="{:12.5e}")` | prints a matrix |
| `format_table(columns, fmt, width, title)` | text of a table `{name: values}` |
| `write_table(path, columns, ...)` | writes it as plain text |
| `write_csv(path, columns, fmt)` | writes it as CSV |
| `write_matrix(path, a, fmt, row_labels, col_labels)` | writes a matrix |

```python
from endf_userpy.njoy_outputs import tables

tables.write_table("u235_mf3.txt", {"group": g, "E_low": egb[:-1],
                                    "E_high": egb[1:], "sigma": xs})
```

## 5. PENDF: `pendf.pointwise` and `pendf.urr`

The cross sections of a PENDF tape are linearized by RECONR (lin-lin
interpolation between the points).

`pendf.pointwise`

| Function | Returns |
|---|---|
| `get_temperature(mat)`, `get_temperatures(materials)` | temperature(s) in K |
| `select_temperature(materials, temp, tol=0.1)` | the material at a temperature |
| `list_reactions(mat, mf=3)` | MT numbers of the cross sections |
| `get_pointwise_xs(mat, mt, mf=3)` | `(energies, xs)` numpy arrays (eV, barn) |
| `get_reaction_data(mat, mt)` | `{'QM', 'QI', 'LR', 'THRESHOLD'}` |
| `interpolate_xs(energies, xs, points)` | cross section at given energies (0 outside) |
| `union_grid(*grids)` | union of energy grids |
| `group_average(energies, xs, egb, weight="1/e")` | `(sigma_g, flux_g)` group averages and fluxes |
| `sum_reactions(mat, mts)` | `(grid, sum)` of several reactions |

`group_average` integrates on the union grid of the cross section, the
group bounds and the weight, where the cross section is linear: exact
for `weight="1/e"` (analytic), `"const"` and a tabulated weight
`(energies, values)` (Simpson rule, exact for the product of two linear
functions); a Python function `w(E)` is integrated with the Simpson rule
on `nsub` subpanels of each panel. With the 0 K PENDF of H-1 and the
LANL 30 groups, the averages with `"1/e"` agree with GROUPR (iwt=3)
within 1e-6.

```python
from endf_userpy.njoy_outputs import tapes, groups
from endf_userpy.njoy_outputs.pendf import pointwise

pendf = tapes.read_tape("u235.pendf", "pendf")
mat = pointwise.select_temperature(pendf, 293.6)
energies, xs = pointwise.get_pointwise_xs(mat, 18)
print(pointwise.interpolate_xs(energies, xs, 0.0253))

# group averages with a Maxwellian + 1/E weight given as a function
egb = groups.dict_to_array(tapes.get_section(gendf_mat, 1, 451)["EGN"])
sigma_g, flux_g = pointwise.group_average(energies, xs, egb,
                                          weight=my_weight, nsub=8)
```

`pendf.urr`: unresolved resonance range (UNRESR, PURR)

| Function | Returns |
|---|---|
| `has_bondarenko_table(mat)`, `get_bondarenko_table(mat)` | MF2/MT152: `{'TEMP', 'LSSF', 'SIGZ', 'E', 'total', 'elastic', 'fission', 'capture', 'transport'}`, arrays `[NUNR, NSIGZ]` |
| `self_shielding_factors(table, reaction)` | `sigma(E, sigz) / sigma(E, infinite)` |
| `has_probability_tables(mat)`, `get_probability_tables(mat)` | MF2/MT153: `{'TEMP', 'LSSF', 'IINEL', 'IABSO', 'E', 'probability', 'total', 'elastic', 'fission', 'capture', 'heating'}`, arrays `[NUNR, NBIN]` |
| `bondarenko_from_probability_tables(tables, reaction, sigz, bondarenko=None)` | Bondarenko cross sections from the tables (narrow resonance flux) |

With LSSF=1 the probability tables are factors; the cross sections of
the bins are then obtained with the infinite dilution values of MT152
(argument `bondarenko`).

```python
from endf_userpy.njoy_outputs.pendf import urr

table = urr.get_bondarenko_table(mat)
f = urr.self_shielding_factors(table, "capture")
pt = urr.get_probability_tables(mat)
check = urr.bondarenko_from_probability_tables(pt, "capture",
                                               table["SIGZ"], table)
```

## 6. ERRORR covariance tapes: `errorr`

Kinds of tapes (ITAPE of MF1/MT451, `header.get_tape_kind`):

| ITAPE | mfcov | Mean values | Covariances |
|---|---|---|---|
| -11 | 31 | MF3/MT452, 455, 456 (nu-bar) | MF33/MT452, 455, 456 |
| -11 | 33 | MF3 cross sections (with MF32 in MF33) | MF33 |
| -11 | 34 | MF3/MT251, 254 (mu-bar), MT291-296 (moments) | MF34 |
| -12 | 35 | MF5/MT18 (spectrum, at EFMEAN) | MF35/MT18 |
| -14 | 40 | MF3, one section per product | MF40, one section per product |

All the matrices are full numpy arrays `[NG, NG]` (rows: groups of the
section; columns: groups of the second reaction), in the form of the
tape (relative or absolute) unless `absolute=True` is asked.

`errorr.header` (MF1/MT451)

| Function | Returns |
|---|---|
| `get_material`, `get_ZA`, `get_AWR`, `get_cov_fmt` | MAT, ZA, AWR, IVER |
| `get_cov_temp(mat)` | temperature (K) |
| `get_number_of_groups(mat)`, `get_cov_energy_grid(mat)` | NG, group bounds |
| `is_relative_cov(mat, irelco=None)` | form of the covariances |
| `get_tape_kind(mat)`, `get_covariance_files(mat)` | ITAPE, MF31-40 present |

LANL NJOY2016 writes IRELCO=0 in MF1 also for relative covariances:
give the irelco of the ERRORR input (`irelco=1`) to the routines that
use it. MF34 has its own IRELCO, in the HEAD record of each section.

`errorr.averages` (MF3, MF5)

| Function | Returns |
|---|---|
| `get_MF3_MT_reactions_list(mat)` | MT numbers of MF3 |
| `get_averaged_cross_section(mat, mt, product=None)` | group cross section, nu-bar or mu-bar |
| `get_MF3_products(mat, mt)`, `get_product_data(mat, mt, product)` | products (IZAM), `{'IZAM', 'IZAP', 'LFS'}` |
| `get_legendre_moments(mat, mt)` | `(orders, array [n_orders, NG])` of MT251/254 or MT291-299 |
| `get_nubar(mat, mt=452)` | group nu-bar |
| `get_fission_spectrum(mat)`, `get_efmean(mat)` | chi, incident energy |

`errorr.mf33` (mfcov 31 and 33). The routines of `user_cov.py`; a
subsection is given by its index or by `(MAT1, MT1)`, MAT1 = 0 for the
same material.

| Function | Returns |
|---|---|
| `get_MF33_MT_reactions_list(mat)` | MT numbers |
| `get_MTL_lumped_reaction`, `is_mt_lumped`, `get_lumped_reactions_dict` | lumped reactions |
| `get_NK_subsections_number`, `get_mt_subsections_sub_dict` | subsections `{(MAT1, MT1): index}` |
| `get_subsection_alias(mat, mt, isub)` | the subsection dictionary |
| `get_subsection_cov(mat, mt, isub)` | covariance matrix |
| `get_subsection_var(mat, mt)`, `get_std(mat, mt, absolute=False)` | variances, std |
| `get_correlations(mat, mt, mt1, mat_1=None)` | correlation matrix |
| `get_subsection_correlations(mat, mt, mt1)`, `(mat, mat_1, mt, mt1)` | the same (singledispatch, as in `user_cov.py`) |
| `get_absolute_cov(mat, mt, mt1)` | absolute covariance (barn^2) |
| `get_covariance_matrix(mat, mts, absolute=False)` | block matrix of several reactions |

```python
import numpy as np
from endf_userpy.njoy_outputs import tapes, linalg
from endf_userpy.njoy_outputs.errorr import header, averages, mf33

mat = tapes.read_material("u235_lanl30_mf33.errorr", "errorr")
egb = header.get_cov_energy_grid(mat)
xs = averages.get_averaged_cross_section(mat, 18)
rel_std = mf33.get_std(mat, 18)                 # relative
corr = mf33.get_correlations(mat, 18, 102)      # fission - capture

# covariance of fission and capture as one matrix, and its eigenvalues
C = mf33.get_covariance_matrix(mat, [18, 102])
print(linalg.eigenvalues(C)[:3])
```

`errorr.mf34` (mfcov 34). The blocks are given by their Legendre orders
`(L, L1)`; a block `(L1, L)` is the transpose of `(L, L1)`.

| Function | Returns |
|---|---|
| `get_MF34_MT_list(mat)` | MT251, 254, 291-299 |
| `is_relative_mf34(mat, mt)`, `get_highest_order(mat, mt)` | IRELCO and NL of the section |
| `get_orders_list(mat, mt)`, `get_legendre_orders(mat, mt)`, `has_block` | blocks and orders |
| `get_block_cov(mat, mt, L, L1)` | covariance between orders L and L1 |
| `get_order_var`, `get_order_std(mat, mt, L, absolute=False)` | variances, std of order L |
| `get_block_correlations(mat, mt, L, L1, var0=None)` | correlations (var0: variances of a_0 if the tape has no block (0,0)) |
| `get_full_matrix(mat, mt)` | `(orders, block matrix of all the orders)` |
| `get_absolute_block_cov(mat, mt, L, L1)` | absolute covariance with the moments of MF3 |

```python
from endf_userpy.njoy_outputs.errorr import averages, mf34

mat = tapes.read_material("u235_e80_mf34_legord2_il0_2.errorr", "errorr")
orders, a = averages.get_legendre_moments(mat, 291)   # a_0, a_1, a_2
print(mf34.get_orders_list(mat, 291))   # [(0,0), (0,1), (0,2), (1,1), ...]
corr_12 = mf34.get_block_correlations(mat, 291, 1, 2)
orders, C = mf34.get_full_matrix(mat, 295)            # sigma*a_l, l=0..2
```

`errorr.mf35` (mfcov 35)

| Function | Returns |
|---|---|
| `get_spectrum_cov(mat, mt=18, absolute=False)` | covariance of the spectrum |
| `get_spectrum_std`, `get_spectrum_correlations` | std, correlations |
| `zero_sum_check(mat)` | row sums of the absolute matrix / largest element (about 0) |

`errorr.mf40` (mfcov 40). A product is given by its IZAM; a subsection by
`(MT1, IZAM1)`.

| Function | Returns |
|---|---|
| `get_MF40_MT_list(mat)`, `get_MF40_products(mat, mt)` | MTs, products |
| `get_product_name(izam)` | e.g. "ZA=29064 LFS=0" |
| `get_subsections_dict(mat, mt, product)` | `{(MAT1, MT1, IZAM1): index}` |
| `get_product_cov(mat, mt, product, mt1, izam1=None)` | covariance between two productions |
| `get_product_var`, `get_product_std(mat, mt, product, absolute=False)` | variances, std |
| `get_product_correlations(mat, mt, product, mt1, izam1=None)` | correlations |

```python
from endf_userpy.njoy_outputs.errorr import averages, mf40

mat = tapes.read_material("zn_irdff2_mf40.errorr", "errorr")
for izam in mf40.get_MF40_products(mat, 5):
    xs = averages.get_averaged_cross_section(mat, 5, product=izam)
    std = mf40.get_product_std(mat, 5, izam)
    print(mf40.get_product_name(izam), xs[-1], std[-1])
```

`errorr.subsections`: `subsection_to_matrix(subsection)` (full matrix of
the rows of a subsection) and `matrix_to_subsection_rows(cov)` (the rows
of a subsection from a matrix, to change a tape and write it back).

## 7. GENDF tapes of GROUPR and GAMINR: `gendf`

GROUPR tapes are read with the flavor `gendf`, GAMINR tapes with
`gamendf`. A tape of several temperatures has one material per
temperature. Arrays are indexed by group `g` (from 0), sigma zero `iz`
(from 0, `iz=0` usually the infinite dilution) and Legendre order `il`
(from 0). The groups that GROUPR does not write (below the threshold,
zero values) are zero.

`gendf.header` (MF1/MT451)

| Function | Returns |
|---|---|
| `get_temperature(mat)`, `get_temperatures(materials)`, `select_temperature(materials, temp)` | temperatures, material at a temperature |
| `get_sigma_zeros(mat)` | sigma zero values |
| `get_neutron_groups(mat)`, `get_number_of_groups(mat)` | first group structure (neutrons; photons for GAMINR) |
| `get_photon_groups(mat)`, `get_number_of_photon_groups(mat)` | photon groups of GROUPR (MF16) |
| `secondary_groups(mat, mf)` | secondary groups of a matrix of file MF |

`gendf.vectors` (MF3, MF12, MF13)

| Function | Returns |
|---|---|
| `get_MT_list(mat, mf=3)`, `get_products(mat, mt)` | MTs, products (nuclide productions) |
| `get_vector(mat, mt, mf=3, product=None)` | `{'FLUX', 'SIGMA', 'RATIO'}` arrays `[NGI, NZ, NL]` and the header values |
| `get_cross_section(mat, mt, mf=3, iz=0, il=0, product=None)` | group cross section |
| `get_self_shielded(mat, mt)` | `[NGI, NZ]` cross sections for all the sigma zeros |
| `get_flux(mat, mt=1, iz=0, il=0)` | group flux |
| `get_ratio(mat, mt)` | mu-bar (251), xi (252), gamma (253), nu-bar (452, 455, 456) |
| `get_thresholds(mat, mf=3)` | first group with a cross section, per MT |
| `reaction_rate(xs, flux)` | sum of sigma times flux |
| `check_sum(mat, mt_total, mts)` | relative difference of a total and the sum of its parts |

For MF12 and MF13 the production records of GROUPR (low incident
energies) are included in `SIGMA` and `FLUX`.

`gendf.matrices` (MF6, MF16, MF21-26)

| Function | Returns |
|---|---|
| `get_MT_list(mat, mf=6)`, `number_of_secondary_groups(mat, mf)` | MTs, secondary groups |
| `get_transfer_matrix(mat, mt, mf=6, iz=0, il=0, product=None)` | full matrix `[NGI, NG2]` (barn), with the constant-spectrum rows (production times spectrum) |
| `get_all_orders(mat, mt, mf=6, iz=0)` | `[NL, NGI, NG2]` |
| `get_matrix_flux(mat, mt, mf=6)`, `get_legendre_order(mat, mt, mf=6)` | flux of the incident groups, highest order |
| `production_cross_section(M)` | sum of each row of the P0 matrix |
| `mean_cosine(M0, M1)` | P1/P0 of each incident group |
| `outgoing_spectrum(M, weights)`, `outgoing_spectrum_of_group(M, g)` | normalized secondary spectrum |
| `mean_secondary_energy(M, egb2)` | mean energy of the secondary particles |

`gendf.spectra` (MF5): `get_chi(mat)`, `get_delayed_spectra(mat)` →
`(lambda, chid)`, `delayed_family_fractions(chid)` → `(fractions,
spectra)` (GROUPR writes each delayed spectrum times the probability of
its family), `chi_from_matrix(mat, weights)` (chi from MF6/MT18).

`gendf.photoatomic` (GAMINR): `get_MT_list(mat, mf=23)`,
`get_cross_section(mat, mt)` (MF23; MT525 heating in eV·b),
`get_flux(mat)`, `get_transfer_matrix(mat, mt, il=0)` (MF26),
`get_legendre_order(mat, mt)`.

Example: elastic scattering of H-1 at infinite dilution.

```python
from endf_userpy.njoy_outputs import tapes
from endf_userpy.njoy_outputs.gendf import header, vectors, matrices

mat = tapes.read_material("h1_e81_lanl30.gendf", "gendf")
egb = header.get_neutron_groups(mat)
xs = vectors.get_cross_section(mat, 2)
P0 = matrices.get_transfer_matrix(mat, 2, il=0)
P1 = matrices.get_transfer_matrix(mat, 2, il=1)
print(matrices.production_cross_section(P0) / xs)            # 1
print(matrices.mean_cosine(P0, P1) - vectors.get_ratio(mat, 251))  # 0
```

Example: prompt fission spectrum for a flux, and the delayed spectra.

```python
from endf_userpy.njoy_outputs.gendf import spectra

flux = vectors.get_flux(mat)
chi = spectra.chi_from_matrix(mat, flux)
lam, chid = spectra.get_delayed_spectra(mat)
fractions, family_spectra = spectra.delayed_family_fractions(chid)
```

## 8. Angular distributions and their covariances: `angular`

With the moments a_l(E) (a_0 = 1) and the cross section sigma(E):
f(mu, E) = sum_l (2l+1)/2 P_l(mu) a_l(E) and
sigma(mu, E) = sigma(E) f(mu, E) / (2 pi) in barn/sr. Arrays: cosines
k, energy groups i, orders l.

| Function | Returns |
|---|---|
| `legendre_polynomials(mu, nmax)`, `angular_coefficients(mu, nmax)` | P_l(mu), (2l+1)/2 P_l(mu) |
| `moments_with_a0(orders, moments)` | `[NG, nmax+1]` with a_0 = 1, from `averages.get_legendre_moments` |
| `angular_distribution(mu, a)`, `differential_cross_section(mu, sigma, a)` | f(mu, E), sigma(mu, E) `[K, NG]` |
| `angular_xs_and_covariance(mu, sigma, a, C_sigma, C_a, C_sa=None)` | sigma(mu, E) and its covariance `[K, NG, K, NG]` from sigma, a_l and their covariances (first order) |
| `angular_xs_from_components(mu, s, C_s=None)` | the same from the components s_l = sigma a_l (MT295, MT296; exact, linear) |
| `order_blocks_to_array(orders, matrix)` | `[NG, NG, nmax+1, nmax+1]` from `mf34.get_full_matrix` |
| `angular_std(C_mu)` | std of sigma(mu, E) `[K, NG]` |
| `integrate_over_cosine(mu, values)` | 2 pi times the integral over mu (check: sigma) |

The two ways agree for the il0=2 tape of U-235 (ENDF/B-VIII.0, LANL 30
groups, legord=2): sigma(mu, E) within 1e-8 and its std within 2e-5 in
the median (0.5% at most, from the different weights of the group
collapse in ERRORR). A series cut at a low order can give negative
values at some angles (e.g. U-235 elastic above 1 MeV with legord=2).

```python
import numpy as np
from endf_userpy.njoy_outputs import tapes, angular
from endf_userpy.njoy_outputs.errorr import averages, mf34

mat = tapes.read_material("u235_e80_mf34_legord2_il0_2.errorr", "errorr")
orders, s = averages.get_legendre_moments(mat, 295)    # sigma*a_l
orders, M = mf34.get_full_matrix(mat, 295)
C_s = angular.order_blocks_to_array(orders, M)
mu = np.linspace(-1.0, 1.0, 41)
sigma_mu, C_mu = angular.angular_xs_from_components(mu, s.T, C_s)
std_mu = angular.angular_std(C_mu)
```

## 9. Plots: `plotting`

matplotlib is imported only when a plot is made. Every function returns
the Figure; the 2D functions take `ax=` to draw on existing axes, so
that several data can be combined in one plot.

| Function | Plot |
|---|---|
| `plot_group_vector(egb, values, std=None, per_lethargy=False, ...)` | multigroup vector as steps, band +-std |
| `plot_pointwise(energies, xs, ...)` | pointwise cross section |
| `plot_pointwise_and_groups(energies, xs, egb, sigma_g, std_g=None)` | pointwise (PENDF) with its group averages and band (GENDF, ERRORR) |
| `plot_matrix(egb, C, egb1=None, kind="correlation")` | color map; kind `"correlation"`, `"covariance"`, `"transfer"` (log colors) |
| `plot_legendre_moments(egb, orders, moments, std=None)` | a_l(E) of each order |
| `plot_angular_curves(mu, values, groups, egb, std=None)` | sigma(mu) of some groups, bands |
| `plot_angular_map(mu, egb, values, log=False)` | map of sigma(mu, E) |
| `plot_moments_3d(egb, orders, moments, kind="lines")` | a_l(E) in 3D: one curve per order (`kind="surface"`: a surface); a_0 = 1 left out |
| `plot_moments_surface(egb, orders, moments)` | the same with `kind="surface"` |
| `plot_angular_surface(mu, egb, values)` | 3D surface sigma(mu, E) |
| `plot_matrix_surface(egb, C, egb1=None)` | 3D surface of a matrix |
| `plot_section_array(mt, X, Y, STD)`, `plot_sub_covcorr(mat, mt, mat1, mt1, egb, C, VMIN, VMAX)` | the routines of `user_cov.py` |
| `plot_with_relative_uncertainty(egb, values, std, std_is_relative=False)` | two panels: values with band, relative std in % |
| `plot_comparison(egb, vectors, labels, reference=0, std_reference=None, pointwise=None)` | vectors on the same groups and their ratios to a reference, with its uncertainty band; optional pointwise curve |
| `plot_uncertainty_summary(egb, {label: rel_std})` | relative std of several quantities |
| `plot_block_matrix(C, labels, sizes, kind="correlation")` | block matrix of several reactions or orders, blocks separated and labelled |
| `plot_eigenvalues(C)` | eigenvalues by absolute value, negative ones in red |
| `plot_self_shielding(table, reaction)`, `plot_probability_table(tables, node)` | URR self-shielding factors per sigma zero, probability table of a node |
| `plot_outgoing_spectra(M, egb2, groups, egb)` | secondary spectra of some incident groups |
| `plot_angular_uncertainty_map(mu, egb, values, std, vmax=None)` | relative std of sigma(mu, E); colors up to the 98th percentile by default |
| `save_pdf(figures, path)`, `close(fig)` | several figures in one PDF |
| `set_energy_format(style)`, `get_energy_format()` | format of the energy axes of all the plots |

Energy axes: every plot with an energy axis takes `energy_format=`, or
the format is set for all the plots with `set_energy_format`:

| Style | Axis | Ticks | Label |
|---|---|---|---|
| `"power"` (default) | logarithmic | 10^-2, 10^-1, ... | E [eV] |
| `"sci"` | logarithmic | 1.0E-02, 1.0E-01, ... | E [eV] |
| `"log10"` | logarithmic | -2, -1, ... | log10 E [eV] |

In the 3D plots the axis holds log10 E (matplotlib has no logarithmic
3D axes) and the ticks are written in the same three styles.

```python
plotting.set_energy_format("sci")          # all the plots
fig = plotting.plot_matrix(egb, corr, energy_format="log10")   # one plot
```

Example: the capture of H-1 from the PENDF with the group average of
ERRORR and its uncertainty band, and the correlation matrix.

```python
from endf_userpy.njoy_outputs import tapes, plotting
from endf_userpy.njoy_outputs.pendf import pointwise
from endf_userpy.njoy_outputs.errorr import header, averages, mf33

pendf = tapes.read_material("h1_e81.pendf", "pendf")
cov = tapes.read_material("h1_e81_lanl30_mf33.errorr", "errorr")
energies, xs = pointwise.get_pointwise_xs(pendf, 102)
egb = header.get_cov_energy_grid(cov)
sigma_g = averages.get_averaged_cross_section(cov, 102)
std_g = mf33.get_std(cov, 102, absolute=True)

figures = []
figures.append(plotting.plot_pointwise_and_groups(energies, xs, egb,
                                                  sigma_g, std_g))
figures.append(plotting.plot_matrix(egb,
                                    mf33.get_correlations(cov, 102, 102)))
plotting.save_pdf(figures, "h1_capture.pdf")
```

Fission of U-235 with its relative uncertainty, the correlations of
four reactions and their eigenvalues:

```python
from endf_userpy.njoy_outputs import linalg

xs = averages.get_averaged_cross_section(mat, 18)
fig1 = plotting.plot_with_relative_uncertainty(
    egb, xs, mf33.get_std(mat, 18), std_is_relative=True)
mts = [2, 4, 18, 102]
C = mf33.get_covariance_matrix(mat, mts)
fig2 = plotting.plot_block_matrix(linalg.correlation_from_covariance(C),
                                  [f"MT{mt}" for mt in mts], [len(egb)-1]*4)
fig3 = plotting.plot_eigenvalues(C)
```

Group averages of PENDF (own), GENDF and ERRORR with the PENDF curve
and the uncertainty band of ERRORR around the ratio 1:

```python
own, flux = pointwise.group_average(energies, xs, egb, "1/e")
fig = plotting.plot_comparison(
    egb, [vectors.get_cross_section(gendf, 102),
          averages.get_averaged_cross_section(cov, 102), own],
    ["GENDF", "ERRORR", "PENDF average"],
    std_reference=mf33.get_std(cov, 102),
    pointwise=(energies, xs, "PENDF"))
```

Two products on the same axes:

```python
fig = None
for izam in mf40.get_MF40_products(mat, 5):
    ax = None if fig is None else fig.axes[0]
    fig = plotting.plot_group_vector(
        egb, averages.get_averaged_cross_section(mat, 5, izam),
        mf40.get_product_std(mat, 5, izam, absolute=True),
        ax=ax, label=mf40.get_product_name(izam), ylabel="barn")
```

## 10. Running NJOY: `njoy_input`, `njoy_run`

The routines of `user_cov.py`, with the options of ERRORR of
NJOY2016-IAEA/NDS. `setting_njoy_input_options` builds a dictionary of
options from the ENDF dictionary of the material;
`create_njoy_input_file` writes `njoy.inp` (MODER, RECONR, BROADR if
the temperature is higher than that of the evaluation, GROUPR when
ERRORR needs it or the user asks for a GENDF tape, ERRORR, COVR and
VIEWR, and MODER for the ASCII tapes); `run_njoy` runs NJOY in the
working directory and returns the paths of the tapes.

| Option | Meaning | Default |
|---|---|---|
| `mf_cov` | `"xs"` (MF33 with MF32), `"nubar"` (MF31), `"out_angle"` (MF34), `"out_energy"` (MF35), `"production"` (MF40) | `"xs"` |
| `e_struct` | group structure (`njoy_codes.GROUP_STRUCTURES`); `"evaluator"`: the user grid `e_grid` with the covariance energies (ign=-1), `"arbitrary"`: `e_grid` | `"evaluator"` |
| `ave_flux` | weight function (`njoy_codes.WEIGHT_FUNCTIONS`) | `"const"` |
| `rel_cov` | relative (True) or absolute covariances | True |
| `temp`, `tol`, `sig0` | temperature (K), RECONR/BROADR tolerance, sigma zero(s) | 0, 0.001, 1e10 |
| `legord`, `mt34`, `il0` | MF34: highest order, reaction (2 or 51), cross section - angle correlation (0, 1, 2) | 1, 2, 0 |
| `efmean` | MF35: incident energy (eV) | 2e6 |
| `irespr`, `dap`, `ireg`, `ndop`, `npg` | MF32 method, scattering radius uncertainty, regularization, Doppler broadened sensitivities | 1, 0, 0, 0, 0 |
| `groupr_nubar` | MF31 from a GENDF tape (False: from MF1 and the PENDF, NJOY2016-IAEA/NDS only) | True |
| `gendf`, `gendf_reactions`, `lord` | also a GENDF tape of these GROUPR reaction cards | False, `["3/", "6/"]`, 3 |
| `plots` | COVR and VIEWR (PostScript) | True |
| `njoy_path`, `wrk_dir` | NJOY executable, working directory | `/NJOY2016/njoy2016.exe`, current |

The entries of ERRORR card 7 (ireg, mt34, il0) and card 3 (ndop, npg)
are written only when they differ from their defaults, so that the
input of the default options is also an input of LANL NJOY2016.

Notes:

- With il0=2 ERRORR runs twice (MF33 on the union grid, then MF34 with
  the first tape on nin), both with the averages of the PENDF tape: no
  GROUPR tape is used for them.
- MF35 with the evaluator grid (ign=-1) is refused: ERRORR reads the
  chi of the GROUPR matrix MF6/MT18 by GENDF group and uses it by group
  of its union grid, which then differs from the GENDF groups (chi
  summed 2.15). Give a group structure.
- MF40 uses the MF10 productions of GROUPR only (`10/`).

`run_njoy` returns `{'NAME', 'VERSION', 'RETURNCODE', 'MFCOV', 'LST',
'LOG', 'OUT', 'COV', 'PS', 'PENDF', 'GENDF', 'IGN', 'IWT', 'IREL'}` (the
tapes produced).

```python
from endf_parserpy import EndfParserFactory
from endf_userpy.njoy_outputs import njoy_input, njoy_run, tapes
from endf_userpy.njoy_outputs.errorr import mf34

d_endf = EndfParserFactory.create().parsefile("n-092_U_235.endf")
options = njoy_input.setting_njoy_input_options(
    d_endf, mf_cov="out_angle", e_struct="lanl_30", ave_flux="thermal",
    legord=2, il0=2, rel_cov=False,
    njoy_path="/opt/njoy/njoy", wrk_dir="u235_mf34")
results = njoy_run.run_njoy(d_endf, options)
print(results["VERSION"], results["RETURNCODE"])

mat = tapes.read_material(results["COV"], "errorr")
print(mf34.get_orders_list(mat, 295))
```

`njoy_codes`: the names of the group structures, weight functions and
covariance files and their NJOY codes, library names from NLIB, NVER and
LREL. `files`: path and file operations used by `run_njoy`.

## 11. Examples

The scripts of `examples/njoy_outputs` use the small test tapes of
`tests/data/njoy_outputs` and write their tables (`.txt`) and plots
(`.pdf`) to `examples/njoy_outputs/output`. Run them from that
directory:

```
cd examples/njoy_outputs
python 01_pendf.py
```

| Script | Tapes | Tables and plots |
|---|---|---|
| `01_pendf.py` | PENDF of H-1, URR of Zn-64 | cross sections at chosen energies, group averages with two weights, pointwise plots; self-shielding factors, probability tables |
| `02_errorr_mf31_mf33.py` | ERRORR MF33 of H-1, MF31 of U-235 | cross sections and uncertainties, correlation matrices, block matrix of all the reactions and its eigenvalues; nu-bar and its uncertainties |
| `03_errorr_mf34.py` | ERRORR MF34 of U-235 (legord=2, il0=2, and LANL legord=1) | Legendre moments and their std, correlations of the orders, sigma(mu, E) and its uncertainty (curves, maps, 3D) |
| `04_errorr_mf35_mf40.py` | ERRORR MF35 of U-235, MF40 of Zn | fission spectrum and its uncertainties and correlations; productions of Cu-64 and Cu-67 |
| `05_gendf.py` | GENDF of H-1, U-233, He-4; GAMINR of H-1 | cross sections and flux, elastic matrix (checks against MF3), secondary spectra; prompt and delayed spectra; two temperatures; photo-atomic data |
| `06_combined.py` | PENDF, GENDF and ERRORR of H-1 | pointwise cross section with the ERRORR average and band; averages of PENDF, GROUPR and ERRORR with their ratios |
| `07_run_njoy_covariances.py` | any ENDF file and an NJOY executable | runs NJOY for the covariances asked and writes tables and plots of the ERRORR tape (`user_cov.py` for all the kinds of covariances) |

```
python 07_run_njoy_covariances.py n-092_U_235.endf /opt/njoy/njoy \
    --mf-cov out_angle --e-struct lanl_30 --legord 2 --il0 2 --absolute
```

## 12. Tests

`tests/test_njoy_outputs.py` checks the subpackage with the tapes of
`tests/data/njoy_outputs`: reading and writing of the four flavors, the
group averages of the PENDF against GROUPR, the URR tables, the full
matrices of ERRORR (MF33, MF31, MF34 with il0=2, MF35 zero sum, MF40
products), the two ways of propagating the angular covariances, the
GENDF matrices against MF3 (row sums, mean cosines) and the fission
spectra, the NJOY input of the main options (written, not run) and the
plots (without display). The tests are skipped when the installed
endf-parserpy has not yet the errorr recipes of the NJOY2016-IAEA/NDS
tapes or the gendf and gamendf flavors.

```
pytest tests/test_njoy_outputs.py
```
